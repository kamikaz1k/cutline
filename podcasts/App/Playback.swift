import AVFoundation
import MediaPlayer
import UIKit

@MainActor
final class Playback: NSObject, ObservableObject {
    @Published private(set) var current: QueueItem?
    @Published private(set) var playing = false
    @Published private(set) var loading = false
    @Published private(set) var position = 0.0
    @Published private(set) var length = 0.0
    @Published private(set) var speed: Float
    @Published private(set) var issue: String?
    @Published private(set) var mode: SoundMode = .bleep
    @Published private(set) var preferredEngine: FilterEngine = .speech
    @Published private(set) var lookahead: EpisodeLookahead = .twoSeconds
    private var requestedLookahead:EpisodeLookahead = .twoSeconds
    var availableLookaheads:[EpisodeLookahead] {
        preferredEngine == .rapid ? EpisodeLookahead.tuned:EpisodeLookahead.allCases
    }
    private var effectiveLookahead:EpisodeLookahead {
        availableLookaheads.contains(requestedLookahead) ? requestedLookahead:.ms250
    }
    @Published private(set) var speechReady: Bool?
    @Published private(set) var applied: EpisodeFilter?
    @Published private(set) var switching = false
    @Published private(set) var queued = 0.0
    private var inBackground = false
    var backgroundEngine: FilterEngine { speechReady == true ? .speech:.compact }
    var selectedFilter:EpisodeFilter {
        let background = inBackground && preferredEngine.usesMetal
        return EpisodeFilter(engine:background ? backgroundEngine:preferredEngine,lookahead:lookahead,mode:mode)
    }
    @Published private(set) var cuts = 0
    private var filtered: FilteredPlayer?
    let speeds: [Float] = [0.75, 1, 1.25, 1.5, 1.75, 2]
    private let library: Library
    private let player = AVPlayer()
    private var ticker: Any?
    private var status: NSKeyValueObservation?
    private var transport: NSKeyValueObservation?
    private var durationChange: NSKeyValueObservation?
    private var request = UUID()
    private var wantsPlay = false
    private var ready = false
    private var finished = false
    private var seekID = 0
    private var seeking = false
    private var ownsSession = false
    private var shouldResume = false
    private var lastWrite = Date.distantPast
    private var artwork: MPMediaItemArtwork?
    private var artworkTask: Task<Void,Never>?
    private var commands = [(MPRemoteCommand,Any)]()
    private var lastAudible = false
    private let isTesting: Bool

    init(library:Library,silentCheck:Bool = false) {
        self.library = library
        isTesting = silentCheck || ProcessInfo.processInfo.arguments.contains("-podUITest")
        let saved = UserDefaults.standard.float(forKey:"podcast.rate")
        self.speed = [0.75,1,1.25,1.5,1.75,2].contains(saved) ? saved : 1
        super.init()
        player.isMuted = isTesting
        if !isTesting {
            mode = SoundMode(rawValue:UserDefaults.standard.string(forKey:"podcast.sound") ?? "") ?? .bleep
            let prefs = UserDefaults.standard
            let old:FilterEngine = prefs.bool(forKey:"podcast.compact") ? .compact:.speech
            preferredEngine = FilterEngine(rawValue:prefs.string(forKey:"podcast.detector") ?? "") ?? old
            if preferredEngine == .nemotron && !NemoMetal.bundled { preferredEngine = .speech }
            if preferredEngine == .rapid && !NemoRapid.bundled { preferredEngine = .speech }
            requestedLookahead = EpisodeLookahead(rawValue:prefs.integer(forKey:"podcast.lookaheadMS")) ?? .twoSeconds
            lookahead = effectiveLookahead
        } else { speed = 1 }
        let center = NotificationCenter.default
        center.addObserver(self,selector:#selector(inactive),name:UIApplication.willResignActiveNotification,object:nil)
        center.addObserver(self,selector:#selector(inactive),name:UIApplication.didEnterBackgroundNotification,object:nil)
        center.addObserver(self,selector:#selector(active),name:UIApplication.didBecomeActiveNotification,object:nil)
        Task { [weak self] in await self?.refreshSpeech() }
        center.addObserver(self,selector:#selector(ended(_:)),name:.AVPlayerItemDidPlayToEndTime,object:nil)
        center.addObserver(self,selector:#selector(failed(_:)),name:.AVPlayerItemFailedToPlayToEndTime,object:nil)
        center.addObserver(self,selector:#selector(interrupted(_:)),name:AVAudioSession.interruptionNotification,object:nil)
        center.addObserver(self,selector:#selector(routeChanged(_:)),name:AVAudioSession.routeChangeNotification,object:nil)
        center.addObserver(self,selector:#selector(savePosition),name:UIApplication.didEnterBackgroundNotification,object:nil)
        center.addObserver(self,selector:#selector(savePosition),name:UIApplication.willTerminateNotification,object:nil)
        ticker = player.addPeriodicTimeObserver(forInterval:CMTime(seconds:0.5,preferredTimescale:600),queue:.main) { [weak self] _ in
            Task { @MainActor in self?.tick() }
        }
        transport = player.observe(\.timeControlStatus, options:[.new]) { [weak self] _,_ in
            Task { @MainActor in self?.updateTransport() }
        }
        installCommands()
    }

    func start(_ item:QueueItem, at offset:Double? = nil) {
        load(item,at:offset,play:true)
    }

    func demo() {
        // Always open a listening test with a replacement enabled. A previous
        // comparison in Original should not expose the next explicit demo.
        if mode == .original { mode = .bleep }
        start(.podcastMix,at:0)
    }

    func select(_ sound:SoundMode) {
        guard mode != sound else { return }
        let shouldPlay = engaged || issue != nil
        let reload = mode == .original || sound == .original
        if reload {
            if mode == .original { tick() } else { filtered?.pause() }
        }
        mode = sound
        if !isTesting { UserDefaults.standard.set(sound.rawValue,forKey:"podcast.sound") }
        if reload,let current { load(current,at:position,play:shouldPlay) }
        else { applyPreferences() }
    }

    func choose(_ engine:FilterEngine) {
        guard engine != preferredEngine else { return }
        setDetector(engine,lookahead:requestedLookahead)
    }

    func setLookahead(_ value:EpisodeLookahead) {
        guard availableLookaheads.contains(value),value != lookahead else { return }
        setDetector(preferredEngine,lookahead:value)
    }

    // Apply a recommended pair atomically so the decoder only rebuilds once.
    // Keep a saved 2 s or 3 s choice when previewing the tuned detector.
    func setDetector(_ engine:FilterEngine,lookahead value:EpisodeLookahead) {
        preferredEngine = engine
        requestedLookahead = value
        lookahead = effectiveLookahead
        if !isTesting {
            UserDefaults.standard.set(engine.rawValue,forKey:"podcast.detector")
            UserDefaults.standard.set(value.rawValue,forKey:"podcast.lookaheadMS")
        }
        applyPreferences()
    }

    func refreshSpeech() async {
        if #available(iOS 26,*) { speechReady = await EnglishSpeech.ready() }
        else { speechReady = false }
        if speechReady == false && preferredEngine == .speech {
            preferredEngine = .compact
            filtered?.change(to:selectedFilter)
        }
    }

    private func applyPreferences() {
        guard mode != .original, current != nil, !finished else { return }
        if issue != nil { resume(); return }
        filtered?.change(to:selectedFilter)
    }

    // iOS stops accepting Metal work in the background. Keep the user's
    // selection, hand off filtered audio, and restore it when active again.
    @objc private func inactive() { setBackground(true) }
    @objc private func active() { setBackground(false) }

    func setBackground(_ background:Bool) {
        guard inBackground != background else { return }
        inBackground = background
        if preferredEngine.usesMetal && mode != .original {
            filtered?.change(to:selectedFilter)
        }
    }

    private func resetFilter() {
        filtered?.stop()
        filtered = nil
        applied = nil
        switching = false
        queued = 0
        cuts = 0
    }

    private func load(_ item:QueueItem, at offset:Double?, play:Bool) {
        savePosition()
        resetFilter()
        lastAudible = false
        request = UUID()
        let token = request
        player.pause()
        status = nil
        durationChange = nil
        artworkTask?.cancel()
        artwork = nil
        seekID += 1
        seeking = false
        current = item
        finished = false
        ready = false
        issue = nil
        shouldResume = false
        let previous = library.receipt(item)
        position = max(0, offset ?? (previous?.finished == false ? previous?.seconds : nil) ?? 0)
        length = previous?.duration ?? item.episode.duration ?? 0
        if length > 0 && position >= length { position = 0 }
        wantsPlay = play
        loading = play
        playing = false
        let url = item.mediaURL
        guard url.scheme == "https" || url.isFileURL else { problem("This episode has no playable file."); return }
        if let cover = item.cover {
            artworkTask = Task { [weak self] in
                guard let img = await Covers.shared.image(cover), let self, self.request == token else { return }
                self.artwork = MPMediaItemArtwork(boundsSize:img.size) { _ in img }
                self.nowPlaying()
            }
        }
        if mode != .original {
            player.replaceCurrentItem(with:nil)
            ready = true
            if wantsPlay { resume() }
            nowPlaying()
            return
        }
        let next = AVPlayerItem(url:url)
        next.audioTimePitchAlgorithm = .timeDomain
        player.replaceCurrentItem(with:next)
        status = next.observe(\.status,options:[.initial,.new]) { [weak self] _,_ in
            Task { @MainActor in
                guard let self, token == self.request, let entry = self.player.currentItem else { return }
                if entry.status == .failed {
                    self.problem("This episode couldn’t play. Check the connection or try another episode.")
                } else if entry.status == .readyToPlay && !self.ready {
                    self.ready = true
                    self.updateDuration()
                    if self.position > 0 && (self.length <= 0 || self.position < self.length) {
                        self.seek(self.position)
                    } else {
                        self.position = 0
                        if self.wantsPlay { self.resume() }
                    }
                }
            }
        }
        durationChange = next.observe(\.duration,options:[.new]) { [weak self] _,_ in
            Task { @MainActor in if self?.request == token { self?.updateDuration() } }
        }
    }

    var engaged: Bool { playing || loading }

    private func updateDuration() {
        if let n = player.currentItem?.duration.seconds, n.isFinite, n > 0 { length = n }
        nowPlaying()
    }

    private func updateTransport() {
        guard mode == .original else { return }
        let running = wantsPlay && player.timeControlStatus == .playing
        let buffering = wantsPlay && !running
        if playing != running || loading != buffering {
            playing = running
            loading = buffering
            nowPlaying()
        }
    }

    private func tick() {
        guard mode == .original, ready, !seeking, !finished, let current else { return }
        let n = player.currentTime().seconds
        if n.isFinite && n >= 0 { position = n }
        recordIfNeeded(current)
    }

    private func recordIfNeeded(_ current:QueueItem) {
        if playing && (Date().timeIntervalSince(lastWrite) > 8 || !lastAudible) {
            lastAudible = true
            library.record(current,at:position,duration:length)
            lastWrite = Date()
        }
    }

    func filteredProgress(_ source:FilteredPlayer) {
        guard source === filtered, let current else { return }
        let changed = source.running != playing || (source.length != length)
        position = source.position
        length = source.length
        queued = source.secondsQueued
        cuts = source.edits
        applied = source.applied
        switching = source.switching
        playing = wantsPlay && source.running
        loading = wantsPlay && !playing
        recordIfNeeded(current)
        if changed { nowPlaying() }
    }

    func filteredEnded(_ source:FilteredPlayer) {
        guard source === filtered, let current else { return }
        finished = true
        position = source.length
        queued = 0
        library.record(current,at:position,duration:length,finished:true)
        pause(release:true)
    }

    func filteredFailed(_ source:FilteredPlayer,error:Error) {
        guard source === filtered else { return }
        let message = (error as? PodError)?.errorDescription ??
            "Filtering stopped. Check your connection and try again, or select Original to listen without filtering."
        problem(message)
    }

    func toggle() {
        if engaged { pause() } else { resume() }
    }

    func resume() {
        guard let current else { return }
        if issue != nil { start(current,at:position); return }
        wantsPlay = true
        loading = !playing
        guard ready, !seeking else { return }
        if finished { seek(0); return }
        do {
            if !ownsSession && !isTesting {
                let session = AVAudioSession.sharedInstance()
                try session.setCategory(.playback,mode:.spokenAudio)
                try session.setActive(true)
                ownsSession = true
            }
            lastAudible = false
            if mode != .original {
                if filtered == nil {
                    filtered = FilteredPlayer(owner:self,url:current.mediaURL,from:position,estimate:length,
                                              filter:selectedFilter,silent:isTesting)
                }
                filtered?.speed = speed
                filtered?.resume()
                nowPlaying()
                return
            }
            player.playImmediately(atRate:speed)
            updateTransport()
            nowPlaying()
        } catch { problem("Audio is busy. Try again when the other audio session has ended.") }
    }

    func pause(release:Bool = false) {
        wantsPlay = false
        filtered?.pause()
        shouldResume = false
        playing = false
        loading = false
        player.pause()
        savePosition()
        nowPlaying()
        if release {
            filtered?.stop()
            filtered = nil
            applied = nil
            switching = false
            queued = 0
            if ownsSession {
                try? AVAudioSession.sharedInstance().setActive(false,options:.notifyOthersOnDeactivation)
                ownsSession = false
            }
            if !isTesting { MPNowPlayingInfoCenter.default().nowPlayingInfo = nil }
        }
    }

    func stop() {
        pause(release:true)
        request = UUID()
        status = nil
        durationChange = nil
        artworkTask?.cancel()
        player.replaceCurrentItem(with:nil)
        current = nil
        resetFilter()
        issue = nil
        position = 0
        length = 0
        shouldResume = false
        lastAudible = false
        seeking = false
        seekID += 1
        ready = false
    }

    func jump(_ offset:Double) { seek(position + offset) }

    func seek(_ seconds:Double) {
        guard seconds.isFinite, current != nil else { return }
        let target = max(0,length > 0 ? min(seconds,length) : seconds)
        position = target
        finished = false
        if mode != .original {
            resetFilter()
            playing = false
            issue = nil
            if length > 0, target >= length {
                if let current { library.record(current,at:target,duration:length,finished:true) }
                finished = true
                pause(release:true)
                return
            }
            savePosition()
            if wantsPlay { resume() }
            nowPlaying()
            return
        }
        guard ready else { return }
        seeking = true
        seekID += 1
        let seekToken = seekID
        let t = CMTime(seconds:target,preferredTimescale:600)
        let tolerance = CMTime(seconds:0.1,preferredTimescale:600)
        player.seek(to:t,toleranceBefore:tolerance,toleranceAfter:tolerance) { [weak self] _ in
            Task { @MainActor in
                guard let self, seekToken == self.seekID else { return }
                self.seeking = false
                self.tick()
                if self.wantsPlay { self.resume() }
                self.savePosition()
                self.nowPlaying()
            }
        }
    }

    func changeSpeed(_ value:Float) {
        guard speeds.contains(value) else { return }
        speed = value
        if !isTesting { UserDefaults.standard.set(value,forKey:"podcast.rate") }
        filtered?.speed = value
        if playing && mode == .original { player.rate = value }
        nowPlaying()
    }

    @objc private func savePosition() {
        guard let current, ready, !finished else { return }
        if position > 0 || lastAudible || library.receipt(current) != nil {
            library.record(current,at:position,duration:length)
            lastWrite = Date()
        }
    }

    @objc private func ended(_ note:Notification) {
        guard let which = note.object as? AVPlayerItem, which === player.currentItem, let current else { return }
        finished = true
        if length > 0 { position = length }
        library.record(current,at:position,duration:length,finished:true)
        pause(release:true)
    }
    @objc private func failed(_ note:Notification) {
        if let which = note.object as? AVPlayerItem, which === player.currentItem {
            problem("Playback was interrupted. Press play to reload this episode.")
        }
    }
    @objc private func interrupted(_ note:Notification) {
        if let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
           let event = AVAudioSession.InterruptionType(rawValue:raw) {
            if event == .began {
                let resumeLater = wantsPlay
                pause()
                shouldResume = resumeLater
                ownsSession = false
            } else {
                let options = AVAudioSession.InterruptionOptions(rawValue:note.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0)
                let play = shouldResume && options.contains(.shouldResume)
                shouldResume = false
                if play { resume() }
            }
        }
    }
    @objc private func routeChanged(_ note:Notification) {
        if let raw = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
           raw == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { pause() }
    }
    private func problem(_ message:String) {
        pause(release:true)
        issue = message
    }
    private func nowPlaying() {
        guard ownsSession, !isTesting, let current else { return }
        var info:[String:Any] = [
            MPMediaItemPropertyTitle:current.episode.title, MPMediaItemPropertyArtist:current.show.title,
            MPNowPlayingInfoPropertyElapsedPlaybackTime:position, MPNowPlayingInfoPropertyPlaybackRate:playing ? speed : 0.0,
            MPNowPlayingInfoPropertyDefaultPlaybackRate:Float(1), MPNowPlayingInfoPropertyMediaType:MPNowPlayingInfoMediaType.audio.rawValue
        ]
        if length > 0 { info[MPMediaItemPropertyPlaybackDuration] = length }
        if let artwork { info[MPMediaItemPropertyArtwork] = artwork }
        MPNowPlayingInfoCenter.default().nowPlayingInfo = info
    }
    private func installCommands() {
        guard !isTesting else { return }
        let center = MPRemoteCommandCenter.shared()
        center.skipBackwardCommand.preferredIntervals = [15]
        center.skipForwardCommand.preferredIntervals = [30]
        func register(_ command:MPRemoteCommand, action:@escaping @MainActor (Playback,MPRemoteCommandEvent) -> Void) {
            command.isEnabled = true
            let token = command.addTarget { [weak self] event in
                Task { @MainActor in if let self { action(self,event) } }
                return .success
            }
            commands.append((command,token))
        }
        register(center.playCommand) { p,_ in p.resume() }
        register(center.pauseCommand) { p,_ in p.pause() }
        register(center.togglePlayPauseCommand) { p,_ in p.toggle() }
        register(center.skipBackwardCommand) { p,_ in p.jump(-15) }
        register(center.skipForwardCommand) { p,_ in p.jump(30) }
        register(center.changePlaybackPositionCommand) { p,event in
            if let seek = event as? MPChangePlaybackPositionCommandEvent { p.seek(seek.positionTime) }
        }
    }
}

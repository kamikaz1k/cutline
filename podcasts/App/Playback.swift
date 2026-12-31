import AVFoundation
import MediaPlayer
import UIKit
import Observation

// Only views reading these counters should update on each playback tick.
@Observable private final class PlaybackProgress {
    var position = 0.0
    var queued = 0.0
    var cuts = 0
    var speechWindows = [SpeechWindow]()
}

@MainActor
final class Playback: NSObject, ObservableObject {
    @Published private(set) var current: QueueItem?
    @Published private(set) var playing = false
    @Published private(set) var loading = false
    private let progress = PlaybackProgress()
    private(set) var position: Double {
        get { progress.position }
        set { progress.position = newValue }
    }
    @Published private(set) var length = 0.0
    @Published private(set) var speed: Float
    @Published private(set) var issue: String?
    @Published private(set) var mode: SoundMode
    @Published private(set) var episodeMode:SoundMode
    // Keep a sample visit in memory. The sample never becomes a history item.
    private var beforeSample:(item:QueueItem,position:Double,playing:Bool)?
    var canReturnToEpisode:Bool { beforeSample != nil && current?.isPodcastMix == true }
    @Published private(set) var preferredEngine: FilterEngine
    @Published private(set) var lookahead: EpisodeLookahead
    private var detectorLookaheads:DetectorLookaheads
    var availableLookaheads:[EpisodeLookahead] { preferredEngine.availableLookaheads }
    @Published private(set) var speechReady: Bool?
    @Published private(set) var applied: EpisodeFilter?
    @Published private(set) var switching = false
    private(set) var queued: Double {
        get { progress.queued }
        set { progress.queued = newValue }
    }
    private var inBackground = false
    var availability:DetectorAvailability {
        DetectorAvailability(nemotron:NemoMetal.bundled,tuned:NemoRapid.bundled,
                             speech:speechReady,compact:SpeechModels.bundled,tiny:FilterEngine.tinyAvailable)
    }
    var backgroundLabel:String {
        guard let engine = availability.background else { return "Pauses" }
        return "\(engine.rawValue) \(detectorLookaheads[engine].title)"
    }
    var backgroundExplanation:String {
        if preferredEngine == .tiny && availability.tiny {
            return "TinyASR keeps filtering on this iPhone when you leave the app or lock the screen."
        }
        guard let engine = availability.background else {
            return "Filtered playback pauses when you leave the app or lock the screen. Apple Speech needs an installed English model on a supported device to keep filtering in the background."
        }
        return "When you leave the app or lock the screen, \(engine.rawValue) takes over at \(detectorLookaheads[engine].title)."
    }
    var selectedFilter:EpisodeFilter? {
        guard let engine = availability.resolve(preferredEngine,backgrounded:inBackground) else { return nil }
        return EpisodeFilter(engine:engine,lookahead:detectorLookaheads[engine],mode:mode)
    }
    private var unavailableMessage:String {
        inBackground ? "Filtering paused. Open Cutline Pods and tap Play to continue." :
            "No detector is available. Use a phone build with Nemotron or install Apple’s English speech model in Advanced settings."
    }
    private(set) var cuts: Int {
        get { progress.cuts }
        set { progress.cuts = newValue }
    }

    // Transcript inspection only exists while the player has it open. The ID
    // prevents a late block from a seek, or an earlier opt-in, from resurfacing.
    @Published private(set) var transcriptID:UUID?
    var speechWindows: [SpeechWindow] { progress.speechWindows }

    func inspectSpeech(_ enabled:Bool) {
        let active = enabled && preferredEngine == .speech && mode != .original && !inBackground
        guard active || transcriptID != nil else { return }
        transcriptID = active ? UUID():nil
        progress.speechWindows.removeAll()
    }

    func receiveSpeech(_ windows:[SpeechWindow],id:UUID,from source:FilteredPlayer) {
        guard transcriptID == id, source === filtered, let latest = windows.last else { return }
        let after = latest.committed.upperBound - 15_000
        // Pausing during a switch can cause already queued blocks to be re-read.
        progress.speechWindows.removeAll { $0.committed.upperBound <= after || $0.id >= windows[0].id }
        progress.speechWindows.append(contentsOf:windows)
    }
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
        let args = ProcessInfo.processInfo.arguments
        isTesting = silentCheck || args.contains("-podUITest")
        let prefs:UserDefaults? = isTesting ? nil:.standard
        let saved = prefs?.float(forKey:"podcast.rate") ?? 1
        self.speed = [0.75,1,1.25,1.5,1.75,2].contains(saved) ? saved : 1
        let initial = EpisodeFilter.restored(from:prefs,nemotron:NemoMetal.bundled,tuned:NemoRapid.bundled,
                                             compact:SpeechModels.bundled,tiny:FilterEngine.tinyAvailable)
        mode = initial.mode
        episodeMode = initial.mode
        preferredEngine = initial.engine
        detectorLookaheads = DetectorLookaheads(from:prefs)
        lookahead = initial.lookahead
        super.init()
        player.isMuted = isTesting
        // Opt in on a single development launch to apply the recommendation
        // to an existing installation. Ordinary launches respect saved choices.
        if !isTesting, args.contains("-applyPodcastDefault") {
            let preset = EpisodeFilter.restored(from:nil,nemotron:NemoMetal.bundled,tuned:NemoRapid.bundled,
                                                 compact:SpeechModels.bundled,tiny:FilterEngine.tinyAvailable)
            setDetector(preset.engine,lookahead:preset.lookahead)
        }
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
        guard QueueItem.hasPodcastMix else { return }
        if let current,!current.isExample,!finished {
            beforeSample = (current,position,engaged)
        }
        // An explicit sample always starts filtered, even if normal playback is Off.
        mode = episodeMode == .original ? .bleep : episodeMode
        start(.podcastMix,at:0)
    }

    func replaySample() {
        guard current?.isPodcastMix == true else { return }
        load(.podcastMix,at:0,play:true)
    }

    func returnToEpisode() {
        guard canReturnToEpisode,let previous = beforeSample else { return }
        load(previous.item,at:previous.position,play:previous.playing)
    }

    func select(_ sound:SoundMode,forEpisodes:Bool = false) {
        let sampling = current?.isPodcastMix == true
        if (!sampling || forEpisodes) && episodeMode != sound {
            episodeMode = sound
            if !isTesting { UserDefaults.standard.set(sound.rawValue,forKey:"podcast.sound") }
        }
        if sampling && forEpisodes { return }
        guard mode != sound else { return }
        let shouldPlay = engaged || issue != nil
        let reload = mode == .original || sound == .original
        if reload {
            if mode == .original { tick() } else { filtered?.pause() }
        }
        if sound == .original { inspectSpeech(false) }
        mode = sound
        if reload,let current { load(current,at:position,play:shouldPlay) }
        else { applyPreferences() }
    }

    func choose(_ engine:FilterEngine) {
        guard engine != preferredEngine else { return }
        setDetector(engine,lookahead:detectorLookaheads[engine])
    }

    func setLookahead(_ value:EpisodeLookahead) {
        guard availableLookaheads.contains(value),value != lookahead else { return }
        setDetector(preferredEngine,lookahead:value)
    }

    // Apply a recommended pair atomically so the decoder only rebuilds once.
    func setDetector(_ engine:FilterEngine,lookahead value:EpisodeLookahead) {
        guard availability.engines.contains(engine) else { return }
        detectorLookaheads.select(engine,lookahead:value,in:isTesting ? nil : .standard)
        let selected = detectorLookaheads[engine]
        guard engine != preferredEngine || selected != lookahead else { return }
        if transcriptID != nil { inspectSpeech(engine == .speech) }
        if engine != preferredEngine { preferredEngine = engine }
        if selected != lookahead { lookahead = selected }
        applyPreferences()
    }

    func refreshSpeech() async {
        let available: Bool
        if #available(iOS 26,*) { available = await EnglishSpeech.ready() }
        else { available = false }
        if speechReady != available { speechReady = available }
        if speechReady == false && preferredEngine == .speech,
           let fallback = availability.resolve(.speech,backgrounded:false) {
            inspectSpeech(false)
            preferredEngine = fallback
            lookahead = detectorLookaheads[fallback]
        }
        updateRunningFilter()
    }

    private func applyPreferences() {
        guard mode != .original, current != nil, !finished else { return }
        if issue != nil { resume(); return }
        updateRunningFilter()
    }

    private func updateRunningFilter() {
        guard mode != .original, filtered != nil else { return }
        guard let target = selectedFilter else {
            if engaged { problem(unavailableMessage) } else { pause(release:true) }
            return
        }
        filtered?.change(to:target)
    }

    // iOS stops accepting Metal work in the background. Keep the user's
    // selection, hand off filtered audio, and restore it when active again.
    @objc private func inactive() { setBackground(true) }
    @objc private func active() { setBackground(false) }

    func setBackground(_ background:Bool) {
        guard inBackground != background else { return }
        inBackground = background
        if background { inspectSpeech(false) }
        updateRunningFilter()
    }

    private func resetFilter() {
        if transcriptID != nil { inspectSpeech(true) }
        filtered?.stop()
        filtered = nil
        applied = nil
        switching = false
        queued = 0
        cuts = 0
    }

    private func load(_ item:QueueItem, at offset:Double?, play:Bool) {
        inspectSpeech(false)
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
        if !item.isPodcastMix {
            beforeSample = nil
            mode = episodeMode
        }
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
        let running = wantsPlay && source.running
        let buffering = wantsPlay && !running
        let changed = running != playing || source.length != length
        position = source.position
        if length != source.length { length = source.length }
        queued = source.secondsQueued
        cuts = source.edits
        if applied != source.applied { applied = source.applied }
        if switching != source.switching { switching = source.switching }
        if playing != running { playing = running }
        if loading != buffering { loading = buffering }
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
            "Filtering stopped. Check your connection and try again, or set Language filter to Off to hear the unfiltered audio."
        problem(message)
    }

    func toggle() {
        if engaged { pause() } else { resume() }
    }

    func resume() {
        guard let current else { return }
        if mode != .original && selectedFilter == nil { problem(unavailableMessage); return }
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
                guard let selectedFilter else { problem(unavailableMessage); return }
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
            inspectSpeech(false)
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
        beforeSample = nil
        mode = episodeMode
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

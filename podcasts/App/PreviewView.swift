import SwiftUI
import AVFoundation

@Observable private final class ClipClock {
    var seconds = 0.0
}

struct ClipElapsed: View {
    let player: ClipPlayer
    var body: some View { Text(ClockText.time(player.cursor)) }
}

@MainActor final class ClipPlayer: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published var clip: Excerpt?
    @Published var delay = SpeechScan.aheadMS
    @Published var mode: SoundMode = .bleep
    @Published var playing = false
    private let playhead = ClipClock()
    private(set) var cursor: Double {
        get { playhead.seconds }
        set { playhead.seconds = newValue }
    }
    @Published var progress: Double?
    @Published var issue: String?
    private var player: AVAudioPlayer?
    private var clock: Task<Void,Never>?
    private var sessionActive = false
    private let silent = ProcessInfo.processInfo.arguments.contains("-podUITest")

    var masks: [Mask] { clip?.ranges[delay] ?? [] }

    func prepare(_ item:QueueItem,from offset:Double,compact:Bool) async {
        guard clip == nil || issue != nil else { return }
        issue = nil
        progress = nil
        do {
            let audio = try await ExcerptMaker.shared.make(item.mediaURL,from:offset,compact:compact) { [weak self] fraction in
                Task { @MainActor in self?.progress = fraction }
            }
            try Task.checkCancellation()
            clip = audio
            replace()
        } catch {
            if !Task.isCancelled { issue = error.localizedDescription }
        }
    }

    func replace() {
        guard let clip else { return }
        setAudio(clip.audio(mode,delay:delay))
    }

    func setAudio(_ data:Data,reset:Bool = false) {
        let wasPlaying = playing && !reset
        let position = reset ? 0:(player?.currentTime ?? cursor)
        cursor = position
        player?.stop()
        playing = false
        clock?.cancel()
        do {
            let sound = try AVAudioPlayer(data:data,fileTypeHint:AVFileType.wav.rawValue)
            sound.volume = silent ? 0:1
            sound.delegate = self
            sound.currentTime = position
            player = sound
            issue = nil
            if wasPlaying { play() }
        } catch { player = nil; issue = "Couldn’t open the comparison audio." }
    }

    func play() {
        guard let player else { return }
        do {
            if !sessionActive && !silent {
                let session = AVAudioSession.sharedInstance()
                try session.setCategory(.playback,mode:.spokenAudio)
                try session.setActive(true)
                sessionActive = true
            }
            if player.currentTime >= player.duration - 0.02 { seek(0) }
            guard player.play() else { issue = "Couldn’t start playback."; return }
            playing = true
            issue = nil
            clock?.cancel()
            clock = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for:.milliseconds(75))
                    guard !Task.isCancelled, let self, let player = self.player else { break }
                    self.cursor = player.currentTime
                    if !player.isPlaying { self.pause(); break }
                }
            }
        } catch { issue = "Another app is using audio. Try again." }
    }

    func seek(_ value:Double) {
        cursor = max(0,min(value,player?.duration ?? clip?.seconds ?? 0))
        player?.currentTime = cursor
    }

    func pause(release:Bool = false) {
        clock?.cancel()
        player?.pause()
        playing = false
        if release && sessionActive {
            try? AVAudioSession.sharedInstance().setActive(false,options:.notifyOthersOnDeactivation)
            sessionActive = false
        }
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player:AVAudioPlayer,successfully flag:Bool) {
        Task { @MainActor [weak self] in
            guard let self, self.player === player else { return }
            self.pause(release:true)
            self.seek(0)
        }
    }
}

struct PreviewView: View {
    let item: QueueItem
    let offset: Double
    @StateObject private var session = ClipPlayer()
    @State private var attempt = 0
    @Environment(Navigation.self) private var nav
    @EnvironmentObject private var audio: Playback
    @Environment(\.scenePhase) private var phase

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:18) {
                    HStack(spacing:12) {
                        Cover(url:item.cover,title:item.show.title,size:56,radius:12,fallbackURL:item.show.cover)
                        VStack(alignment:.leading,spacing:5) {
                            Text(item.episode.title).font(.headline).lineLimit(2)
                            if let clip = session.clip {
                                Text("\(ClockText.time(clip.offset)) – \(ClockText.time(clip.offset + clip.seconds))  ·  \(item.show.title)")
                                    .font(.caption.weight(.medium)).foregroundStyle(Theme.soft).lineLimit(2)
                            }
                        }
                    }
                    if let clip = session.clip {
                        PreviewTransport(clip:clip,session:session)
                        VStack(alignment:.leading,spacing:10) {
                            Eyebrow(text:"Listen with").foregroundStyle(Theme.soft)
                            Picker("Audio",selection:$session.mode) {
                                ForEach(SoundMode.allCases,id:\.self) { Text($0.rawValue).tag($0) }
                            }.pickerStyle(.segmented)
                            Eyebrow(text:"Listening mode").foregroundStyle(Theme.soft).padding(.top,7)
                            Picker("Playback delay",selection:$session.delay) {
                                Text("Ahead").tag(SpeechScan.aheadMS)
                                ForEach([100,250,500],id:\.self) { Text("\($0) ms").tag($0) }
                            }.pickerStyle(.segmented)
                        }
                        .onChange(of:session.mode) { _,_ in session.replace() }
                        .onChange(of:session.delay) { _,_ in session.replace() }
                        cuts(clip)
                        Text("Ahead uses \(clip.aheadEngine.rawValue) on this clip. The shorter options simulate live delays with MatchboxNet. Nearby speech can change the result.")
                            .font(.footnote).foregroundStyle(Theme.soft).lineSpacing(3)
                    } else if session.issue == nil {
                        if let progress = session.progress {
                            VStack(alignment:.leading,spacing:12) {
                                HStack {
                                    Text("Checking speech").font(.headline)
                                    Spacer()
                                    Text(progress,format:.percent.precision(.fractionLength(0))).monospacedDigit()
                                }
                                ProgressView(value:progress).tint(Theme.green)
                                Text("Processing on this iPhone").font(.footnote).foregroundStyle(Theme.soft)
                            }.padding(20).background(Theme.tile,in:.rect(cornerRadius:18))
                        } else {
                            ProgressView("Loading excerpt").frame(maxWidth:.infinity).padding(.top,74)
                        }
                    }
                    if let note = session.issue {
                        Notice(title:"Preview unavailable",detail:note,actionName:"Try again") { attempt += 1 }
                    }
                }.padding(.horizontal,21).padding(.top,12).padding(.bottom,28)
            }.page().navigationTitle("Compare a clip").navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement:.confirmationAction) {
                        Button("Done") { session.pause(release:true); nav.panel = nil }
                    }
                }
        }
        .task(id:attempt) { await session.prepare(item,from:offset,compact:audio.preferredEngine == .compact) }
        .onDisappear { session.pause(release:true) }
        .onChange(of:phase) { _, phase in if phase != .active { session.pause(release:true) } }
        .onReceive(NotificationCenter.default.publisher(for:AVAudioSession.routeChangeNotification)) { event in
            if event.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue {
                session.pause(release:true)
            }
        }
    }

    private func cuts(_ clip:Excerpt) -> some View {
        VStack(alignment:.leading,spacing:10) {
            let count = session.masks.count
            Text(count == 0 ? "No sections marked" : count == 1 ? "1 marked section" : "\(count) marked sections")
                .font(.system(.headline,design:.rounded)).accessibilityIdentifier("cut-count")
            if count == 0 {
                Text(clip.detections > 0 && session.delay != SpeechScan.aheadMS ? "The detector fired too late for this delay. Try a longer delay." : "Try another passage for comparison.")
                    .font(.subheadline).foregroundStyle(Theme.soft)
            } else {
                ScrollView(.horizontal) {
                    HStack {
                        ForEach(Array(session.masks.enumerated()),id:\.offset) { index,mask in
                            Button {
                                session.seek(Double(mask.startMS)/1000 - 0.8)
                                session.play()
                            } label: {
                                Label(ClockText.time(Double(mask.startMS)/1000),systemImage:"play.fill")
                                    .font(.subheadline.weight(.semibold)).frame(minHeight:44).padding(.horizontal,14)
                                    .background(Theme.wash,in:Capsule())
                            }.accessibilityLabel("Replay mark \(index+1)")
                        }
                    }
                }.scrollIndicators(.hidden)
            }
        }.frame(maxWidth:.infinity,alignment:.leading)
    }
}

private struct PreviewTransport: View {
    let clip: Excerpt
    @ObservedObject var session: ClipPlayer

    var body: some View {
        let fraction = session.cursor / clip.seconds
        VStack(spacing:10) {
            Canvas { context,size in
                let step = size.width / Double(clip.bars.count)
                for (i,value) in clip.bars.enumerated() {
                    let x = Double(i)*step
                    let height = max(3,CGFloat(value)*size.height)
                    let bar = CGRect(x:x,y:(size.height-height)/2,width:max(1,step*0.65),height:height)
                    context.fill(Path(roundedRect:bar,cornerRadius:1),
                                 with:.color(x < fraction*size.width ? Theme.lime:.white.opacity(0.42)))
                }
                for range in session.masks {
                    let start = Double(range.startMS)/1000/clip.seconds*size.width
                    let width = Double(range.endMS-range.startMS)/1000/clip.seconds*size.width
                    let area = CGRect(x:start,y:0,width:max(2,width),height:size.height)
                    context.fill(Path(roundedRect:area,cornerRadius:2),with:.color(Theme.orange.opacity(0.88)))
                }
                context.fill(Path(CGRect(x:fraction*size.width,y:0,width:2,height:size.height)),with:.color(.white))
            }.frame(height:66).accessibilityHidden(true)
            Slider(value:Binding(get:{session.cursor},set:{session.seek($0)}),in:0...clip.seconds)
                .tint(Theme.lime).accessibilityLabel("Preview position")
            HStack {
                Text(ClockText.time(session.cursor)).frame(maxWidth:.infinity,alignment:.leading)
                Button { session.seek(max(0,session.cursor-5)) } label: { Image(systemName:"gobackward.5").font(.title2).frame(width:46,height:46) }
                    .accessibilityLabel("Back 5 seconds")
                Button { if session.playing { session.pause() } else { session.play() } } label: {
                    Image(systemName:session.playing ? "pause.fill":"play.fill").font(.title2).foregroundStyle(Theme.dark)
                        .frame(width:58,height:58).background(Theme.lime,in:Circle())
                }.accessibilityLabel(session.playing ? "Pause preview":"Play preview").accessibilityIdentifier("preview-play")
                Button { session.seek(session.cursor+5) } label: { Image(systemName:"goforward.5").font(.title2).frame(width:46,height:46) }
                    .accessibilityLabel("Forward 5 seconds")
                Text(ClockText.time(clip.seconds)).frame(maxWidth:.infinity,alignment:.trailing)
            }.font(.caption.monospacedDigit())
        }.padding(18).buttonStyle(.plain).foregroundStyle(.white).background(Theme.dark,in:.rect(cornerRadius:23))
    }
}

import SwiftUI
import AVFoundation

struct LabEntry:View {
    @EnvironmentObject private var audio:Playback
    @Environment(Navigation.self) private var nav
    var body:some View {
        Button {
            audio.pause(release:true)
            nav.panel = .lab
        } label: {
            HStack(spacing:12) {
                Image(systemName:"waveform.badge.magnifyingglass")
                    .font(.system(size:24,weight:.semibold)).foregroundStyle(Theme.lime)
                    .frame(width:44,height:44).background(.white.opacity(0.09),in:.rect(cornerRadius:13))
                VStack(alignment:.leading,spacing:4) {
                    Text("Compare detectors").font(.system(.headline,design:.rounded,weight:.bold))
                    Text("Nemotron, Tuned & Apple Speech").font(.subheadline).foregroundStyle(.white.opacity(0.78))
                }
                Spacer()
                Image(systemName:"chevron.right").font(.body.bold()).foregroundStyle(Theme.lime)
            }.padding(.horizontal,15).padding(.vertical,14).foregroundStyle(.white)
                .background(Theme.dark,in:.rect(cornerRadius:19))
        }.buttonStyle(.plain).accessibilityIdentifier("open-lab")
    }
}

struct DetectorLab:View {
    var episode:QueueItem? = nil
    var offset:Double = 0
    var check:UUID? = nil
    @State private var checking = false
    @State private var checkStarted = false
    @StateObject private var player = ClipPlayer()
    @State private var run = LabRun()
    @State private var saved:LabSession?
    @State private var lastIndex = 0
    @State private var recorded:Date?
    @State private var showLongTest = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @State private var session:LabSession?
    @State private var mix = false
    @State private var index = 0
    @State private var budget = 500
    // LabEngine stays the original, measured pair used by the phone recorder.
    // Tuned 20 ms is a third replay only on the two digest-matched Mac tracks.
    private enum Track:String {
        case nemotron = "Nemotron", tuned = "Tuned 20 ms", apple = "Apple Speech"
        var id:String {
            switch self {
            case .nemotron: return "lab-nemo"
            case .apple: return "lab-apple"
            case .tuned: return "lab-tuned"
            }
        }
    }
    private struct PlaybackChoice: Equatable {
        let method: Track
        let sound: LabAudio
        let budget: Int
    }
    @State private var method = Track.nemotron
    @State private var comparingTuned = false
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var sound = LabAudio.bleep
    @State private var browse = false
    @State private var bars:[CGFloat] = []
    @State private var problem:String?
    @State private var retry = 0
    @State private var loadedMix: Bool?

    var body:some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:17) {
                    if run.running {
                        LabRunProgress(run:run)
                    } else if let session {
                        header(session)
                        controls(session)
                        if !comparingTuned {
                            let window = range(session)
                            AppleLabTranscript(trace:session.record.apple,window:window,
                                               score:session.result(.apple,budget),cursor:{ player.cursor }) {
                                player.seek($0)
                            }
                            .id("\(session.record.pcmSha256)-\(index)-\(session.local)")
                        }
                        if comparingTuned && session.tuned[budget] != nil {
                            Text("Tuned 20 ms uses the saved Mac replay. To run the new detector on this iPhone, choose it in the full episode player. Select Apple Speech for the original two-model phone test.")
                                .font(.footnote).foregroundStyle(Theme.soft)
                        } else { deviceChoices(session) }
                        if let error = run.problem {
                            Text(error).font(.footnote).foregroundStyle(Theme.soft)
                        }
                        LabScores(session:session,budget:budget,tuned:comparison(session))
                    } else if episode != nil {
                        Notice(symbol:"waveform",title:"Test on this iPhone",
                               detail:run.problem ?? "Compare the next 30 seconds using both models and all four delays.",
                               actionName:"Run test") { episodeTest() }
                    } else if let problem {
                        Notice(title:"Comparison unavailable",detail:problem,actionName:"Try again") { retry += 1 }
                    } else {
                        ProgressView("Checking the test audio…").frame(maxWidth:.infinity).padding(.top,90)
                    }
                }.padding(.horizontal,18).padding(.bottom,30)
            }.page().navigationTitle("Compare detectors").navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement:.confirmationAction) {
                        Button("Done") { close(); dismiss() }
                    }
                }
        }
        .task(id:"\(mix)-\(retry)") {
            if check != nil && !checkStarted {
                checkStarted = true
                checking = true
                if !ProcessInfo.processInfo.arguments.contains("-checkFullTrack") {
                    mix = true
                    return
                }
            }
            if session == nil || (episode == nil && loadedMix != mix) { await load() }
        }
        .onChange(of:run.problem) { _,issue in
            if checking,let issue,let id = check {
                DeviceCheck.error(issue,id:id)
                checking = false
            }
        }
        .sheet(isPresented:$browse) {
            if let session {
                LabClipBrowser(session:session,budget:budget,tuned:comparison(session),selected:index) { i in
                    choose(i,session)
                }
            }
        }
        .confirmationDialog("Run the full set on this iPhone?",isPresented:$showLongTest,titleVisibility:.visible) {
            Button("Run all 236 clips") {
                if let session { phoneTest(session,all:true) }
            }
            Button("Cancel",role:.cancel) {}
        } message: {
            Text("Nemotron and Apple Speech will run for about 19 minutes. The screen will stay awake. You can cancel at any time.")
        }
        // One tap can change both the detector and sound. Replace audio only once.
        .onChange(of:PlaybackChoice(method:method,sound:sound,budget:budget)) { _,choice in
            if session?.tuned[choice.budget] == nil { comparingTuned = false }
            refresh()
        }
        .onChange(of:phase) { _,p in if p != .active { close() }; if p == .background { run.cancel(interrupted:true) } }
        .onDisappear { close(); run.cancel() }
        .onReceive(NotificationCenter.default.publisher(for:AVAudioSession.routeChangeNotification)) { event in
            if event.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue {
                close()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for:AVAudioSession.interruptionNotification)) { _ in close() }
    }

    private func comparison(_ session:LabSession) -> LabResult? {
        comparingTuned ? session.tuned[budget]:nil
    }

    private func score(_ track:Track,in s:LabSession) -> LabResult {
        switch track {
        case .nemotron: return s.result(.nemotron,budget)
        case .apple: return s.result(.apple,budget)
        case .tuned: return s.tuned[budget] ?? s.result(.nemotron,budget)
        }
    }

    @ViewBuilder private func controls(_ s:LabSession) -> some View {
        let multiple = s.record.clips.count == 236
        let clip = s.record.clips[index]
        let window = range(s)
        let seconds = Double(window.count)/1000
        let current = score(method,in:s)
        let masks = current.cuts.filter { $0.overlaps(window) }
        let words = current.details.filter { window.contains($0.word.a) }
        VStack(spacing:13) {
            HStack(spacing:6) {
                if multiple {
                    Button {
                        close()
                        browse = true
                    } label: {
                        Label("Clip \(index+1) of \(s.record.clips.count)",systemImage:"list.bullet")
                            .font(.subheadline.bold()).foregroundStyle(Theme.lime).frame(minHeight:36)
                    }.accessibilityIdentifier("lab-clips")
                } else {
                    Text(s.record.clips.count == 12 ? "12 clips · 8 targets":s.source).font(.subheadline.bold()).lineLimit(1)
                }
                Spacer()
                Text(multiple ? clip.kindText:s.labeled ? "Explicit audio":"Unlabeled").font(.caption.weight(.medium))
                    .foregroundStyle(.white.opacity(0.78))
            }
            LabWave(bars:bars,window:window,words:words.map(\.word),
                    cuts:sound == .original ? []:masks,player:player) { player.seek($0) }
            HStack(spacing:6) {
                ClipElapsed(player:player)
                Spacer()
                if !words.isEmpty {
                    Capsule().fill(Theme.lime).frame(width:11,height:3)
                    Text("Target")
                }
                Capsule().fill(Theme.orange).frame(width:11,height:3)
                Text(sound == .original ? "Original":"\(masks.count) "+(masks.count == 1 ? "edit":"edits"))
                Spacer()
                Text(ClockText.time(ceil(seconds)))
            }.font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.85))
            HStack(spacing:17) {
                Button { move(-1,s) } label: { Image(systemName:"backward.end.fill").frame(width:42,height:44) }
                    .accessibilityLabel(multiple ? "Previous clip":"Previous word").accessibilityIdentifier("lab-previous")
                Button { player.seek(max(0,player.cursor-5)) } label: {
                    Image(systemName:"gobackward.5").frame(width:28,height:44)
                }.accessibilityLabel("Back 5 seconds")
                Button { player.playing ? player.pause():player.play() } label: {
                    Image(systemName:player.playing ? "pause.fill":"play.fill").font(.title3.bold())
                        .frame(width:55,height:55).background(Theme.lime,in:Circle()).foregroundStyle(Theme.dark)
                }.accessibilityLabel(player.playing ? "Pause":"Play").accessibilityIdentifier("lab-play")
                Button { player.seek(0); player.play() } label: {
                    Image(systemName:"arrow.counterclockwise").frame(width:28,height:44)
                }.accessibilityLabel("Replay from start").accessibilityIdentifier("lab-replay")
                Button { move(1,s) } label: { Image(systemName:"forward.end.fill").frame(width:42,height:44) }
                    .accessibilityLabel(multiple ? "Next clip":"Next word").accessibilityIdentifier("lab-next")
            }.font(.system(size:18,weight:.semibold)).buttonStyle(.plain)
        }.foregroundStyle(.white).padding(.horizontal,16).padding(.top,10).padding(.bottom,17)
            .background(Theme.dark,in:.rect(cornerRadius:23))
        if let issue = player.issue { Text(issue).font(.footnote).foregroundStyle(.red) }
        VStack(alignment:.leading,spacing:10) {
            Eyebrow(text:"Playback delay").foregroundStyle(Theme.soft)
            Text("All detectors use the same delay here. Your episode settings stay the same.")
                .font(.footnote).foregroundStyle(Theme.soft)
            HStack(spacing:5) {
                ForEach(LabPolicy.budgets,id:\.self) { time in
                    Button { budget = time } label: {
                        Text(LabPolicy.title(time)).font(.subheadline.weight(.semibold)).monospacedDigit()
                            .lineLimit(1).minimumScaleFactor(0.85).frame(maxWidth:.infinity,minHeight:39)
                            .foregroundStyle(time == budget ? Theme.paper:Theme.ink)
                            .background(time == budget ? Theme.ink:Theme.tile,in:Capsule())
                    }.buttonStyle(.plain).disabled(time == 3000 && method == .tuned)
                        .opacity(time == 3000 && method == .tuned ? 0.4:1)
                        .accessibilityIdentifier("lab-budget-\(time)")
                        .accessibilityAddTraits(time == budget ? .isSelected:[])
                }
            }
            let hasTuned = s.tuned[budget] != nil
            let tracks:[Track] = hasTuned ? [.nemotron,.tuned,.apple]:[.nemotron,.apple]
            let layout = typeSize.isAccessibilitySize ? AnyLayout(VStackLayout(spacing:7)):AnyLayout(HStackLayout(spacing:6))
            layout {
                ForEach(tracks,id:\.self) { track in
                    methodButton(track,session:s,window:window)
                }
            }
            Picker("Listen with",selection:$sound) {
                ForEach(LabAudio.allCases,id:\.self) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.segmented).accessibilityIdentifier("lab-audio")
            if budget == 3000 {
                Toggle(isOn:Binding(get:{ session?.shorter ?? false },set:{ enabled in
                    session?.shorter = enabled
                    refresh()
                })) {
                    VStack(alignment:.leading,spacing:3) {
                        Text("Shorter edits").font(.subheadline.bold())
                        Text(s.shorter ? "Cut up to 1.5 seconds before each alert. Both scores reflect the shorter edits." :
                             "The full buffer can erase nearby speech. Try limiting the cut to 1.5 seconds before each alert.")
                            .font(.caption).foregroundStyle(Theme.soft).fixedSize(horizontal:false,vertical:true)
                    }
                }.accessibilityIdentifier("lab-shorter")
            }
        }
    }

    private func methodButton(_ engine:Track,session s:LabSession,window:Range<Int>) -> some View {
        let picked = engine == method && sound != .original
        let three = s.tuned[budget] != nil
        let result = score(engine,in:s)
        let words = result.details.filter { window.contains($0.word.a) }
        let markers = result.cuts.filter { $0.overlaps(window) }
        let caption:String
        let detail:String
        if let first = words.first,words.count == 1 {
            caption = first.outcome.rawValue
            detail = first.readyAfter.map { "Alert +\($0) ms" } ?? "No match"
        } else if words.count > 1 {
            caption = "\(result.full)/\(words.count) full"
            detail = "\(result.partial) partial"
        } else {
            let duration = markers.reduce(0) { $0+$1.clamped(to:window).count }
            caption = s.labeled ? (markers.isEmpty ? "Clean":"Cut"):"\(markers.count) edits"
            detail = "\(duration) ms cut"
        }
        return Button {
            if engine != .nemotron { comparingTuned = engine == .tuned }
            method = engine
            if sound == .original { sound = .bleep }
        } label: {
            VStack(alignment:.leading,spacing:4) {
                HStack(spacing:3) {
                    Text(engine.rawValue).font(.system(three ? .footnote:.subheadline,design:.rounded,weight:.bold))
                        .lineLimit(typeSize.isAccessibilitySize ? 2:1).minimumScaleFactor(0.72)
                    Spacer(minLength:0)
                    if !three {
                        Image(systemName:picked ? "checkmark.circle.fill":"circle")
                            .font(.subheadline).foregroundStyle(picked ? Theme.green:Theme.soft)
                    }
                }
                Text(caption).font(.system(three ? .headline:.title3,design:.rounded,weight:.bold))
                    .lineLimit(1).minimumScaleFactor(0.78).padding(.top,3)
                Text(detail).font(.caption.monospacedDigit()).foregroundStyle(Theme.soft)
                    .lineLimit(typeSize.isAccessibilitySize ? 2:1).minimumScaleFactor(0.74)
            }.frame(maxWidth:.infinity,alignment:.leading).padding(three ? 10:13)
                .background(picked ? Theme.wash:Theme.tile,in:.rect(cornerRadius:16))
                .overlay(RoundedRectangle(cornerRadius:16).strokeBorder(picked ? Theme.green:Theme.line,lineWidth:picked ? 2:0.8))
                .contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityIdentifier(engine.id)
            .accessibilityAddTraits(picked ? .isSelected:[])
    }

    private func header(_ s:LabSession) -> some View {
        HStack {
            if s.local {
                Text(episode == nil ? (s.record.clips.count == 236 ? "Test clips":s.source):"Episode test")
                    .font(.system(.title2,design:.rounded,weight:.bold)).lineLimit(1)
            } else {
                Menu {
                    Button("236 test clips") { mix = false }
                    Button("51-second podcast mix") { mix = true }
                } label: {
                    HStack(spacing:6) {
                        Text(mix ? "Podcast mix":"Test clips").font(.system(.title2,design:.rounded,weight:.bold))
                        Image(systemName:"chevron.down").font(.subheadline.bold())
                    }.frame(minHeight:40)
                }.accessibilityIdentifier("lab-source")
            }
            Spacer()
            Label(s.local ? "This iPhone":"Mac replay",systemImage:s.local ? "iphone":"desktopcomputer")
                .font(.caption.weight(.medium)).foregroundStyle(Theme.soft)
        }.padding(.bottom,-8)
    }

    @ViewBuilder private func deviceChoices(_ s:LabSession) -> some View {
        if s.local && saved != nil {
            Button {
                close()
                if let saved {
                    index = lastIndex
                    session = saved
                    self.saved = nil
                    refresh(reset:true)
                }
            } label: {
                Label("Back to Mac replay",systemImage:"arrow.uturn.backward")
            }.buttonStyle(Primary()).accessibilityIdentifier("lab-back")
        } else if episode != nil {
            Button("Run both again") { episodeTest() }.buttonStyle(Primary())
        } else if #available(iOS 26,*),NemoMetal.bundled {
            let seconds = (range(s).count + 3999)/1000
            VStack(spacing:7) {
                Button { phoneTest(s,all:false) } label: {
                    Label("Run on iPhone · ~\(seconds) sec",systemImage:"iphone")
                }.buttonStyle(Primary()).accessibilityIdentifier("lab-run")
                Text(mix ? "Compare Nemotron and Apple Speech on the full mix.":"Retest Nemotron and Apple Speech from silence on this clip.")
                    .font(.caption).foregroundStyle(Theme.soft).multilineTextAlignment(.center)
                if let recorded {
                    Button {
                        close()
                        Task {
                            do {
                                let result = try await LabArchive.load(s)
                                guard session?.record.pcmSha256 == result.record.pcmSha256 && !run.running else { return }
                                saved = s
                                lastIndex = index
                                session = result
                                refresh(reset:true)
                            } catch { run.problem = error.localizedDescription }
                        }
                    } label: {
                        Label("iPhone results · "+recorded.formatted(date:.abbreviated,time:.shortened),systemImage:"clock.arrow.circlepath")
                    }.font(.footnote.weight(.semibold)).frame(minHeight:38)
                }
                if !mix {
                    Button("Run all 236 on iPhone · 19 min") { showLongTest = true }
                        .font(.subheadline.bold()).frame(minHeight:38)
                }
            }
        }
    }

    private func phoneTest(_ s:LabSession,all:Bool) {
        close()
        let window = range(s)
        let name = mix ? "Podcast mix":"Clip \(index+1)"
        run.start(inspectSpeech:!checking) {
            if all { return LabInput(pcm:s.pcm,clips:s.record.clips,source:"Test clips",labeled:true) }
            return LabInput.excerpt(s,range:window,name:name)
        } completion: { live in
            if checking,let id = check {
                DeviceCheck.write(live,id:id)
                checking = false
            }
            if let date = LabArchive.save(live) { recorded = date }
            saved = s
            lastIndex = index
            if !all { index = 0 }
            session = live
            session?.shorter = s.shorter
            refresh(reset:true)
        }
    }

    private func episodeTest() {
        guard let episode else { return }
        close()
        run.start {
            try await LabInput.episode(episode.mediaURL,start:offset,title:episode.episode.title)
        } completion: { live in
            session = live
            index = 0
            refresh(reset:true)
        }
    }

    private func load() async {
        close()
        index = 0
        session = nil
        saved = nil
        problem = nil
        run.problem = nil
        if episode != nil { episodeTest(); return }
        do {
            let loaded = try await LabSession.load(mix:mix)
            try Task.checkCancellation()
            loadedMix = mix
            session = loaded
            recorded = LabArchive.last(loaded)
            refresh(reset:true)
            if checking { phoneTest(loaded,all:!mix) }
        } catch {
            if !Task.isCancelled {
                problem = error.localizedDescription
                if checking,let id = check { DeviceCheck.error(error.localizedDescription,id:id); checking = false }
            }
        }
    }

    private func range(_ s:LabSession) -> Range<Int> {
        if s.record.clips.count != 236 { return 0..<s.record.duration }
        let clip = s.record.clips[index]
        return max(0,clip.a-100)..<min(s.record.duration,clip.b+100)
    }

    private func refresh(reset:Bool = false) {
        guard let s = session else { return }
        let w = range(s)
        let raw = s.pcm[w.lowerBound*16..<min(w.upperBound*16,s.pcm.count)]
        if reset {
            let step = max(1,(raw.count+117)/118)
            bars = stride(from:raw.startIndex,to:raw.endIndex,by:step).map { from in
                let peak = raw[from..<min(from+step,raw.endIndex)].reduce(0) { max($0,abs(Int($1))) }
                return sqrt(CGFloat(peak)/32768)
            }
        }
        if s.tuned[budget] == nil && method == .tuned {
            method = .nemotron
            comparingTuned = false
        }
        let data = LabPolicy.render(raw,cuts:score(method,in:s).cuts,sound:sound)
        player.setAudio(PairedPCM.wav(data),reset:reset)
    }

    private func choose(_ i:Int,_ s:LabSession) {
        let playing = player.playing
        index = (i+s.record.clips.count)%s.record.clips.count
        refresh(reset:true)
        if playing { player.play() }
    }

    private func move(_ step:Int,_ s:LabSession) {
        if s.record.clips.count == 236 { choose(index+step,s); return }
        let score = score(method,in:s)
        let times = s.record.words.isEmpty ? score.cuts.map(\.lowerBound):s.record.words.map(\.a)
        let stops = times.map { max(0,Double($0)/1000-0.85) }
        if step > 0 { player.seek(stops.first { $0 > player.cursor+0.15 } ?? stops.first ?? 0) }
        else { player.seek(stops.last { $0 < player.cursor-0.35 } ?? stops.last ?? 0) }
    }

    private func close() { player.pause(release:true) }
}

private struct LabWave:View {
    let bars:[CGFloat]
    let window:Range<Int>
    let words:[LabWord]
    let cuts:[Range<Int>]
    let player: ClipPlayer
    private var cursor: Double { player.cursor }
    let seek:(Double)->Void

    var body:some View {
        GeometryReader { proxy in
            Canvas { ctx,size in
                let width = size.width/CGFloat(max(1,bars.count))
                let perMS = size.width/CGFloat(max(1,window.count))
                for (i,value) in bars.enumerated() {
                    let h = max(2.5,value*(size.height-12))
                    let rect = CGRect(x:CGFloat(i)*width,y:(size.height-h)/2,width:max(1,width*0.62),height:h)
                    ctx.fill(Path(roundedRect:rect,cornerRadius:1),with:.color(.white.opacity(0.65)))
                }
                for mask in cuts {
                    let cut = mask.clamped(to:window)
                    let r = CGRect(x:CGFloat(cut.lowerBound-window.lowerBound)*perMS,y:1,
                                   width:max(2,CGFloat(cut.count)*perMS),height:size.height-8)
                    ctx.fill(Path(roundedRect:r,cornerRadius:3),with:.color(Theme.orange.opacity(0.82)))
                }
                for word in words {
                    let r = CGRect(x:CGFloat(word.a-window.lowerBound)*perMS,y:size.height-4,
                                   width:max(3,CGFloat(word.b-word.a)*perMS),height:4)
                    ctx.fill(Path(roundedRect:r,cornerRadius:2),with:.color(Theme.lime))
                }
                let x = min(size.width-2,CGFloat(cursor)*1000*perMS)
                ctx.fill(Path(CGRect(x:x,y:0,width:2,height:size.height)),with:.color(.white))
            }.contentShape(Rectangle()).gesture(DragGesture(minimumDistance:0).onChanged { gesture in
                seek(Double(gesture.location.x/max(1,proxy.size.width))*Double(window.count)/1000)
            })
        }.frame(height:66).accessibilityElement().accessibilityLabel("Seek in recording")
            .accessibilityValue(ClockText.time(cursor))
            .accessibilityAdjustableAction { direction in seek(cursor+(direction == .increment ? 1:-1)) }
    }
}

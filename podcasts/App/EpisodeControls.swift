import SwiftUI

struct EpisodeControls:View {
    @EnvironmentObject private var audio:Playback
    @EnvironmentObject private var nav:Navigation
    @State private var explaining = false
    @Environment(\.dynamicTypeSize) private var typeSize

    private var enabled:Bool { audio.mode != .original }
    private var engines:[FilterEngine] {
        var list:[FilterEngine] = []
        if NemoMetal.bundled { list.append(.nemotron) }
        if NemoRapid.bundled { list.append(.rapid) }
        if audio.speechReady != false { list.append(.speech) }
        if audio.speechReady == false || list.count < 2 || audio.preferredEngine == .compact { list.append(.compact) }
        return list
    }

    var body:some View {
        VStack(alignment:.leading,spacing:9) {
            HStack(spacing:6) {
                Image(systemName:enabled ? "waveform":"speaker.wave.2")
                    .foregroundStyle(Theme.lime).font(.subheadline)
                Text(activeName).font(.subheadline.weight(.semibold)).foregroundStyle(.white).lineLimit(1)
                    .minimumScaleFactor(0.78).accessibilityIdentifier("episode-active")
                Spacer(minLength:0)
                Text(readout).font(.caption.monospacedDigit())
                    .foregroundStyle(audio.switching ? Theme.lime:.white.opacity(0.84))
                    .lineLimit(1).minimumScaleFactor(0.75).accessibilityIdentifier("filter-status")
            }
            choices(SoundMode.allCases,selection:audio.mode,tint:Theme.lime,
                    title:{ $0.rawValue },id:{ "episode-"+$0.rawValue },choose:audio.select)
            VStack(alignment:.leading,spacing:5) {
                HStack {
                    Text("Detector").font(.caption.weight(.semibold)).foregroundStyle(.white.opacity(0.8))
                    Spacer()
                    DetectorGuideLink(style:.player)
                }
                choices(engines,selection:audio.preferredEngine,tint:.white,
                        title:{ $0.rawValue },id:{ "detector-"+$0.rawValue },choose:audio.choose)
                HStack {
                    Button { explaining = true } label: {
                        HStack(spacing:5) {
                            Text("Lookahead")
                            Image(systemName:"info.circle")
                        }.font(.caption.weight(.semibold)).frame(minHeight:28)
                            .foregroundStyle(.white.opacity(0.85)).contentShape(Rectangle())
                    }.accessibilityLabel("How lookahead works")
                    Spacer()
                    if audio.preferredEngine.usesMetal {
                        Text("In background · \(audio.backgroundEngine.rawValue)")
                            .font(.caption2).foregroundStyle(.white.opacity(0.72)).lineLimit(1).minimumScaleFactor(0.8)
                    }
                }
                choices(audio.availableLookaheads,selection:audio.lookahead,tint:.white,
                        title:{ $0.title },id:{ "lookahead-\($0.rawValue)" },choose:audio.setLookahead)
            }.disabled(!enabled).opacity(enabled ? 1:0.48)
            if audio.speechReady == false {
                if #available(iOS 26,*) {
                    Button("Set up Apple Speech in Settings") { nav.panel = .preferences }
                        .font(.footnote.weight(.semibold)).foregroundStyle(Theme.lime).padding(.vertical,5)
                }
            }
        }
        .padding(13).background(.white.opacity(0.105),in:.rect(cornerRadius:20))
        .alert("How lookahead works",isPresented:$explaining) {
            Button("Got it",role:.cancel) {}
        } message: {
            Text("Lookahead limits how much future speech can affect a cut. Try Nemotron at 500 ms for podcasts.\n\nNemotron checks sound and spelling every 80 ms. Tuned 20 ms checks sound alone every 20 ms. Both can use 500 ms of lookahead.\n\nApple Speech checks every 250 ms at the short settings. A 100 ms limit only lets it change the last 100 ms of each check.\n\nQueued audio is already filtered. Changes take effect as it plays out. When you leave the app, \(audio.backgroundEngine.rawValue) takes over for either Nemotron.")
        }
    }

    private func choices<T:Hashable>(_ values:[T],selection:T,tint:Color,title:@escaping (T)->String,
                                     id:@escaping (T)->String,choose:@escaping (T)->Void) -> some View {
        let columns = typeSize.isAccessibilitySize ? min(2,values.count):values.count
        return LazyVGrid(columns:Array(repeating:GridItem(.flexible(minimum:0),spacing:3),count:columns),spacing:3) {
            ForEach(values,id:\.self) { value in
                let chosen = selection == value
                Button { choose(value) } label: {
                    Text(title(value)).font(values.count > 3 ? .caption.weight(.bold):.subheadline.weight(.semibold))
                        .lineLimit(typeSize.isAccessibilitySize ? 2:1).minimumScaleFactor(0.72)
                        .foregroundStyle(chosen ? Theme.dark:Color.white)
                        .frame(maxWidth:.infinity,minHeight:44)
                        .background(chosen ? tint:.clear,in:.rect(cornerRadius:11))
                        .contentShape(Rectangle())
                }.accessibilityAddTraits(chosen ? .isSelected:[])
                    .accessibilityIdentifier(id(value))
            }
        }.padding(3).background(.black.opacity(0.22),in:.rect(cornerRadius:14))
    }

    private var activeName:String {
        if !enabled { return "Filter off" }
        let actual = audio.applied ?? audio.selectedFilter
        if actual.engine == .rapid { return "Tuned · "+actual.lookahead.title+" ahead" }
        return actual.engine.rawValue+" · "+actual.lookahead.title
    }

    private var readout:String {
        if !enabled { return "Original audio" }
        if audio.issue != nil { return "Stopped" }
        if audio.loading { return "Scanning…" }
        if audio.switching { return "Switching…" }
        let count = audio.cuts == 1 ? "1 cut":"\(audio.cuts) cuts"
        if audio.length > 0 && audio.position >= audio.length { return "Finished · "+count }
        if !audio.playing { return "Paused · "+count }
        return String(format:"%.1f s queued",audio.queued)+" · "+count
    }
}

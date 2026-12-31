import SwiftUI

extension SoundMode {
    var listenerTitle:String {
        switch self {
        case .bleep: return "Bleep"
        case .mute: return "Mute"
        case .original: return "Off"
        }
    }
    var listenerDetail:String {
        switch self {
        case .bleep: return "Replaces detected words with a tone."
        case .mute: return "Replaces detected words with silence."
        case .original: return "Plays the original audio without filtering."
        }
    }
}

struct LanguagePicker:View {
    @EnvironmentObject private var audio:Playback
    @Environment(\.dynamicTypeSize) private var type
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var active
    var player = false

    var body:some View {
        let layout = type.isAccessibilitySize ? AnyLayout(VStackLayout(spacing:4)):AnyLayout(HStackLayout(spacing:4))
        layout {
            ForEach([SoundMode.bleep,.mute,.original],id:\.self) { mode in
                let selected = (player ? audio.mode : audio.episodeMode) == mode
                Button { audio.select(mode,forEpisodes:!player) } label: {
                    Text(mode.listenerTitle).font(Theme.label(16,relativeTo:.body))
                        .frame(maxWidth:.infinity,minHeight:44)
                        .background {
                            if selected {
                                RoundedRectangle(cornerRadius:12,style:.continuous)
                                    .fill(player ? Theme.lime:Theme.ink)
                                    .matchedGeometryEffect(id:"mode",in:active)
                            }
                        }
                        .foregroundStyle(selected ? (player ? Theme.dark:Theme.paper) : (player ? .white:Theme.ink))
                        .contentShape(Rectangle())
                }.buttonStyle(.plain)
                    .accessibilityAddTraits(selected ? .isSelected:[])
                    .accessibilityHint(mode.listenerDetail)
                    .accessibilityIdentifier((player ? "episode-":"settings-")+mode.rawValue)
            }
        }.padding(4)
            .background(player ? Color.white.opacity(0.105):Theme.wash,in:.rect(cornerRadius:16))
            .animation(reduceMotion ? nil:.snappy(duration:0.23),value:player ? audio.mode : audio.episodeMode)
    }
}

struct LookaheadSuggestion:View {
    @EnvironmentObject private var audio:Playback
    var player = false

    private var reason:String {
        switch audio.preferredEngine {
        case .tiny: return "TinyASR checks the next 3 seconds of the episode before you hear them."
        case .nemotron: return "500 ms gives Nemotron time to check sound and spelling."
        case .rapid: return "250 ms is a good starting point for testing shorter delays."
        case .speech: return "2 s gives Apple Speech time to finish more words before playback."
        case .compact: return "2 s gives this smaller model more time to detect words."
        }
    }

    var body:some View {
        let suggested = audio.preferredEngine.recommendedLookahead
        if audio.lookahead == suggested {
            Text(reason).font(.footnote).foregroundStyle(player ? Color.white.opacity(0.78) : Theme.soft)
                .fixedSize(horizontal:false,vertical:true)
        } else {
            Button { audio.setLookahead(suggested) } label: {
                Label("Use suggested \(suggested.title)",systemImage:"arrow.counterclockwise")
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(player ? Theme.lime : Theme.green)
                    .frame(minHeight:36).contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityIdentifier("reset-lookahead")
        }
    }
}

struct EpisodeControls:View {
    @EnvironmentObject private var audio:Playback
    @Environment(Navigation.self) private var nav
    @State private var explaining = false
    @Environment(\.dynamicTypeSize) private var typeSize

    private var enabled:Bool { audio.mode != .original }
    private var engines:[FilterEngine] {
        let all = audio.availability.engines
        if all.count > 2 && audio.speechReady != false && audio.preferredEngine != .compact {
            return all.filter { $0 != .compact }
        }
        return all
    }

    var body:some View {
        VStack(alignment:.leading,spacing:9) {
            HStack(spacing:6) {
                Image(systemName:enabled ? "waveform":"speaker.wave.2")
                    .foregroundStyle(Theme.lime).font(.subheadline)
                Text(activeName).font(.subheadline.weight(.semibold)).foregroundStyle(.white).lineLimit(1)
                    .minimumScaleFactor(0.78).accessibilityIdentifier("episode-active")
                Spacer(minLength:0)
                FilterReadout(enabled:enabled)
            }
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
                        Text("Background · \(audio.backgroundLabel)")
                            .font(.caption2).foregroundStyle(.white.opacity(0.72)).lineLimit(1).minimumScaleFactor(0.8)
                    }
                }
                choices(audio.availableLookaheads,selection:audio.lookahead,tint:.white,
                        title:{ $0.title },id:{ "lookahead-\($0.rawValue)" },choose:audio.setLookahead)
                LookaheadSuggestion(player:true)
            }.disabled(!enabled).opacity(enabled ? 1:0.48)
            if !enabled {
                Text("Tap Hide to turn on Bleep or Mute.").font(.footnote).foregroundStyle(Theme.lime)
            }
            if audio.speechReady == false {
                if #available(iOS 26,*) {
                    Button("Set up Apple Speech in Settings") { nav.panel = .advanced }
                        .font(.footnote.weight(.semibold)).foregroundStyle(Theme.lime).padding(.vertical,5)
                }
            }
        }
        .padding(13).background(.white.opacity(0.105),in:.rect(cornerRadius:20))
        .alert("How lookahead works",isPresented:$explaining) {
            Button("Got it",role:.cancel) {}
        } message: {
            Text("Lookahead is how far into a podcast each detector can listen before a cut. Your choice is saved separately for each detector.\n\n\(audio.availability.tiny ? "TinyASR reads 3 seconds ahead for podcasts. " : "")For shorter previews, try Nemotron at 500 ms or Tuned at 250 ms. Apple Speech starts at 2 s and can show a live transcript.\n\nAlready filtered audio plays first when you switch. \(audio.backgroundExplanation)")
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
        guard let actual = audio.applied ?? audio.selectedFilter else { return "Filter unavailable" }
        if actual.engine == .rapid { return "Tuned · "+actual.lookahead.title+" ahead" }
        return actual.engine.rawValue+" · "+actual.lookahead.title
    }
}

private struct FilterReadout: View {
    let enabled: Bool
    @EnvironmentObject private var audio: Playback

    var body: some View {
        Text(readout).font(.caption.monospacedDigit())
            .foregroundStyle(audio.switching ? Theme.lime:.white.opacity(0.84))
            .lineLimit(1).minimumScaleFactor(0.75).accessibilityIdentifier("filter-status")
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

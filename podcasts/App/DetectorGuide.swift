import SwiftUI

// Aggregate research results only. This view has no path into inference,
// does not read listening history, and works without a network connection.
struct DetectorStudy:Decodable {
    struct Score:Decodable {
        let hits,full,open,ordinary,similar:Int
    }
    struct Row:Decodable,Identifiable {
        let ms,priorHits:Int
        let staged,tuned:Score
        let prior:String
        var id:Int { ms }
        var recommendation:FilterEngine { tuned.hits > staged.hits ? .rapid:.nemotron }
        var best:Int { max(staged.hits,tuned.hits) }
        var reason:String {
            switch ms {
            case 100: return "The faster checks catch more starts, but most words still get through at least partly."
            case 250: return "The new model is clearly ahead of the original. It only narrowly beat the earlier fine-tune and cut more nearby audio."
            default: return "The original can use the spelling to catch late words. It left 101 words fully audible, compared with 222 for the fine-tune."
            }
        }
    }
    let n:Int
    let rows:[Row]
    static let shared:Self? = {
        guard let url = Bundle.main.url(forResource:"DetectorGuide",withExtension:"json"),
              let data = try? Data(contentsOf:url),
              let study = try? JSONDecoder().decode(Self.self,from:data),
              study.n == 938,study.rows.map(\.ms) == [100,250,500] else { return nil }
        return study
    }()
}

/// Shared by Advanced settings and the optional controls in Now Playing.
struct DetectorGuideLink:View {
    enum Style { case player,settings }
    let style:Style
    @State private var open = false
    var body:some View {
        if let study = DetectorStudy.shared {
            Button { open = true } label: {
                switch style {
                case .player:
                    Label("Test results",systemImage:"chart.bar.xaxis")
                        .font(.caption.bold()).foregroundStyle(Theme.lime).frame(minHeight:36)
                case .settings:
                    Label("Detector results & presets",systemImage:"chart.bar.xaxis")
                }
            }.buttonStyle(.plain).accessibilityIdentifier("detector-guide")
                .sheet(isPresented:$open) { DetectorGuide(study:study) }
        }
    }
}

private struct DetectorGuide:View {
    @EnvironmentObject private var audio:Playback
    @Environment(\.dismiss) private var dismiss
    @State private var ms = 500
    let study:DetectorStudy
    private var row:DetectorStudy.Row { study.rows.first { $0.ms == ms } ?? study.rows[2] }
    private var enabled:Bool { row.recommendation == .rapid ? NemoRapid.bundled:NemoMetal.bundled }
    private var percent:String { String(format:"%.1f%%",100*Double(row.best)/Double(study.n)) }

    var body:some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:20) {
                    VStack(alignment:.leading,spacing:13) {
                        Eyebrow(text:"Recommended for podcasts").foregroundStyle(Theme.lime)
                        Text(audio.availability.tiny ? "TinyASR · 3 s" : "Nemotron · 500 ms")
                            .font(.system(.title,design:.rounded,weight:.bold))
                        Text(audio.availability.tiny
                             ? "TinyASR reads ahead to place cuts around words. On a 19-minute mix tested on Mac, it covered 105 of 116 words with the first sound allowed. It touched 4 of 120 clean clips. Nemotron at 500 ms covered 89 and touched 9."
                             : "A half second of lookahead gives the recognizer time to identify words that sounded ambiguous at first.")
                            .font(.subheadline).foregroundStyle(.white.opacity(0.87))
                        if audio.availability.tiny {
                            Button {
                                audio.setDetector(.tiny,lookahead:.threeSeconds)
                                if audio.mode == .original { audio.select(.bleep) }
                                dismiss()
                            } label: {
                                Text(audio.mode == .original ? "Use TinyASR and turn on Bleep" : "Use TinyASR · 3 s")
                                    .font(.subheadline.bold()).frame(minHeight:44)
                            }.buttonStyle(.plain).foregroundStyle(Theme.lime).accessibilityIdentifier("results-tiny")
                        }
                    }.frame(maxWidth:.infinity,alignment:.leading).padding(19)
                        .foregroundStyle(.white).background(Theme.dark,in:.rect(cornerRadius:22))
                    VStack(alignment:.leading,spacing:10) {
                        SectionTitle(title:"Caught in time",detail:"\(study.n) WORDS")
                        Text("These shorter deadlines compare the two Nemotron detectors on a separate clip test. Only the first sound could be audible.")
                            .font(.footnote).foregroundStyle(Theme.soft)
                        ForEach(study.rows) { r in
                            Button { ms = r.ms } label: {
                                HStack(spacing:12) {
                                    Text("\(r.ms) ms").font(.subheadline.bold()).monospacedDigit()
                                        .frame(minWidth:63,alignment:.leading)
                                    VStack(alignment:.leading,spacing:5) {
                                        Text(r.recommendation.rawValue).font(.footnote.weight(.semibold))
                                        bar(r.best,active:true)
                                    }
                                    Text("\(r.best)").font(.headline.monospacedDigit())
                                    Image(systemName:ms == r.ms ? "checkmark.circle.fill":"circle")
                                        .foregroundStyle(ms == r.ms ? Theme.green:Theme.soft)
                                }.padding(13).background(ms == r.ms ? Theme.wash:Theme.tile,in:.rect(cornerRadius:15))
                                    .contentShape(Rectangle())
                            }.buttonStyle(.plain)
                                .accessibilityLabel("\(r.ms) milliseconds, \(r.recommendation.rawValue), \(r.best) of \(study.n) words")
                                .accessibilityAddTraits(ms == r.ms ? .isSelected:[])
                                .accessibilityIdentifier("results-\(r.ms)")
                        }
                    }
                    VStack(alignment:.leading,spacing:12) {
                        SectionTitle(title:"\(row.ms) ms",detail:"\(percent) ON TIME")
                        score("Nemotron",row.staged,active:row.recommendation == .nemotron)
                        score("Tuned 20 ms",row.tuned,active:row.recommendation == .rapid)
                        Text(row.reason).font(.subheadline.weight(.medium))
                        Text("False alerts are counts on 10.36 hours of ordinary speech and 1.88 hours of similar sounds, respectively.")
                            .font(.footnote).foregroundStyle(Theme.soft)
                        if row.ms != 500 {
                            Text("Earlier research leader · \(row.prior) caught \(row.priorHits) of \(study.n). This was a separate experiment.")
                                .font(.footnote).foregroundStyle(Theme.soft)
                        }
                    }.padding(17).background(Theme.tile,in:.rect(cornerRadius:19))
                    explanation
                    Text("Research replay · 10,610 clips · 10 ms edits. These are tests with simulated playback deadlines. They don’t measure your listening, phone speed or Apple Speech. A continuous replay of 116 of the same words also favored Nemotron at 500 ms. At 250 ms, the new model raised one more false alert than the earlier fine-tune on that replay.")
                        .font(.footnote).foregroundStyle(Theme.soft)
                }.padding(18).frame(maxWidth:620)
            }.safeAreaInset(edge:.bottom,spacing:0) {
                if enabled {
                    VStack(spacing:5) {
                        Button {
                            if let limit = EpisodeLookahead(rawValue:row.ms) {
                                audio.setDetector(row.recommendation,lookahead:limit)
                                if audio.mode == .original { audio.select(.bleep) }
                                dismiss()
                            }
                        } label: {
                            Text("Use \(row.recommendation.rawValue) · \(row.ms) ms")
                        }.buttonStyle(Primary()).accessibilityIdentifier("results-apply")
                        if audio.mode == .original {
                            Text("This turns Bleep on.").font(.footnote).foregroundStyle(Theme.soft)
                        }
                    }.frame(maxWidth:620).padding(.horizontal,18).padding(.vertical,10)
                        .frame(maxWidth:.infinity).background(.regularMaterial)
                }
            }.page().navigationTitle("Detector results").navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement:.confirmationAction) { Button("Done") { dismiss() } } }
        }.tint(Theme.green).presentationDragIndicator(.visible)
    }

    private func bar(_ count:Int,active:Bool) -> some View {
        GeometryReader { proxy in
            Capsule().fill(Theme.line).overlay(alignment:.leading) {
                Capsule().fill(active ? Theme.green:Theme.soft)
                    .frame(width:proxy.size.width*CGFloat(count)/CGFloat(study.n))
            }
        }.frame(height:6).accessibilityHidden(true)
    }

    private func score(_ title:String,_ score:DetectorStudy.Score,active:Bool) -> some View {
        VStack(alignment:.leading,spacing:6) {
            HStack {
                Text(title).font(.subheadline.bold())
                Spacer()
                Text("\(score.hits) / \(study.n)").font(.subheadline.monospacedDigit().bold())
            }
            bar(score.hits,active:active)
            Text("\(score.full) fully muted · \(score.open) untouched\nFalse alerts · \(score.ordinary) ordinary / \(score.similar) similar")
                .font(.caption).monospacedDigit().foregroundStyle(Theme.soft)
        }.accessibilityElement(children:.combine)
    }

    private var explanation:some View {
        VStack(alignment:.leading,spacing:15) {
            SectionTitle(title:"How the detectors work")
            if audio.availability.tiny {
                note("TinyASR · podcast preview","A local recognizer estimates each word’s start and end. It checks overlapping sections for listed English words and common variants. Three seconds is how far it can read ahead in the episode.")
            }
            note("Check interval vs lookahead","An interval tells you how often the model can decide. Lookahead sets how far ahead of the playback position it can listen. The player queues already filtered audio separately.")
            note("Nemotron · sound + text","Also called staged Nemotron. Every 80 ms it can act on sound, reconsider a weaker start using the next 240 ms of speech, or rescue a miss when the recognizer spells out the word. It doesn’t wait for all three.")
            note("Tuned 20 ms · sound only","We fine-tuned all 24 speech layers to recognize words sooner. It checks every 20 ms and can extend a cut while the word continues. It has no text fallback.")
            note("Apple Speech · local transcript","Apple’s English recognizer finds words and estimates their timing. \(audio.backgroundExplanation)")
        }
    }
    private func note(_ name:String,_ copy:String) -> some View {
        VStack(alignment:.leading,spacing:4) {
            Text(name).font(.subheadline.bold())
            Text(copy).font(.subheadline).foregroundStyle(Theme.soft)
        }
    }
}

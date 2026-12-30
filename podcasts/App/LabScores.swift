import SwiftUI

struct LabScores: View {
    let session:LabSession
    let budget:Int
    let tuned:LabResult?
    @State private var details = false

    var body:some View {
        let a = session.result(.nemotron,budget)
        let b = tuned ?? session.result(.apple,budget)
        let words = session.record.words.count
        let clean = session.record.clips.filter { $0.events.isEmpty }.count
        VStack(alignment:.leading,spacing:13) {
            HStack(alignment:.firstTextBaseline) {
                Text(session.local ? "iPhone test":session.source == "Podcast mix" ? "Mix results":"All 236 clips")
                    .font(.system(.title3,design:.rounded,weight:.bold))
                Spacer()
                Text(session.shorter && budget == 3000 ? "3 sec · Short":LabPolicy.title(budget)).font(.subheadline.bold()).foregroundStyle(Theme.green)
            }
            Grid(alignment:.trailing,horizontalSpacing:11,verticalSpacing:12) {
                GridRow {
                    Text(" ").gridColumnAlignment(.leading)
                    Text("Nemotron")
                    Text(tuned == nil ? "Apple Speech":"Tuned 20 ms")
                }.font(.caption.bold()).foregroundStyle(Theme.soft)
                if session.labeled && words > 0 {
                    row("Matched",ratio(a.matched,words),ratio(b.matched,words))
                    row("Median alert",latency(a),latency(b))
                    row("By deadline",ratio(a.byStart,words),ratio(b.byStart,words))
                    row("Fully covered",ratio(a.full,words),ratio(b.full,words),highlight:true)
                    row("First sound OK",ratio(a.tailCovered,words),ratio(b.tailCovered,words))
                    row("Partial",String(a.partial),String(b.partial))
                    row("Heard intact",String(a.missed),String(b.missed))
                } else {
                    row("Alerts",String(session.record.nemotron.alerts.count),String(session.record.apple.alerts.count))
                    row("Playback edits",String(a.cuts.count),String(b.cuts.count))
                }
                if clean > 0 && session.labeled {
                    row("Clean clips cut",ratio(a.controlClips,clean),ratio(b.controlClips,clean))
                    row("Clean audio cut",time(a.controlMS),time(b.controlMS))
                }
                if details {
                    if session.labeled {
                        row("Extra alerts",String(a.unmatchedAlerts),String(b.unmatchedAlerts))
                        row("Unrelated cuts",String(a.unmatchedCuts),String(b.unmatchedCuts))
                    }
                    row("All audio cut",time(a.totalMS),time(b.totalMS))
                }
            }.font(.subheadline).monospacedDigit().frame(maxWidth:.infinity)
            if tuned == nil {
                Text("This test times live alerts. Podcast playback can finish short transcripts before you hear the audio.")
                    .font(.footnote).foregroundStyle(Theme.soft).fixedSize(horizontal:false,vertical:true)
            }
            Divider()
            DisclosureGroup("How to read this",isExpanded:$details) {
                VStack(alignment:.leading,spacing:10) {
                    Text(session.local
                         ? "Both detectors heard the same audio at normal speed on this iPhone. They started with empty speech history."
                         : "Both detectors heard this track continuously at normal speed on the Mac. The iPhone replays their saved alerts. Changing the delay never reruns recognition.")
                    if tuned != nil {
                        Text("Nemotron combines an 80 ms sound check with a spelling fallback. Tuned 20 ms checks the sound four times as often and can extend a cut while a word continues. Both replays reserve 20 ms and start edits on the same 20 ms grid.")
                        Text("This listening test uses recorded Mac timing. The dashboard’s main research comparison uses 10 ms edit precision and a stricter rule that requires the matching word alert to cover the edit.")
                    } else {
                        Text("Nemotron uses the 4-bit streaming model with our early detector and a text fallback. Apple Speech includes provisional English results. Both check the same six word forms.")
                        Text("Each alert replaces what’s still in the buffer and 240 ms after the last input. We reserve 20 ms for playback. A longer buffer can take out neighboring words. The time shown is the simulated playback delay.")
                    }
                    if session.labeled {
                        Text("Matched includes correct alerts that came too late. Median alert measures time from the labeled start to those alerts. By deadline counts alerts within the selected delay.")
                        Text("Fully covered counts words with no labeled audio left, including accidental coverage. A word heard intact may still have triggered a late alert.")
                        Text("First sound OK includes full cuts and cuts that cover everything after the estimated first sound. Where that estimate is missing we require a full cut. Speech boundaries are approximate.")
                        Text("Clean clips cut includes edits spilling in from nearby clips. Extra alerts have no matching word in the scoring window. Unrelated cuts touch no target at all.")
                        Text("NaturalVoices VC 870 h · Du and colleagues · CC BY. Independent speech excerpts have been joined with silence. The demo mix also uses fades and level changes. This sample has extra target words and sound-alikes.")
                        Link("View NaturalVoices",destination:URL(string:"https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h")!)
                        Link("Source licenses",destination:URL(string:"https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv")!)
                    }
                }.font(.footnote).foregroundStyle(Theme.soft).lineSpacing(2).padding(.top,9)
            }.font(.subheadline.weight(.semibold)).tint(Theme.green)
        }.padding(16).background(Theme.tile,in:.rect(cornerRadius:20))
    }

    private func latency(_ result:LabResult) -> String { result.medianResponseMS.map { "\($0) ms" } ?? "—" }
    private func ratio(_ n:Int,_ total:Int) -> String { "\(n)/\(total)" }
    private func time(_ ms:Int) -> String { String(format:"%.2f s",Double(ms)/1000) }

    private func row(_ text:String,_ a:String,_ b:String,highlight:Bool = false) -> some View {
        GridRow {
            Text(text).font(.footnote).frame(maxWidth:.infinity,alignment:.leading)
            Text(a).fontWeight(.semibold)
            Text(b).fontWeight(.semibold)
        }.foregroundStyle(highlight ? Theme.green:Theme.ink)
    }
}

struct LabClipBrowser:View {
    let session:LabSession
    let budget:Int
    let tuned:LabResult?
    let selected:Int
    let select:(Int)->Void
    @Environment(\.dismiss) private var dismiss
    @State private var filter = "All"
    @State private var search = ""

    private func verdict(_ clip:LabClip,alternative:Bool) -> String {
        let score = alternative ? (tuned ?? session.result(.apple,budget)):session.result(.nemotron,budget)
        if let word = clip.events.first {
            return score.details.first { $0.word.a == word.a }?.outcome.rawValue ?? "—"
        }
        return score.cuts.contains { $0.overlaps(clip.a..<clip.b) } ? "Cut":"Clean"
    }

    var body:some View {
        let all = session.record.clips
        let indices = all.indices.filter { i in
            let c = all[i]
            if !search.isEmpty && !c.clip.localizedCaseInsensitiveContains(search)
                && !c.events.contains(where:{ $0.word.localizedCaseInsensitiveContains(search) })
                && !String(i+1).hasPrefix(search) { return false }
            switch filter {
            case "Different": return verdict(c,alternative:false) != verdict(c,alternative:true)
            case "Targets": return !c.events.isEmpty
            case "Clean": return c.events.isEmpty
            default: return true
            }
        }
        NavigationStack {
            VStack(spacing:6) {
                Picker("Show",selection:$filter) {
                    ForEach(["All","Different","Targets","Clean"],id:\.self) { Text($0) }
                }.pickerStyle(.segmented).padding(.horizontal,16)
                HStack {
                    Text("\(indices.count) clips")
                    Spacer()
                    Text("Nemotron").frame(width:84)
                    Text(tuned == nil ? "Apple":"Tuned").frame(width:65)
                }.font(.caption.bold()).foregroundStyle(Theme.soft).padding(.horizontal,20).padding(.top,10)
                List(indices,id:\.self) { i in
                    let clip = all[i]
                    Button {
                        select(i)
                        dismiss()
                    } label: {
                        HStack {
                            VStack(alignment:.leading,spacing:3) {
                                Text("#\(i+1)   \(clip.kindText)").font(.subheadline.weight(.semibold))
                                Text(clip.clip).font(.caption2).foregroundStyle(Theme.soft)
                            }
                            Spacer()
                            Text(verdict(clip,alternative:false)).frame(width:84)
                            Text(verdict(clip,alternative:true)).frame(width:65)
                        }.font(.footnote.weight(.medium)).foregroundStyle(Theme.ink)
                            .padding(.vertical,4).contentShape(Rectangle())
                    }.listRowBackground(i==selected ? Theme.wash:Theme.paper)
                }.listStyle(.plain).scrollContentBackground(.hidden)
                    .overlay { if indices.isEmpty { ContentUnavailableView("No matching clips",systemImage:"waveform") } }
            }.page().navigationTitle("Clips at "+LabPolicy.title(budget)).navigationBarTitleDisplayMode(.inline)
                .searchable(text:$search,prompt:"Clip number, word or source")
                .toolbar { Button("Close") { dismiss() } }
        }
    }
}

import SwiftUI

private enum SpeechTime {
    static func stamp(_ ms:Int) -> String {
        let t = max(ms,0)
        return String(format:"%d:%02d.%03d",t/60_000,t/1000%60,t%1000)
    }

    static func interval(_ window:Range<Int>) -> String {
        stamp(window.lowerBound)+" – "+stamp(window.upperBound)
    }
}

// A small, private inspector in the expanded player. It reads the exact windows
// already used to render the podcast. Opening it never starts a second recognizer.
struct ApplePlayerTranscript:View {
    @EnvironmentObject private var audio:Playback
    var body:some View {
        VStack(alignment:.leading,spacing:5) {
            Button {
                audio.inspectSpeech(audio.transcriptID == nil)
            } label: {
                HStack {
                    Label("Apple transcript",systemImage:"text.bubble")
                    Spacer()
                    Text(audio.transcriptID == nil ? "Show":"Hide").foregroundStyle(Theme.lime)
                }.font(Theme.label(16)).frame(minHeight:44).contentShape(Rectangle())
            }.accessibilityIdentifier("apple-transcript")
            if let token = audio.transcriptID {
                PlayerSpeechWindows(windows:audio.speechWindows,position:Int(audio.position*1000),playing:audio.playing)
                    .id(token)
            } else {
                Text("Shows uncensored words from the filter on this device.")
                    .font(.caption).foregroundStyle(.white.opacity(0.78))
            }
        }.frame(maxWidth:.infinity,alignment:.leading)
    }
}

struct PlayerSpeechWindows:View {
    let windows:[SpeechWindow]
    let position:Int
    let playing:Bool
    @State private var selected:Int?

    var body:some View {
        VStack(alignment:.leading,spacing:10) {
            // The worker scans ahead. Follow the audio being heard, not the
            // newest analysis result in the playback queue.
            let visible = windows.prefix { $0.committed.lowerBound <= position }
            if let latest = visible.indices.last {
                let index = visible.firstIndex { $0.id == selected } ?? latest
                let w = windows[index]
                HStack {
                    Text(SpeechTime.interval(w.read)).monospacedDigit()
                    Spacer()
                    Text("WINDOW").font(Theme.label(11,relativeTo:.caption)).tracking(1)
                }.font(.caption).foregroundStyle(.white.opacity(0.78))
                Text(verbatim:w.text.trimmed.nonempty ?? "No speech returned")
                    .font(.body).lineSpacing(3).fixedSize(horizontal:false,vertical:true)
                    .accessibilityIdentifier("transcript-window")
                if !w.matches.isEmpty {
                    Text("Matched " + w.matches.map(\.token).joined(separator:", "))
                        .font(Theme.label(15)).foregroundStyle(Theme.lime)
                }
                Divider().overlay(.white.opacity(0.2))
                VStack(alignment:.leading,spacing:3) {
                    Text(w.cuts.isEmpty ? "No cut in this slice":"Cut in this slice")
                        .foregroundStyle(w.cuts.isEmpty ? Color.white:Theme.lime)
                        .font(.subheadline.weight(.semibold))
                    Text(SpeechTime.interval(w.committed))
                        .font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.8))
                    if !w.cuts.isEmpty {
                        Text("\(w.cuts.reduce(0) { $0+$1.count }) ms replaced")
                            .font(.caption).foregroundStyle(Theme.lime)
                    }
                }.accessibilityIdentifier("transcript-slice")
                HStack {
                    Button { selected = windows[index-1].id } label: {
                        Image(systemName:"chevron.left").frame(width:44,height:44)
                    }.disabled(index == visible.startIndex).accessibilityLabel("Previous speech window")
                    Spacer()
                    Button { selected = nil } label: {
                        Text(index == latest ? "Following playback":"Follow playback")
                            .font(Theme.label(14)).frame(minHeight:44)
                    }.foregroundStyle(Theme.lime).accessibilityIdentifier("transcript-follow")
                    Spacer()
                    Button { selected = index+1 == latest ? nil:windows[index+1].id } label: {
                        Image(systemName:"chevron.right").frame(width:44,height:44)
                    }.disabled(index == latest).accessibilityLabel("Next speech window")
                }.buttonStyle(.borderless).tint(.white)
                Text("The filter rereads overlapping speech. Each decision applies to a short slice. Only recent windows are kept in memory.")
                    .font(.caption).foregroundStyle(.white.opacity(0.76))
            } else {
                Label(playing ? "Waiting for new speech windows…" : "Press play to inspect new speech windows.",
                      systemImage:"waveform")
                    .font(.subheadline)
                Text("Already queued audio plays first. No transcript is saved.")
                    .font(.caption).foregroundStyle(.white.opacity(0.78))
            }
        }.frame(maxWidth:.infinity,alignment:.leading).padding(15)
            .foregroundStyle(.white).background(.white.opacity(0.105),in:.rect(cornerRadius:18))
            .privacySensitive()
    }

}

// A comparison is a real-time replay. A transcript's source timestamp is not
// the moment its words were available to the detector.
struct AppleLabTranscript:View {
    let trace:SpeechTrace
    let window:Range<Int>
    let score:LabResult
    let cursor:() -> Double
    let seek:(Double)->Void
    @State private var expanded = false
    @State private var mode = Mode.alerts
    @State private var revision:Int?
    @Environment(\.scenePhase) private var phase
    private enum Mode:String,CaseIterable { case alerts = "Alerts", changes = "Updates", final = "Final" }

    var body:some View {
        VStack(alignment:.leading,spacing:0) {
            Button {
                expanded.toggle()
            } label: {
                HStack {
                    Label("Apple transcript",systemImage:"text.bubble")
                        .font(Theme.label(16)).foregroundStyle(Theme.ink)
                    Spacer()
                    Image(systemName:expanded ? "chevron.up":"chevron.down")
                        .font(.subheadline.weight(.semibold)).foregroundStyle(Theme.green)
                }.frame(minHeight:44).contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityIdentifier("lab-transcript")
                .accessibilityValue(expanded ? "Expanded":"Collapsed")
            if expanded {
                VStack(alignment:.leading,spacing:12) {
                    if let updates = trace.updates {
                        Text("Uncensored text from this run. Times refer to the test recording. Tap an alert or phrase to move the playhead.")
                            .font(.footnote).foregroundStyle(Theme.soft)
                        Picker("Transcript view",selection:$mode) {
                            ForEach(Mode.allCases,id:\.self) { Text($0.rawValue).tag($0) }
                        }.pickerStyle(.segmented)
                        let rows = updates.filter(inClip)
                        switch mode {
                        case .changes: changes(rows)
                        case .final: phrases(rows.filter(\.final),alerts:false)
                        case .alerts: phrases(rows.filter { !$0.alerts.isEmpty },alerts:true)
                        }
                    } else {
                        Text("This saved replay contains alert times only. Run a new test on iPhone to inspect Apple’s actual words. The text stays in memory for that session.")
                            .font(.subheadline).foregroundStyle(Theme.soft)
                            .accessibilityIdentifier("transcript-unavailable")
                    }
                }.padding(.top,10).frame(maxWidth:.infinity,alignment:.leading)
            }
        }.tint(Theme.green).padding(.horizontal,15).padding(.vertical,expanded ? 15:9)
            .background(Theme.tile,in:.rect(cornerRadius:18)).privacySensitive()
            .accessibilityElement(children:.contain)
            .onChange(of:phase) { _,p in if p != .active { expanded = false } }
    }

    private func inClip(_ row:SpeechUpdate) -> Bool {
        if let a = row.startMS,let b = row.endMS,b > a,
           a < window.upperBound && b > window.lowerBound { return true }
        return window.contains(row.heard) ||
            (window.upperBound == (trace.samples+15)/16 && row.heard >= window.upperBound)
    }

    @ViewBuilder private func phrases(_ rows:[SpeechUpdate],alerts:Bool) -> some View {
        if rows.isEmpty {
            Text(alerts ? "No alert in this excerpt. Check Final to see the settled text.":"No final phrase for this excerpt.")
                .font(.subheadline).foregroundStyle(Theme.soft)
        }
        ForEach(rows.indices,id:\.self) { i in
            let row = rows[i]
            if i > 0 { Divider() }
            Button {
                let time = alerts ? row.heard-1500:row.startMS ?? row.heard
                seek(Double(max(0,min(window.count,time-window.lowerBound)))/1000)
            } label: {
                VStack(alignment:.leading,spacing:5) {
                    if alerts {
                        ForEach(row.alerts.indices,id:\.self) { index in
                            let alert = row.alerts[index]
                            let lag = score.details.first { detail in
                                detail.word.label == alert.label && detail.readyAfter == alert.ready-detail.word.a
                            }?.readyAfter
                            Text("Alert at "+SpeechTime.stamp(alert.ready)+(lag.map { "  ·  +\($0) ms" } ?? ""))
                                .font(.caption.weight(.semibold).monospacedDigit()).foregroundStyle(Theme.green)
                        }
                        Text(row.final ? "Final wording":"Provisional wording")
                            .font(.caption).foregroundStyle(Theme.soft)
                    } else {
                        Text(row.startMS.map(SpeechTime.stamp) ?? "Time unavailable")
                            .font(.caption.monospacedDigit()).foregroundStyle(Theme.green)
                    }
                    Text(verbatim:row.text.trimmed.nonempty ?? "Empty update")
                        .foregroundStyle(Theme.ink).multilineTextAlignment(.leading)
                        .fixedSize(horizontal:false,vertical:true)
                }.frame(maxWidth:.infinity,minHeight:44,alignment:.leading).contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityIdentifier("speech-row-\(i)")
        }
        if alerts && !rows.isEmpty {
            Text("A + time is the delay from the labeled word start. Apple can revise tentative text after a cut.")
                .font(.footnote).foregroundStyle(Theme.soft)
        }
    }

    @ViewBuilder private func changes(_ rows:[SpeechUpdate]) -> some View {
        let playhead = window.lowerBound + Int(cursor()*1000)
        let current = rows.lastIndex { $0.received <= playhead }
        let index = revision ?? current
        if let index,rows.indices.contains(index) {
            let row = rows[index]
            Text((row.final ? "Final":"Provisional") + " at " + SpeechTime.stamp(row.received))
                .font(.caption.weight(.semibold).monospacedDigit()).foregroundStyle(Theme.green)
            Text(verbatim:row.text.trimmed.nonempty ?? "Empty update")
                .foregroundStyle(Theme.ink).fixedSize(horizontal:false,vertical:true)
                .accessibilityIdentifier("speech-update")
            Text("Audio supplied through " + SpeechTime.stamp(row.heard))
                .font(.caption.monospacedDigit()).foregroundStyle(Theme.soft)
        } else {
            Text("Play the clip or step through Apple’s updates.").font(.subheadline).foregroundStyle(Theme.soft)
        }
        HStack {
            Button { revision = max(0,(index ?? 0)-1) } label: {
                Image(systemName:"chevron.left").frame(width:44,height:44)
            }.disabled((index ?? 0) == 0).accessibilityLabel("Previous update")
            Spacer()
            Button { revision = nil } label: {
                Text(revision == nil ? "Following playback":"Follow playback")
                    .font(Theme.label(14)).frame(minHeight:44)
            }
            Spacer()
            Button { revision = (index ?? -1)+1 } label: {
                Image(systemName:"chevron.right").frame(width:44,height:44)
            }.disabled((index ?? -1)+1 >= rows.count).accessibilityLabel("Next update")
        }
        Text("\((index ?? -1)+1) of \(rows.count) updates · Some arrive after playback ends.")
            .font(.caption).foregroundStyle(Theme.soft)
    }
}

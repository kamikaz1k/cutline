import Foundation

@main struct PairChecks {
    static func main() throws {
        var words = ProvisionalWords()
        precondition(words.push("by the beach",final:false,heard:980).isEmpty)
        precondition(words.push("by the beach, FUCK",final:false,heard:1000) == [1])
        precondition(words.push("by the beach fucking",final:false,heard:2080).isEmpty)
        precondition(words.push("by the beach a fork",final:true,heard:3040).isEmpty)
        precondition(words.push("Damn. Shit!",final:false,heard:4000) == [5,2])
        precondition(words.push("Damn. Shit! Damn",final:true,heard:5200) == [5])
        precondition(words.push("Damn. Bitchy. Class, damning",final:true,heard:5520).isEmpty)
        let event = SpeechAlert(label:2,heard:500,ready:520,final:false)
        precondition(LabPolicy.cuts([event],budget:250,end:1000) == [300..<740])
        precondition(LabPolicy.cuts([event],budget:500,end:1000) == [40..<740])
        precondition(LabPolicy.cuts([event],budget:3000,end:600) == [0..<600])
        precondition(LabPolicy.cuts([SpeechAlert(label:1,heard:100,ready:900,final:true)],budget:100,end:500).isEmpty)
        let transcript = SpeechUpdate(text:"Privately heard content",startMS:0,endMS:200,
                                      heard:500,received:518,final:false,alerts:[event])
        let recorded = SpeechTrace(alerts:[event],samples:16000,results:1,volatile:1,lastHeard:4000,
                                   feedP99MS:1,feedMaxMS:2,elapsedMS:4000,prepareMS:40,updates:[transcript])
        let bytes = try JSONEncoder().encode(recorded)
        let keys = try JSONSerialization.jsonObject(with:bytes) as! [String:Any]
        precondition(keys["updates"] == nil && !String(decoding:bytes,as:UTF8.self).contains(transcript.text))
        let restored = try JSONDecoder().decode(SpeechTrace.self,from:bytes)
        precondition(restored.updates == nil && restored.alerts.first?.ready == 520)
        let mark = LabWord(word:"shit",a:10,b:170,label:2,first:65,agreement:true)
        let clip = LabClip(clip:"late",kind:"target",a:0,b:1000,events:[mark])
        let track = LabRecord(clips:[clip],samples:16000,pcmSha256:"test",nemotron:restored,apple:recorded)
        let late = LabResult(track,engine:.apple,budget:100)
        precondition(late.matched == 1 && late.byStart == 0 && late.missed == 1 && late.medianResponseMS == 510)
        precondition(LabResult(track,engine:.apple,budget:3000).full == 1)
        print("Passed private transcript encoding, alert attribution and late-but-matched checks.")
        let root = URL(fileURLWithPath:FileManager.default.currentDirectoryPath)
        let resources = root.appendingPathComponent("podcasts/App/Resources")
        let reports = root.appendingPathComponent("artifacts/podcasts/paired")
        for name in CommandLine.arguments.dropFirst() {
            let base = "Comparison"+name.capitalized
            let pcm = try PairedPCM.read(resources.appendingPathComponent(name == "test" ? "ComparisonTest.wav":"PodcastMix.wav"))
            let data = try JSONDecoder().decode(LabRecord.self,from:Data(contentsOf:resources.appendingPathComponent(base+".json")))
            let session = try LabSession(record:data,pcm:pcm,source:name,local:false)
            let replay = resources.appendingPathComponent("TunedReplay.json")
            let tuned = try TunedReplay.load(replay,record:data)
            precondition(Set(tuned.keys) == [100,250,500])
            let gridURL = root.appendingPathComponent("artifacts/detection/cadence20/continuous/\(name)-scores.json")
            let grid = try JSONSerialization.jsonObject(with:Data(contentsOf:gridURL)) as! [String:Any]
            let results = (grid["results"] as! [String:Any])["20"] as! [String:Any]
            for (ms,result) in tuned {
                let reference = (results[String(ms)] as! [String:Any])["primary"] as! [String:Any]
                let out = LabPolicy.render(pcm[...],cuts:result.cuts,sound:.mute)
                precondition(out.count == pcm.count && PairedPCM.digest(out) == reference["pcm"] as! String)
                precondition(result.cuts.map { [$0.lowerBound,$0.upperBound] } == reference["cuts"] as! [[Int]])
                precondition(result.controlMS == reference["controlMS"] as! Int)
                print(name, "Tuned 20 ms", ms, "exact PCM",result.full,"full",result.tailCovered,"first sound OK")
            }
            let expected = try JSONSerialization.jsonObject(with:Data(contentsOf:reports.appendingPathComponent(name+"-report.json"))) as! [String:Any]
            for engine in LabEngine.allCases {
                var trimmed = session
                trimmed.shorter = true
                let long = expected["3000"] as! [String:Any]
                let short = long["shorter"] as! [String:Any]
                let oracle = short[engine == .apple ? "apple":"nemotron"] as! [String:Any]
                let tight = trimmed.result(engine,3000)
                precondition(tight.cuts.map { [$0.lowerBound,$0.upperBound] } == oracle["cuts"] as! [[Int]])
                precondition(tight.full == oracle["full"] as? Int && tight.controlMS == oracle["controlMS"] as? Int)
                precondition(tight.byStart == session.result(engine,3000).byStart)
                precondition(trimmed.result(engine,500).cuts == session.result(engine,500).cuts)
                var previous = 0
                for delay in LabPolicy.budgets {
                    let value = session.result(engine,delay)
                    let report = expected["\(delay)"] as! [String:Any]
                    let reference = report[engine == .apple ? "apple":"nemotron"] as! [String:Any]
                    let scores = ["byStart":value.byStart, "byFirst":value.byFirst, "full":value.full,
                                  "partial":value.partial, "missed":value.missed, "tailCovered":value.tailCovered,
                                  "controlClips":value.controlClips, "controlMS":value.controlMS,
                                  "unmatchedAlerts":value.unmatchedAlerts, "unmatchedCuts":value.unmatchedCuts,
                                  "editedMS":value.totalMS]
                    for (k,n) in scores { precondition(reference[k] as? Int == n, "Mismatch in \(k)") }
                    precondition(value.cuts.map { [$0.lowerBound,$0.upperBound] } == reference["cuts"] as! [[Int]])
                    precondition(value.details.count == data.words.count && value.full >= previous)
                    previous = value.full
                    precondition(value.byStart <= value.byFirst && value.full <= value.tailCovered)
                    // Exercise clip slicing, including cuts that straddle the silent joins.
                    var total = 0
                    for clip in data.clips {
                        let range = max(0,clip.a-100)*16..<min(pcm.count,(clip.b+100)*16)
                        let excerpt = pcm[range]
                        let muted = LabPolicy.render(excerpt,cuts:value.cuts,sound:.mute)
                        let bleep = LabPolicy.render(excerpt,cuts:value.cuts,sound:.bleep)
                        let plain = LabPolicy.render(excerpt,cuts:value.cuts,sound:.original)
                        precondition(plain.elementsEqual(excerpt) && bleep.count == plain.count && muted.count == plain.count)
                        var offset = 0
                        for c in value.cuts {
                            let a = max(range.lowerBound,c.lowerBound*16)-range.lowerBound
                            let b = min(range.upperBound,c.upperBound*16)-range.lowerBound
                            guard b>a else { continue }
                            precondition(muted[offset..<a].elementsEqual(plain[offset..<a]))
                            precondition(bleep[offset..<a].elementsEqual(plain[offset..<a]))
                            precondition(muted[a..<b].allSatisfy { $0==0 })
                            precondition(bleep[a..<b].allSatisfy { abs(Int($0))<=4587 })
                            offset = b
                            total += b-a
                        }
                        precondition(muted[offset...].elementsEqual(plain[offset...]) && bleep[offset...].elementsEqual(plain[offset...]))
                    }
                    if name == "test" { precondition(total == value.totalMS*16) }
                }
            }
            print("Verified",name,data.clips.count,"clips, both methods, all four budgets and all three playback modes.")
        }
    }
}

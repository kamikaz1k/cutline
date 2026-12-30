import Foundation

@main struct StreamSpeech {
    static func main() async {
        do {
            let options = Set(CommandLine.arguments.dropFirst(3))
            guard CommandLine.arguments.count >= 3, options.isSubset(of:["--inspect","--no-word-times"]) else {
                throw PodError.invalid("Expected INPUT.wav OUTPUT.json [--inspect] [--no-word-times]")
            }
            let audio = URL(fileURLWithPath:CommandLine.arguments[1])
            let dest = URL(fileURLWithPath:CommandLine.arguments[2])
            let data = try PairedPCM.read(audio)
            let digest = PairedPCM.digest(data)
            print("PCM",digest,"samples",data.count); fflush(stdout)
            let withTimes = !options.contains("--no-word-times")
            let trace = try await LiveSpeech.record(data,inspect:options.contains("--inspect"),wordTimes:withTimes) { done,goal in
                if done % 15000 == 0 { print("PROGRESS",done/1000,"of",goal/1000); fflush(stdout) }
            }
            let writer = JSONEncoder()
            writer.outputFormatting = [.prettyPrinted,.sortedKeys]
            var dict = try JSONSerialization.jsonObject(with:writer.encode(trace)) as! [String:Any]
            if let updates = trace.updates {
                let bursts = updates.flatMap(\.alerts)
                guard updates.count == trace.results, bursts.count == trace.alerts.count, dict["updates"] == nil,
                      zip(bursts,trace.alerts).allSatisfy({ $0.ready == $1.ready && $0.label == $1.label }),
                      updates.allSatisfy({ u in u.received >= u.heard && u.alerts.allSatisfy { $0.ready >= u.received } })
                else { throw PodError.invalid("Transcript diverged from live alerts.") }
                print("Checked",updates.count,"in-memory updates,",updates.filter { $0.final }.count,"finals and",bursts.count,"linked alerts")
            }
            if !options.isEmpty { dict["wordTimes"] = withTimes }
            dict["pcmSha256"] = digest
            dict["os"] = ProcessInfo.processInfo.operatingSystemVersionString
            try JSONSerialization.data(withJSONObject:dict,options:[.prettyPrinted,.sortedKeys]).write(to:dest,options:.atomic)
            print("Count",trace.alerts.count,"updates",trace.results,"volatile",trace.volatile,"lag",trace.feedP99MS,trace.feedMaxMS)
        } catch { print("ERROR",error); exit(1) }
    }
}

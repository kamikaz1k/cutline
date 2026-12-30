import Foundation

@main struct StreamSpeech {
    static func main() async {
        do {
            guard CommandLine.arguments.count == 3 else { throw PodError.invalid("Expected INPUT.wav OUTPUT.json") }
            let audio = URL(fileURLWithPath:CommandLine.arguments[1])
            let dest = URL(fileURLWithPath:CommandLine.arguments[2])
            let data = try PairedPCM.read(audio)
            let digest = PairedPCM.digest(data)
            print("PCM",digest,"samples",data.count); fflush(stdout)
            let trace = try await LiveSpeech.record(data) { done,goal in
                if done % 15000 == 0 { print("PROGRESS",done/1000,"of",goal/1000); fflush(stdout) }
            }
            let writer = JSONEncoder()
            writer.outputFormatting = [.prettyPrinted,.sortedKeys]
            var dict = try JSONSerialization.jsonObject(with:writer.encode(trace)) as! [String:Any]
            dict["pcmSha256"] = digest
            dict["os"] = ProcessInfo.processInfo.operatingSystemVersionString
            try JSONSerialization.data(withJSONObject:dict,options:[.prettyPrinted,.sortedKeys]).write(to:dest,options:.atomic)
            print("Count",trace.alerts.count,"updates",trace.results,"volatile",trace.volatile,"lag",trace.feedP99MS,trace.feedMaxMS)
        } catch { print("ERROR",error); exit(1) }
    }
}

import Foundation

// Run the real episode decoder, filter and stereo editor. Only the separate
// scorer can see a reference word, speaker ID, or expected timestamp.
@main struct PlaybackAudit {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count >= 5, ["apple","nemotron"].contains(args[3]) else {
            throw PodError.invalid("Expected INPUT.wav OUTPUT_DIR apple|nemotron BUDGET_MS ...")
        }
        let input = URL(fileURLWithPath:args[1])
        let output = URL(fileURLWithPath:args[2],isDirectory:true)
        let engine:FilterEngine = args[3] == "apple" ? .speech:.nemotron
        let pcm = try PairedPCM.read(input)
        let digest = PairedPCM.digest(pcm)
        let writer = JSONEncoder()
        try FileManager.default.createDirectory(at:output,withIntermediateDirectories:true)
        for value in args.dropFirst(4) {
            guard let ms = Int(value), let budget = EpisodeLookahead(rawValue:ms) else {
                throw PodError.invalid("Unsupported lookahead.")
            }
            let dest = output.appendingPathComponent("\(args[3])-\(ms).json")
            guard !FileManager.default.fileExists(atPath:dest.path) else {
                throw PodError.invalid("Results exist. Choose a new destination.")
            }
            print("Starting",engine.rawValue,ms,"ms"); fflush(stdout)
            var through = 0, windows = 0, nonempty = 0, decisions = 0
            var cuts = [Range<Int>]()
            var inspect:((SpeechWindow)->Void)?
            if engine == .speech {
                inspect = { w in
                    precondition(w.committed.lowerBound == through && w.read.lowerBound <= through)
                    precondition(w.read.upperBound - through <= ms && w.read.upperBound >= w.committed.upperBound)
                    through = w.committed.upperBound
                    windows += 1
                    if !w.text.isEmpty { nonempty += 1 }
                    if !w.matches.isEmpty { decisions += 1 }
                    for cut in w.cuts {
                        precondition(cut.clamped(to:w.committed) == cut)
                        if let last = cuts.last, last.upperBound == cut.lowerBound {
                            cuts[cuts.count-1] = last.lowerBound..<cut.upperBound
                        } else { cuts.append(cut) }
                    }
                }
            }
            let result = try await FullEpisodeCheck.measure(input,changes:[(0,engine,budget)],inspect:inspect) { seconds in
                print("Processed",seconds,"of",pcm.count/16000,"seconds"); fflush(stdout)
            }
            if engine == .speech {
                guard through == (pcm.count+15)/16, windows > 0,
                      cuts.map({ [$0.lowerBound,$0.upperBound] }) == result.replacements else {
                    throw PodError.invalid("Transcript windows differ from edited PCM.")
                }
                print("Verified",windows,"speech windows,",nonempty,"with text,",decisions,"with matches.")
            }
            guard result.rate == 16000, result.frames == pcm.count else { throw PodError.invalid("Unexpected PCM.") }
            var data = try JSONSerialization.jsonObject(with:writer.encode(result)) as! [String:Any]
            data["pcmSha256"] = digest
            if engine == .speech {
                data["windows"] = windows
                data["nonempty"] = nonempty
                data["matchedWindows"] = decisions
                data["stepMS"] = WordCheck.cadence(for:ms)
            }
            data["os"] = ProcessInfo.processInfo.operatingSystemVersionString
            try JSONSerialization.data(withJSONObject:data,options:[.prettyPrinted,.sortedKeys])
                .write(to:dest,options:.withoutOverwriting)
            print(engine.rawValue,ms,"ms",result.replacements.count,"edits",
                  String(format:"%.2f s, %.2f×",result.elapsed,result.seconds/result.elapsed))
            fflush(stdout)
        }
    }
}

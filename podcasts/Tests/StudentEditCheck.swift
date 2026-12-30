// Compare the actual app's edit intervals with the independent offline scorer.
// Reads only the label-free recording playlist, never annotations.
import Foundation

private struct Clip: Decodable {
    let id: String
    let sha256: String
    let samples, shift: Int
    let path: String
}

@main struct StudentEditCheck {
    static func main() throws {
        let root = URL(fileURLWithPath:"artifacts/detection/student/fresh")
        let folder = URL(fileURLWithPath:"artifacts/podcasts/paired")
        let source = try Data(contentsOf:root.appendingPathComponent("held.json"))
        let clips = try JSONDecoder().decode([Clip].self,from:source).filter { $0.shift == 0 }
        var outputs = [String:[String:[[Int]]]]()
        for rapid in [false,true] {
            let full = rapid ? nil : try NemoMetal(folder:folder)
            let fast = rapid ? try NemoRapid(folder:folder) : nil
            for limit in EpisodeLookahead.tuned {
                let key = (rapid ? "rapid-" : "staged-") + String(limit.rawValue)
                var edits = [String:[[Int]]]()
                for row in clips {
                    let raw = try PairedPCM.read(URL(fileURLWithPath:row.path))
                    precondition(raw.count == row.samples && PairedPCM.digest(raw) == row.sha256)
                    let player: EpisodeDetector
                    if let fast {
                        player = try RapidEpisodeScan(model:fast,lookahead:limit)
                    } else {
                        player = NemoEpisodeScan(model:full!,lookahead:limit)
                    }
                    // Non-aligned appends exercise the real remainder logic.
                    for offset in stride(from:0,to:row.samples,by:3509) {
                        let n = min(offset+3509,row.samples)
                        let x = raw[offset..<n].map { Float($0)/32768 }
                        let start = ProcessInfo.processInfo.systemUptime
                        try player.append(x,ending:n == row.samples)
                        Thread.sleep(forTimeInterval:0.7 * (ProcessInfo.processInfo.systemUptime-start))
                    }
                    edits[row.id] = player.masks.map { [$0.startMS,$0.endMS] }
                }
                outputs[key] = edits
                print("Checked",key,edits.count,"recordings")
                fflush(stdout)
            }
        }
        try JSONEncoder().encode(outputs).write(to:root.appendingPathComponent("player-masks.json"),options:.atomic)
    }
}

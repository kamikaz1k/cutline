import Foundation

@main struct RapidCheck {
    static func main() throws {
        let folder = URL(fileURLWithPath:"artifacts/podcasts/paired")
        let url = URL(fileURLWithPath:CommandLine.arguments[1])
        let pace = Double(CommandLine.arguments.dropFirst(2).first ?? "0") ?? 0
        let samples = try PairedPCM.read(url)
        let frames = (samples.count+48_000+1279)/1280
        let input = samples + [Int16](repeating:0,count:frames*1280-samples.count)
        let output = url.lastPathComponent == "ComparisonTest.wav" ? "native-rapid-long":"native-rapid"
        let begin = ProcessInfo.processInfo.systemUptime
        let model = try NemoRapid(folder:folder)
        var gates = try [100,250,500].map { try NemoRapidGate(model.rule($0)) }
        var alerts = ["100":[[Int]](),"250":[[Int]](),"500":[[Int]]()]
        var scores = [Float]()
        var costs = [Double]()
        let startup = ProcessInfo.processInfo.systemUptime-begin
        for frame in 0..<frames {
            let start = ProcessInfo.processInfo.systemUptime
            let steps = try model.push(input[frame*1280..<(frame+1)*1280])
            for row in steps {
                scores += row
                for j in gates.indices {
                    if let label = gates[j].push(row) {
                        alerts[String(gates[j].rule.ms)]!.append([label,gates[j].heard])
                    }
                }
            }
            let cost = (ProcessInfo.processInfo.systemUptime-start)*1000
            costs.append(cost)
            if frame%1000 == 999 { print("Processed",frame+1,"of",frames); fflush(stdout) }
            if pace > cost { Thread.sleep(forTimeInterval:(pace-cost)/1000) }
        }
        // Replace future samples (even within the same submission), reset and
        // replay through and past a wrapped 57-frame attention cache.
        let boundary = min(frames-1,64)
        for kept in 1...3 {
            model.reset()
            var future = Array(input.prefix((boundary+1)*1280))
            for i in (boundary*1280+kept*320)..<future.count { future[i] = Int16(truncatingIfNeeded:i*1037) }
            var actual = [Float]()
            for i in 0...boundary {
                for z in try model.push(future[i*1280..<(i+1)*1280]) { actual += z }
            }
            let n = (boundary*4+kept)*75
            precondition(scores.prefix(n).elementsEqual(actual.prefix(n)), "future changed a prefix")
            precondition(!scores[n..<actual.count].elementsEqual(actual[n...]), "suffix check had no effect")
        }
        costs.sort()
        print("Loaded in",startup,"s. 80 ms packets p50/p95/max ms",costs[frames/2],costs[frames*95/100],costs.last!)
        print("prefix checks passed",alerts)
        let report:[String:Any] = ["alerts":alerts,"sha":PairedPCM.digest(samples),"frames":frames]
        try JSONSerialization.data(withJSONObject:report,options:.sortedKeys)
            .write(to:folder.appendingPathComponent(output+".json"),options:.atomic)
        try scores.withUnsafeBytes { try Data($0).write(to:folder.appendingPathComponent(output+".f32"),options:.atomic) }
    }
}

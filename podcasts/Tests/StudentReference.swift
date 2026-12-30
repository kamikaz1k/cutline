// E01. Run the shipped detectors with the app's weights and gates.
// No reference labels or transcripts are present in the input playlist.
import Foundation

private struct Recording: Codable {
    let id: String
    let path: String
    let samples: Int
    let sha256: String
    let shift: Int
}

private struct Header: Decodable {
    let rule: NemoRule
}

private struct Event: Codable {
    let label: Int
    let time: Int
    var active: [Float] = []
}

private struct Trace: Codable {
    let id: String
    let sha256: String
    let engine: String
    let shift: Int
    let samples: Int
    let packets: Int
    let activeSeconds: Double
    let p50MS: Double
    let p95MS: Double
    let maxMS: Double
    let latePackets: Int
    let events: [String:[Event]]
}

@main struct StudentReference {
    static let source = URL(fileURLWithPath: "artifacts/podcasts/paired")
    static let budgets = [100, 250, 500]
    static var now: Double { ProcessInfo.processInfo.systemUptime }

    private static func evaluate(_ r: Recording, engine: String, full: NemoMetal?, rapid: NemoRapid?,
                                 rule: NemoRule, pause: Double) throws -> Trace {
        let pcm = try PairedPCM.read(URL(fileURLWithPath:r.path))
        guard pcm.count == r.samples, PairedPCM.digest(pcm) == r.sha256,
              [0,20,40,60].contains(r.shift) else { throw PodError.invalid("Invalid recording") }
        var input = [Int16](repeating: 0, count: r.shift * 16)
        input.append(contentsOf: pcm)
        let length = input.count
        let frames = (length + 10240 + 1279) / 1280
        input.append(contentsOf: repeatElement(0, count: frames * 1280 - length))
        full?.reset()
        rapid?.reset()
        var acoustic = NemoGate(rule)
        var gates: [NemoRapidGate] = []
        if let rapid {
            gates = try budgets.map { try NemoRapidGate(rapid.rule($0)) }
        }
        var joint = [Event]()
        var sound = [Event]()
        var clips = Array(repeating:[Event](), count:budgets.count)
        var costs = [Double]()
        var total = 0.0
        var debt = 0.0
        for i in 0..<frames {
            let start = now
            if let full {
                let labels = try full.push(input[max(0, i*1280-960)..<(i*1280+320)])
                for label in labels { joint.append(Event(label:label, time:20+i*80)) }
                for label in acoustic.push(full.lastMargins, pieces:[], frame:i) {
                    sound.append(Event(label:label, time:20+i*80))
                }
            } else if let rapid {
                let updates = try rapid.push(input[i*1280..<(i+1)*1280])
                for z in updates {
                    for j in gates.indices {
                        let label = gates[j].push(z)
                        let t = gates[j].heard
                        for k in clips[j].indices.reversed() {
                            if t - clips[j][k].time > 400 { break }
                            let value = z[25+clips[j][k].label-1]
                            clips[j][k].active.append(value)
                        }
                        if let label { clips[j].append(Event(label:label, time:t)) }
                    }
                }
            }
            let cost = now - start
            costs.append(1000 * cost)
            total += cost
            debt += cost * pause
            if debt > 0.008 {
                Thread.sleep(forTimeInterval:debt)
                debt = 0
            }
            if (i+1) % 2500 == 0 {
                print(engine, r.id, i+1, "/", frames, "packets")
                fflush(stdout)
            }
        }
        costs.sort()
        let events = full != nil
            ? ["staged":joint,"acoustic":sound]
            : Dictionary(uniqueKeysWithValues:zip(budgets.map(String.init),clips))
        return Trace(id:r.id, sha256:r.sha256, engine:engine, shift:r.shift, samples:length,
                     packets:frames, activeSeconds:total, p50MS:costs[frames/2],
                     p95MS:costs[frames*95/100], maxMS:costs.last!,
                     latePackets:costs.filter { $0 > 80 }.count, events:events)
    }

    static func main() throws {
        let args = CommandLine.arguments
        precondition(args.count == 5)
        let engine = args[1]
        precondition(["staged","rapid"].contains(engine))
        let list = URL(fileURLWithPath:args[2])
        let rows = try JSONDecoder().decode([Recording].self, from:Data(contentsOf:list))
        let output = URL(fileURLWithPath:args[3]).appendingPathComponent(engine)
        let pause = Double(args[4])!
        precondition(pause >= 0 && pause <= 5)
        try FileManager.default.createDirectory(at:output,withIntermediateDirectories:true)
        let header = try JSONDecoder().decode(Header.self,from:Data(contentsOf:source.appendingPathComponent("NemoStream.json")))
        let start = now
        let full = engine == "staged" ? try NemoMetal(folder:source) : nil
        let rapid = engine == "rapid" ? try NemoRapid(folder:source) : nil
        if let full { try full.warm() }
        if let rapid {
            let silence = [Int16](repeating:0,count:1280)
            for _ in 0..<8 { _ = try rapid.push(silence[...]) }
        }
        print("Loaded", engine, now-start, "s")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var active = 0.0, audio = 0.0
        for (i,row) in rows.enumerated() {
            precondition(row.id.range(of:"^[a-zA-Z0-9_-]+$",options:.regularExpression) != nil)
            let dest = output.appendingPathComponent("\(row.id)-\(row.shift).json")
            let item: Trace
            if FileManager.default.fileExists(atPath:dest.path) {
                item = try JSONDecoder().decode(Trace.self,from:Data(contentsOf:dest))
                precondition(item.id==row.id && item.shift==row.shift && item.engine==engine && item.sha256==row.sha256)
            } else {
                item = try autoreleasepool {
                    try evaluate(row,engine:engine,full:full,rapid:rapid,rule:header.rule,pause:pause)
                }
                try encoder.encode(item).write(to:dest,options:.atomic)
            }
            active += item.activeSeconds
            audio += Double(item.samples)/16000
            if i%50==0 || i+1==rows.count || item.samples > 16_000*60 {
                print(engine,i+1,"/",rows.count,"audio",Int(audio),"s, active",active,"s, speed",audio/active)
                fflush(stdout)
            }
        }
    }
}

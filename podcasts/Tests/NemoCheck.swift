import Foundation

@main struct NemoCheck {
    static func main() {
        do {
            let p = URL(fileURLWithPath:"artifacts/podcasts/paired")
            let pcm = try PairedPCM.read(URL(fileURLWithPath:CommandLine.arguments[1]))
            let frames = Int(CommandLine.arguments[2])!
            let model = try NemoMetal(folder:p)
            try model.warm()
            var results = [[String:Any]]()
            var times = [Double]()
            var start = 0
            for frame in 0..<frames {
                let end = 320 + frame*1280
                let begin = ProcessInfo.processInfo.systemUptime
                let labels = try model.push(pcm[start..<end])
                let cost = (ProcessInfo.processInfo.systemUptime-begin)*1000
                times.append(cost)
                start = end
                if !labels.isEmpty { print("Alert",20+frame*80,labels); fflush(stdout) }
                var item:[String:Any] = ["tokens":model.lastTokens,"alerts":labels,"margins":model.lastMargins]
                if frame < 4 || frame%20 == 0 { item["taps"] = model.taps() }
                results.append(item)
                if CommandLine.arguments.count > 3 {
                    Thread.sleep(forTimeInterval:max(0,Double(CommandLine.arguments[3])!-cost)/1000)
                }
            }
            try JSONSerialization.data(withJSONObject:results).write(to:p.appendingPathComponent("native.json"),options:.atomic)
            times.sort()
            print("macOS Metal frames",frames,"ms P50",times[frames/2],"P95",times[frames*95/100],"max",times.last!)
        } catch { print("Error",error); exit(1) }
    }
}

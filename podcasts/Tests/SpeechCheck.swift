import Foundation
import AVFoundation

@main struct SpeechCheck {
    struct Segment: Decodable {
        let events:[Target]
        struct Target: Decodable { let start:Double; let end:Double }
    }
    static func main() async {
        do {
            let models = try SpeechModels(resources:URL(fileURLWithPath:"artifacts/podcasts/checks/analysis"))
            let targetFile = URL(fileURLWithPath:"apple/Assets/Example.json")
            let targets = try JSONDecoder().decode([Segment].self,from:Data(contentsOf:targetFile)).flatMap(\.events)
            let files = CommandLine.arguments.count > 1 ? Array(CommandLine.arguments.dropFirst()) : ["podcasts/App/Resources/Example.wav"]
            var passed = true
            for file in files {
                let samples = try await AudioWindow.decode(URL(fileURLWithPath:file),from:0).samples
                let scan = try SpeechScan(models,comparing:true)
                let start = ContinuousClock.now
                while scan.samplesRead+320 <= samples.count {
                    let i = scan.samplesRead
                    try scan.push(samples[i..<(i+320)])
                }
                try scan.finish(samples[scan.samplesRead...])
                print(file,"compute",start.duration(to:.now))
                for (delay,spans) in scan.masks().sorted(by:{$0.key<$1.key}) {
                    let full = targets.filter { w in spans.contains { Double($0.startMS) <= w.start*1000 && Double($0.endMS) >= w.end*1000 } }.count
                    print(delay,spans.map{[$0.startMS,$0.endMS]},"fully covered",full,"of",targets.count)
                    if delay == SpeechScan.aheadMS, full != targets.count || spans.count != targets.count { passed = false }
                    if delay == 500, full != 4 || spans.count != 5 { passed = false }
                }
            }
            if !passed { exit(1) }
        } catch { print(error); exit(1) }
    }
}

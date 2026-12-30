import Foundation

struct Excerpt {
    let original: Data
    let bleeps: [Int:Data]
    let mutes: [Int:Data]
    let ranges: [Int:[Mask]]
    let bars: [Float]
    let seconds: Double
    let detections: Int
    let aheadEngine: FilterEngine
    let offset: Double

    func audio(_ mode:SoundMode, delay:Int) -> Data {
        switch mode {
        case .original: return original
        case .bleep: return bleeps[delay] ?? original
        case .mute: return mutes[delay] ?? original
        }
    }
}

// Offline A/B comparison only. Live delays always use the small streaming
// detector. The clip baseline remains Apple Speech or MatchboxNet.
actor ExcerptMaker {
    static let shared = ExcerptMaker()
    private var models: SpeechModels?
    private let rate = 16_000

    func make(_ url:URL, from time:Double, compact:Bool, progress:@escaping @Sendable (Double)->Void) async throws -> Excerpt {
        guard url.isFileURL || url.scheme == "https" else { throw PodError.invalid("This source can’t be previewed.") }
        let window = try await AudioWindow.decode(url,from:time)
        try Task.checkCancellation()
        progress(0)
        let engine = await FilterEngine.available(preferCompact:compact)
        return try await compare(window.samples,offset:window.offset,engine:engine,progress:progress)
    }

    private func compare(_ samples:[Float],offset:Double,engine:FilterEngine,progress:@escaping @Sendable (Double)->Void) async throws -> Excerpt {
        if models == nil { models = try SpeechModels() }
        guard let models else { throw PodError.invalid("The filter couldn’t load.") }
        let scan = try SpeechScan(models,comparing:true)
        let weight = engine == .speech ? 0.55:1.0
        var nextUpdate = 0.02
        while scan.samplesRead + 320 <= samples.count {
            try Task.checkCancellation()
            let start = scan.samplesRead
            try scan.push(samples[start..<(start+320)])
            let fraction = Double(scan.samplesRead)/Double(samples.count)
            if fraction >= nextUpdate {
                progress(fraction*weight)
                nextUpdate = fraction+0.02
            }
        }
        try scan.finish(samples[scan.samplesRead...])
        var masks = scan.masks()
        if engine == .speech {
            let check = WordCheck()
            var from = 0
            while from < samples.count {
                try Task.checkCancellation()
                let end = min(samples.count,check.needMS*16)
                check.append(Array(samples[from..<end]))
                try await check.check(ending:end == samples.count)
                from = end
                progress(weight + (1-weight)*Double(from)/Double(samples.count))
            }
            masks[SpeechScan.aheadMS] = check.masks
        }
        let clean = samples.map { value -> Int16 in
            guard value.isFinite else { return 0 }
            return Int16(max(-1,min(1,value)) * 32767)
        }
        let width = max(1,(clean.count+119)/120)
        var bars = [Float]()
        for from in stride(from:0,to:clean.count,by:width) {
            let block = clean[from..<min(clean.count,from+width)]
            let peak = block.reduce(Float(0)) { max($0,abs(Float($1))) }
            bars.append(sqrt(peak/32767))
        }
        var bleeps = [Int:Data](), mutes = [Int:Data]()
        let original = PairedPCM.wav(clean)
        for (delay,ranges) in masks {
            try Task.checkCancellation()
            if ranges.isEmpty { bleeps[delay] = original; mutes[delay] = original; continue }
            var bleep = clean, mute = clean
            for mask in ranges {
                let a = max(0,mask.startMS*16), b = min(clean.count,mask.endMS*16)
                if b <= a { continue }
                for index in a..<b {
                    let fade = min(1,Double(min(index-a,b-1-index))/80)
                    bleep[index] = Int16(0.14*32767*fade*sin(2.0*Double.pi*Double(index%16)/16.0))
                    mute[index] = 0
                }
            }
            bleeps[delay] = PairedPCM.wav(bleep)
            mutes[delay] = PairedPCM.wav(mute)
        }
        return Excerpt(original:original,bleeps:bleeps,mutes:mutes,ranges:masks,bars:bars,
                       seconds:Double(samples.count)/Double(rate),detections:scan.detections,aheadEngine:engine,offset:offset)
    }
}

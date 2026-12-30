import Foundation

struct LabInput:Sendable {
    let pcm:[Int16]
    let clips:[LabClip]
    let source:String
    let labeled:Bool

    static func episode(_ url:URL,start:Double,title:String) async throws -> LabInput {
        let window = try await AudioWindow.decode(url,from:start)
        try Task.checkCancellation()
        let pcm = window.samples.map { value in
            Int16(clamping:Int((min(1,max(-1,value.isFinite ? value:0))*32768).rounded()))
        }
        let clip = LabClip(clip:"episode",kind:"episode",a:0,b:(pcm.count+15)/16,events:[])
        return LabInput(pcm:pcm,clips:[clip],source:"\(ClockText.time(window.offset)) · \(title)",labeled:false)
    }

    static func excerpt(_ session:LabSession,range:Range<Int>,name:String) -> LabInput {
        let pcm = Array(session.pcm[(range.lowerBound*16)..<min(range.upperBound*16,session.pcm.count)])
        let clips = session.record.clips.filter { range.contains($0.a) }.map { c in
            let start = range.lowerBound
            return LabClip(clip:c.clip,kind:c.kind,a:c.a-start,b:c.b-start,
                           events:c.events.map { w in
                LabWord(word:w.word,a:w.a-start,b:w.b-start,label:w.label,
                        first:w.first.map { $0-start },agreement:w.agreement)
            })
        }
        return LabInput(pcm:pcm,clips:clips,source:name,labeled:session.labeled)
    }
}

enum PhoneComparison {
    typealias Progress = @Sendable (LabEngine,Int,Int) -> Void

    static func run(_ input:LabInput,inspectSpeech:Bool = false,progress:@escaping Progress) async throws -> LabSession {
        guard #available(iOS 26, macOS 26, *) else {
            throw PodError.invalid("Live comparisons require iOS 26 or later.")
        }
        guard let folder = Bundle.main.resourceURL, NemoMetal.bundled else {
            throw PodError.invalid("Install the device build with the offline Nemotron model to run new tests.")
        }
        guard !input.pcm.isEmpty else { throw PodError.invalid("No audio to analyze.") }
        let before = DispatchTime.now().uptimeNanoseconds
        let model = try NemoMetal(folder:folder)
        try model.warm()
        try Task.checkCancellation()
        // Both timers start after their own preparation. Feed the same array
        // exactly once to each model, at 1x. Never send labels to either.
        let prepMS = Int((DispatchTime.now().uptimeNanoseconds-before)/1_000_000)
        async let speech = LiveSpeech.record(input.pcm,inspect:inspectSpeech) { done,goal in progress(.apple,done,goal) }
        let nemo = try await record(input.pcm,model:model,prepareMS:prepMS,progress:progress)
        let apple = try await speech
        try Task.checkCancellation()
        let record = LabRecord(clips:input.clips,samples:input.pcm.count,pcmSha256:PairedPCM.digest(input.pcm),
                               nemotron:nemo,apple:apple)
        return try LabSession(record:record,pcm:input.pcm,source:input.source,local:true,labeled:input.labeled)
    }

    private static func record(_ pcm:[Int16],model:NemoMetal,prepareMS:Int,progress:@escaping Progress) async throws -> SpeechTrace {
        let last = 320+((pcm.count+48000-320+1279)/1280)*1280
        var events = [SpeechAlert](), delays = [Double]()
        let silence = [Int16](repeating:0,count:1280)
        var prev = 0
        var next = 1000
        let start = DispatchTime.now().uptimeNanoseconds
        for end in stride(from:320,through:last,by:1280) {
            try Task.checkCancellation()
            let tick = end/16
            let samples:ArraySlice<Int16>
            if end <= pcm.count { samples = pcm[prev..<end] }
            else if prev >= pcm.count { samples = silence[...] }
            else { samples = (Array(pcm[prev...])+silence.prefix(end-pcm.count))[...] }
            prev = end
            let due = start+UInt64(tick)*1_000_000
            let now = DispatchTime.now().uptimeNanoseconds
            if now < due { try await Task.sleep(nanoseconds:due-now) }
            let submitted = DispatchTime.now().uptimeNanoseconds
            let labels = try model.push(samples)
            let ready = max(tick,Int((DispatchTime.now().uptimeNanoseconds-start+999_999)/1_000_000))
            delays.append(Double(submitted > due ? submitted-due:0)/1e6)
            for label in labels { events.append(SpeechAlert(label:label,heard:tick,ready:ready,final:true)) }
            if tick >= next || end == last {
                progress(.nemotron,tick,last/16)
                next += 1000
                if ProcessInfo.processInfo.thermalState == .critical {
                    throw PodError.invalid("The device is too warm. Let it cool before trying again.")
                }
            }
        }
        let elapsed = Int((DispatchTime.now().uptimeNanoseconds-start+999_999)/1_000_000)
        delays.sort()
        return SpeechTrace(alerts:events,samples:pcm.count,results:delays.count,volatile:0,lastHeard:last/16,
                           feedP99MS:delays[Int(Double(delays.count-1)*0.99)],feedMaxMS:delays.last ?? 0,
                           elapsedMS:elapsed,prepareMS:prepareMS)
    }
}

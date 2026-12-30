import AVFoundation
import Foundation
import Speech

// No playback budget, word labels or reference times are available to this recorder.
// "heard" is how much audio was submitted. "ready" is the first wall-clock instant
// when the app has a usable alert. Neither is Apple's estimated word timestamp.
struct SpeechAlert: Codable, Sendable {
    let label:Int
    let heard:Int
    let ready:Int
    let final:Bool
}

// Inspect the exact words that produced an alert, including tentative spellings
// that Apple subsequently revised. Source ranges never determine alert times.
struct SpeechUpdate: Sendable {
    let text:String
    let startMS,endMS:Int?
    let heard,received:Int
    let final:Bool
    let alerts:[SpeechAlert]
}

struct SpeechTrace: Codable, Sendable {
    let alerts:[SpeechAlert]
    let samples:Int
    let results:Int
    let volatile:Int
    let lastHeard:Int
    let feedP99MS:Double
    let feedMaxMS:Double
    let elapsedMS:Int
    let prepareMS:Int

    // Local comparisons may expose this in memory. Never serialize text into
    // UserDefaults, automated phone reports, or the Mac comparison archives.
    var updates:[SpeechUpdate]? = nil
    private enum CodingKeys:String,CodingKey {
        case alerts,samples,results,volatile,lastHeard,feedP99MS,feedMaxMS,elapsedMS,prepareMS
    }
}

// Apple may send an entire provisional sentence in one untimed run. Read
// spellings as they arrive, without waiting for word-level timing. Remember
// the highest count seen per class until that utterance is sealed.
struct ProvisionalWords {
    private var seen:[Int:Int] = [:]
    private var nextAllowed:[Int:Int] = [:]
    static let classes = ["fuck":1, "fucking":1, "shit":2, "bitch":3, "asshole":4, "damn":5]

    mutating func push(_ text:String, final:Bool, heard:Int) -> [Int] {
        var counts = [Int:Int]()
        var new = [Int]()
        for word in text.lowercased().split(whereSeparator:{ !$0.isLetter && $0 != "'" && $0 != "’" }) {
            guard let label = Self.classes[String(word).trimmingCharacters(in:CharacterSet(charactersIn:"'’"))] else { continue }
            counts[label,default:0] += 1
            guard counts[label,default:0] > seen[label,default:0] else { continue }
            seen[label] = counts[label]
            guard nextAllowed[label,default:0] <= heard else { continue }
            nextAllowed[label] = heard + 720
            new.append(label)
        }
        if final { seen.removeAll(keepingCapacity:true) }
        return new
    }
}

@available(iOS 26, macOS 26, *)
enum LiveSpeech {

    private final class InputClock: @unchecked Sendable {
        let origin = DispatchTime.now().uptimeNanoseconds
        private let lock = NSLock()
        private var count = 0
        var heard:Int { lock.withLock { count } }
        func submit(_ position:Int) { lock.withLock { count = position } }
        var elapsed:Int { Int((DispatchTime.now().uptimeNanoseconds-origin+999_999)/1_000_000) }
    }

    // Deliver contiguous 20 ms PCM packets at 1x, including a short silent drain.
    // Do not push a whole recording into SpeechAnalyzer and use the timestamp of
    // a word as the time when the system could first have acted on it.
    static func record(_ samples:[Int16],inspect:Bool = false,wordTimes:Bool = true,
                       progress:@escaping @Sendable (Int,Int)->Void = {_,_ in}) async throws -> SpeechTrace {
        let before = DispatchTime.now().uptimeNanoseconds
        guard SpeechTranscriber.isAvailable, await SpeechTranscriber.installedLocales.contains(where:{
            $0.language == Locale(identifier:"en-US").language
        }) else { throw PodError.invalid("Install Apple’s English speech model under Settings → Advanced to run this test.") }
        guard !samples.isEmpty, let format = AVAudioFormat(commonFormat:.pcmFormatInt16,sampleRate:16000,channels:1,interleaved:false)
        else { throw PodError.invalid("Missing comparison audio.") }
        let module = SpeechTranscriber(locale:Locale(identifier:"en-US"),transcriptionOptions:[],
                                       reportingOptions:[.volatileResults,.fastResults],attributeOptions:wordTimes ? [.audioTimeRange]:[])
        let analyzer = SpeechAnalyzer(modules:[module],options:.init(priority:.userInitiated,modelRetention:.lingering))
        try await analyzer.prepareToAnalyze(in:format)
        let (stream,sink) = AsyncStream.makeStream(of:AnalyzerInput.self,bufferingPolicy:.bufferingOldest(250))
        let totalFrames = (samples.count+319)/320 + 150
        try await analyzer.start(inputSequence:stream)
        let clock = InputClock()
        let results = Task { () throws -> ([SpeechAlert],Int,Int,[SpeechUpdate]?) in
            var updates:[SpeechUpdate]? = inspect ? []:nil
            var hits = [SpeechAlert]()
            var tracker = ProvisionalWords()
            var observed = 0, provisional = 0
            for try await result in module.results {
                try Task.checkCancellation()
                observed += 1
                if !result.isFinal { provisional += 1 }
                let heard = clock.heard
                let receipt = max(heard,clock.elapsed)
                let text = String(result.text.characters)
                let updated = tracker.push(text,final:result.isFinal,heard:heard)
                let firstHit = hits.count
                for label in updated {
                    let event = SpeechAlert(label:label,heard:heard,ready:max(heard,clock.elapsed),final:result.isFinal)
                    hits.append(event)
                    #if PAIR_CLI
                    print("alert",event.label,"heard",event.heard,"ready",event.ready,"final",event.final)
                    fflush(stdout)
                    #endif
                }
                if inspect {
                    func ms(_ time:CMTime) -> Int? {
                        guard time.seconds.isFinite,time.seconds >= 0,time.seconds < 86_400 else { return nil }
                        return Int((time.seconds*1000).rounded())
                    }
                    updates?.append(SpeechUpdate(text:text,startMS:ms(result.range.start),endMS:ms(result.range.end),
                                                 heard:heard,received:receipt,final:result.isFinal,
                                                 alerts:Array(hits[firstHit...])))
                }
            }
            return (hits,observed,provisional,updates)
        }
        return try await withTaskCancellationHandler {
            do {
                let prepMS = Int((clock.origin-before)/1_000_000)
                var lateness = [Double]()
                lateness.reserveCapacity(totalFrames)
                for frame in 0..<totalFrames {
                    try Task.checkCancellation()
                    guard let pcm = AVAudioPCMBuffer(pcmFormat:format,frameCapacity:320),
                          let channel = pcm.int16ChannelData?[0] else { throw PodError.invalid("Speech buffer failed.") }
                    pcm.frameLength = 320
                    let p = frame*320, count = min(320,max(0,samples.count-p))
                    if count > 0 {
                        samples.withUnsafeBufferPointer { channel.update(from:$0.baseAddress!+p,count:count) }
                    }
                    if count < 320 { (channel+count).update(repeating:0,count:320-count) }
                    let deadline = clock.origin + UInt64(frame+1)*20_000_000
                    let now = DispatchTime.now().uptimeNanoseconds
                    if now < deadline { try await Task.sleep(nanoseconds:deadline-now) }
                    try Task.checkCancellation()
                    let input = AnalyzerInput(buffer:pcm,bufferStartTime:CMTime(value:Int64(p),timescale:16000))
                    clock.submit((frame+1)*20)
                    guard case .enqueued = sink.yield(input) else { throw PodError.invalid("Speech analysis stalled.") }
                    let late = Double(DispatchTime.now().uptimeNanoseconds-deadline)/1e6
                    lateness.append(late)
                    if frame % 50 == 49 { progress((frame+1)*20,totalFrames*20) }
                }
                sink.finish()
                try await analyzer.finalizeAndFinishThroughEndOfInput()
                let (hits,observed,partials,updates) = try await results.value
                let elapsed = clock.elapsed
                lateness.sort()
                return SpeechTrace(alerts:hits,samples:samples.count,results:observed,volatile:partials,
                                   lastHeard:clock.heard,feedP99MS:lateness[Int(Double(lateness.count-1)*0.99)],
                                   feedMaxMS:lateness.last ?? 0,elapsedMS:elapsed,prepareMS:prepMS,updates:updates)
            } catch {
                sink.finish()
                results.cancel()
                await analyzer.cancelAndFinishNow()
                throw error
            }
        } onCancel: {
            sink.finish()
            results.cancel()
            Task { await analyzer.cancelAndFinishNow() }
        }
    }
}

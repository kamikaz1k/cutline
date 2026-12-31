import AVFoundation
import Foundation
import Speech

enum FilterEngine: String, Sendable {
    case tiny = "TinyASR"
    case nemotron = "Nemotron"
    case rapid = "Tuned 20 ms"
    case speech = "Apple Speech"
    case compact = "MatchboxNet"

    var usesMetal:Bool { self == .nemotron || self == .rapid }

    static func available(preferCompact:Bool) async -> FilterEngine {
        if preferCompact { return .compact }
        if #available(iOS 26, macOS 26, *), await EnglishSpeech.ready() { return .speech }
        return .compact
    }
}

// Only explicit word forms match. In particular, this deliberately does not
// use substring search on "ass", "shi" or other pieces of clean words.
struct TimedWord:Sendable {
    let token: String
    let startMS, endMS: Int

    private static let words = Set([
        "fuck","fucks","fucked","fucking","fuckin","fucker","fuckers","fuckhead","fuckface",
        "motherfucker","motherfuckers","motherfucking","motherfuckin","motherfucked",
        "shit","shits","shitty","shitting","bullshit","horseshit","dipshit","shithead","bullshitting",
        "bitch","bitches","bitching","bitchy","asshole","assholes","arsehole","arseholes",
        "damn","damned","goddamn","goddamned","dammit","goddammit"
    ])
    static func normalized(_ word:String) -> String {
        word.lowercased().filter { $0.isLetter }
    }

    static func matches(in tokens:[TimedWord]) -> [TimedWord] {
        var result = [TimedWord]()
        for (i,word) in tokens.enumerated() {
            var match = word
            if !words.contains(word.token) {
                guard i > 0 else { continue }
                let previous = tokens[i-1]
                guard word.startMS - previous.endMS <= 160,
                      words.contains(previous.token + word.token) else { continue }
                match = TimedWord(token:previous.token+word.token,startMS:previous.startMS,endMS:word.endMS)
            }
            result.append(match)
        }
        return result
    }

    // Allow for imprecision in Apple's word timestamps on both sides.
    func edit(durationMS:Int) -> Mask? {
        let a = max(0,startMS-320), b = min(durationMS,endMS+360)
        return a < b ? Mask(startMS:a,endMS:b):nil
    }

    static func edits(for tokens:[TimedWord], durationMS:Int) -> [Mask] {
        matches(in:tokens).compactMap { $0.edit(durationMS:durationMS) }
    }
}

// An actual, bounded player decision. Its timestamps are on the episode clock,
// not the Mac's wall clock. Never encode this into the library or diagnostics.
struct SpeechWindow:Identifiable,Sendable {
    let read:Range<Int>
    let committed:Range<Int>
    let text:String
    let matches:[TimedWord]
    let cuts:[Range<Int>]
    var id:Int { committed.lowerBound }
}

struct SpeechReading:Sendable {
    let text:String
    let matches:[TimedWord]
    let edits:[Mask]
}

@available(iOS 26, macOS 26, *)
enum EnglishSpeech {
    static let locale = Locale(identifier:"en-US")
    static func ready() async -> Bool {
        guard SpeechTranscriber.isAvailable else { return false }
        return await SpeechTranscriber.installedLocales.contains {
            $0.language == locale.language
        }
    }

    static func install() async throws {
        guard SpeechTranscriber.isAvailable else {
            throw PodError.invalid("Apple Speech isn’t available on this device.")
        }
        let transcriber = SpeechTranscriber(locale:locale,preset:.timeIndexedTranscriptionWithAlternatives)
        if let request = try await AssetInventory.assetInstallationRequest(supporting:[transcriber]) {
            try await request.downloadAndInstall()
        }
        guard await ready() else { throw PodError.invalid("The English model isn’t ready. Try again on Wi-Fi.") }
    }

    // A complete finite local window lets us wait for final word times, including
    // in silence. No dictation/network fallback, microphone, or transcript storage.
    static func recognize(_ samples:[Float],keepTail:Bool = false,inspect:Bool = false) async throws -> SpeechReading {
        try Task.checkCancellation()
        guard !samples.isEmpty else { return SpeechReading(text:"",matches:[],edits:[]) }
        guard let format = AVAudioFormat(commonFormat:.pcmFormatInt16,sampleRate:16000,channels:1,interleaved:false),
              let input = AVAudioPCMBuffer(pcmFormat:format,frameCapacity:AVAudioFrameCount(samples.count)),
              let channel = input.int16ChannelData?[0] else {
            throw PodError.invalid("Couldn’t prepare speech input.")
        }
        input.frameLength = AVAudioFrameCount(samples.count)
        for i in samples.indices {
            let value = samples[i].isFinite ? samples[i] : 0
            channel[i] = Int16((max(-1,min(1,value))*32767).rounded())
        }
        let module = SpeechTranscriber(locale:locale,transcriptionOptions:[],reportingOptions:[],
                                       attributeOptions:[.audioTimeRange])
        let analyzer = SpeechAnalyzer(modules:[module],options:.init(priority:.userInitiated,modelRetention:.lingering))
        let results = Task {
            var words = [TimedWord]()
            var phrases = [String]()
            for try await result in module.results {
                try Task.checkCancellation()
                let text = result.text
                if inspect { phrases.append(String(text.characters)) }
                for run in text.runs {
                    guard let time = run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self],
                          time.start.seconds.isFinite, time.end.seconds.isFinite,
                          time.start.seconds >= 0, time.end.seconds <= 60 else { continue }
                    let token = TimedWord.normalized(String(text[run.range].characters))
                    if !token.isEmpty {
                        words.append(TimedWord(token:token, startMS:Int((time.start.seconds*1000).rounded()),
                                               endMS:Int((time.end.seconds*1000).rounded())))
                    }
                }
            }
            let matches = TimedWord.matches(in:words)
            let length = (samples.count+15)/16 + (keepTail ? 360:0)
            return SpeechReading(text:phrases.joined(separator:" "),matches:inspect ? matches:[],
                                 edits:matches.compactMap { $0.edit(durationMS:length) })
        }
        return try await withTaskCancellationHandler {
            do {
                let stream = AsyncStream<AnalyzerInput> { sink in
                    sink.yield(AnalyzerInput(buffer:input))
                    sink.finish()
                }
                if let end = try await analyzer.analyzeSequence(stream) {
                    try await analyzer.finalizeAndFinish(through:end)
                } else { await analyzer.cancelAndFinishNow() }
                try Task.checkCancellation()
                return try await results.value
            } catch {
                results.cancel()
                await analyzer.cancelAndFinishNow()
                throw error
            }
        } onCancel: {
            results.cancel()
            Task { await analyzer.cancelAndFinishNow() }
        }
    }
}

// Every edit can reach back at most the selected amount from the end of
// the analyzed prefix. Do not expose any overshoot from the 400 ms decoder.
// The older, independent clip preview keeps its four-second batch policy.
final class WordCheck {
    static let strideMS = 4000
    static let historyMS = 1600
    static let rightMS = 2000
    private var start = 0
    private var samples = [Float]()
    private(set) var masks = [Mask]()
    private(set) var checkedMS = 0
    private let limitMS:Int
    private let stepMS:Int
    private let episode:Bool
    var needMS: Int { checkedMS + max(limitMS,stepMS) }

    init(lookaheadMS:Int? = nil,checkedMS:Int = 0) {
        self.checkedMS = checkedMS
        episode = lookaheadMS != nil
        limitMS = lookaheadMS ?? Self.strideMS + Self.rightMS
        if let lookaheadMS {
            // Never advance farther than a new result can reach back.
            stepMS = Self.cadence(for:lookaheadMS)
        } else {
            stepMS = Self.strideMS
        }
    }

    static func cadence(for budget:Int) -> Int { min(budget,800,max(250,budget/3)) }

    func append(_ audio:[Float]) { samples += audio }
    func discard(throughMS:Int) { masks.removeAll { $0.endMS <= throughMS } }

    @discardableResult
    func check(ending:Bool, inspectionOriginMS:Int? = nil) async throws -> SpeechWindow? {
        guard #available(iOS 26, macOS 26, *) else { throw PodError.invalid("Apple Speech requires iOS 26.") }
        let end = start+(samples.count+15)/16
        let through = ending && end <= needMS ? end : checkedMS + stepMS
        guard through > checkedMS && (ending || end >= needMS) else { return nil }
        let count = min(samples.count,(needMS-start)*16)
        let firstEligible = max(checkedMS,start + (count+15)/16 - limitMS)
        let found = try await EnglishSpeech.recognize(Array(samples.prefix(count)),keepTail:episode,
                                                       inspect:inspectionOriginMS != nil)
        try Task.checkCancellation()
        var next = masks
        for range in found.edits {
            let a = range.startMS + start, b = range.endMS + start
            if b > firstEligible && a < through {
                next.append(Mask(startMS:max(firstEligible,a),endMS:b))
            }
        }
        masks.removeAll(keepingCapacity:true)
        for var range in next.sorted(by: { $0.startMS < $1.startMS }) {
            if let last = masks.last, last.endMS >= range.startMS {
                range.startMS = last.startMS
                range.endMS = max(last.endMS,range.endMS)
                masks.removeLast()
            }
            masks.append(range)
        }
        let snapshot = inspectionOriginMS.map { origin -> SpeechWindow in
            let offset = origin + start
            let matches = found.matches.map {
                TimedWord(token:$0.token,startMS:offset+$0.startMS,endMS:offset+$0.endMS)
            }
            let cuts = masks.compactMap { mask -> Range<Int>? in
                let lo = max(checkedMS,mask.startMS), hi = min(through,mask.endMS)
                return lo < hi ? (origin+lo)..<(origin+hi):nil
            }
            return SpeechWindow(read:offset..<(offset+(count+15)/16),
                                committed:(origin+checkedMS)..<(origin+through),text:found.text,
                                matches:matches,cuts:cuts)
        }
        checkedMS = through
        let keepFrom = max(0,checkedMS - Self.historyMS)
        samples.removeFirst(min(samples.count,(keepFrom-start)*16))
        start = keepFrom
        return snapshot
    }
}

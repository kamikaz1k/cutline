import AVFoundation
import Foundation
import Speech

enum FilterEngine: String, Sendable {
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
struct TimedWord {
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

    static func edits(for tokens:[TimedWord], durationMS:Int) -> [Mask] {
        var result = [Mask]()
        for (i,word) in tokens.enumerated() {
            var beginning = word.startMS
            if !words.contains(word.token) {
                guard i > 0 else { continue }
                let previous = tokens[i-1]
                guard word.startMS - previous.endMS <= 160,
                      words.contains(previous.token + word.token) else { continue }
                beginning = previous.startMS
            }
            // Word timestamps are approximate. Cover consonants and inflections
            // on both sides instead of assuming phoneme-accurate boundaries.
            let a = max(0,beginning-320)
            let b = min(durationMS,word.endMS+360)
            if a < b { result.append(Mask(startMS:a,endMS:b)) }
        }
        return result
    }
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
    static func recognize(_ samples:[Float],keepTail:Bool = false) async throws -> [Mask] {
        try Task.checkCancellation()
        guard !samples.isEmpty else { return [] }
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
            for try await result in module.results {
                try Task.checkCancellation()
                let text = result.text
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
            return TimedWord.edits(for:words,durationMS:(samples.count+15)/16 + (keepTail ? 360:0))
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
            // Amortize the cost of finishing a recognition window. At 100 ms
            // a 250 ms update may only change the last 100 ms of that prefix.
            stepMS = min(800,max(250,lookaheadMS/3))
        } else {
            stepMS = Self.strideMS
        }
    }

    func append(_ audio:[Float]) { samples += audio }
    func discard(throughMS:Int) { masks.removeAll { $0.endMS <= throughMS } }

    func check(ending:Bool) async throws {
        guard #available(iOS 26, macOS 26, *) else { throw PodError.invalid("Apple Speech requires iOS 26.") }
        let end = start+(samples.count+15)/16
        let through = ending && end <= needMS ? end : checkedMS + stepMS
        guard through > checkedMS && (ending || end >= needMS) else { return }
        let count = min(samples.count,(needMS-start)*16)
        let firstEligible = max(checkedMS,start + (count+15)/16 - limitMS)
        let found = try await EnglishSpeech.recognize(Array(samples.prefix(count)),keepTail:episode)
        try Task.checkCancellation()
        var next = masks
        for range in found {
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
        checkedMS = through
        let keepFrom = max(0,checkedMS - Self.historyMS)
        samples.removeFirst(min(samples.count,(keepFrom-start)*16))
        start = keepFrom
    }
}

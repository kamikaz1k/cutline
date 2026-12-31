import Foundation

// All budgets are measured on the source timeline, even at 2x playback.
// The audio already scheduled with AVAudioEngine is a separate quantity.
enum EpisodeLookahead: Int, CaseIterable, Sendable {
    case ms100 = 100, ms250 = 250, ms500 = 500, twoSeconds = 2000, threeSeconds = 3000
    static let tuned:[Self] = [.ms100,.ms250,.ms500]
    var title:String { rawValue < 1000 ? "\(rawValue) ms" : "\(rawValue/1000) s" }
}

extension FilterEngine {
    static var tinyAvailable:Bool {
        #if canImport(TinyASRNative)
        return TinyASRModel.bundled
        #else
        return false
        #endif
    }

    var recommendedLookahead:EpisodeLookahead {
        switch self {
        case .tiny: return .threeSeconds
        case .nemotron: return .ms500
        case .rapid: return .ms250
        case .speech,.compact: return .twoSeconds
        }
    }

    var availableLookaheads:[EpisodeLookahead] {
        if self == .tiny { return [.twoSeconds,.threeSeconds] }
        return self == .rapid ? EpisodeLookahead.tuned : EpisodeLookahead.allCases
    }

    static func saved(in prefs:UserDefaults?) -> Self? {
        if let detector = prefs?.string(forKey:"podcast.detector") { return Self(rawValue:detector) }
        // Older versions used false for Apple Speech. A missing key means a fresh install.
        return (prefs?.object(forKey:"podcast.compact") as? Bool).map { $0 ? .compact : .speech }
    }
}

struct DetectorLookaheads {
    private static let key = "podcast.detectorLookaheads"
    private var choices:[String:Int]

    init(from prefs:UserDefaults?) {
        if let stored = prefs?.dictionary(forKey:Self.key) as? [String:Int] {
            choices = stored
        } else {
            choices = [:]
            // The old global value belongs only to the last selected detector.
            if let engine = FilterEngine.saved(in:prefs),
               let value = EpisodeLookahead(rawValue:prefs?.integer(forKey:"podcast.lookaheadMS") ?? 0),
               engine.availableLookaheads.contains(value) {
                choices[engine.rawValue] = value.rawValue
            }
        }
    }

    subscript(engine:FilterEngine) -> EpisodeLookahead {
        guard let raw = choices[engine.rawValue],let value = EpisodeLookahead(rawValue:raw),
              engine.availableLookaheads.contains(value) else { return engine.recommendedLookahead }
        return value
    }

    mutating func select(_ engine:FilterEngine,lookahead:EpisodeLookahead,in prefs:UserDefaults?) {
        let value = engine.availableLookaheads.contains(lookahead) ? lookahead : engine.recommendedLookahead
        choices[engine.rawValue] = value.rawValue
        prefs?.set(choices,forKey:Self.key)
        prefs?.set(engine.rawValue,forKey:"podcast.detector")
        prefs?.set(value.rawValue,forKey:"podcast.lookaheadMS")
    }
}

struct EpisodeFilter:Equatable, Sendable {
    let engine:FilterEngine
    let lookahead:EpisodeLookahead
    let mode:SoundMode

    static let podcastDefault = Self(engine:.tiny,lookahead:FilterEngine.tiny.recommendedLookahead,mode:.bleep)

    // A nil store models a fresh install for the silent playback and UI checks.
    static func restored(from prefs:UserDefaults?,nemotron:Bool,tuned:Bool,compact:Bool = true,tiny:Bool = false) -> Self {
        var engine = FilterEngine.saved(in:prefs) ?? podcastDefault.engine
        if engine == .tiny && !tiny { engine = nemotron ? .nemotron : .speech }
        if engine == .compact && !compact { engine = tiny ? .tiny : (nemotron ? .nemotron : .speech) }
        if (engine == .nemotron && !nemotron) || (engine == .rapid && !tuned) {
            engine = tiny ? .tiny : .speech
        }
        let sound = SoundMode(rawValue:prefs?.string(forKey:"podcast.sound") ?? "")
        return Self(engine:engine,lookahead:DetectorLookaheads(from:prefs)[engine],mode:sound ?? podcastDefault.mode)
    }
}

// A public phone build has both Metal detectors. Apple Speech is optional
// and the compact Core ML pair only exists in some research installations.
struct DetectorAvailability {
    let nemotron:Bool
    let tuned:Bool
    let speech:Bool?
    let compact:Bool
    var tiny = false

    var background:FilterEngine? {
        if speech == true { return .speech }
        if tiny { return .tiny }
        return compact ? .compact : nil
    }

    var engines:[FilterEngine] {
        var choices:[FilterEngine] = []
        if tiny { choices.append(.tiny) }
        if nemotron { choices.append(.nemotron) }
        if tuned { choices.append(.rapid) }
        if speech != false { choices.append(.speech) }
        if compact { choices.append(.compact) }
        return choices
    }

    func resolve(_ preferred:FilterEngine,backgrounded:Bool) -> FilterEngine? {
        if backgrounded {
            if preferred == .tiny && tiny { return .tiny }
            if preferred == .compact && compact { return .compact }
            return background
        }
        if engines.contains(preferred) { return preferred }
        if preferred == .speech && compact { return .compact }
        return engines.first
    }
}

protocol EpisodeDetector:AnyObject {
    var masks:[Mask] { get }
    func append(_ mono:[Float],ending:Bool) throws
    func discard(throughMS:Int)
}

// A single encoder state consumes 20 ms once, then 80 ms at a time. Ticks
// need not align with decoder boundaries. An alert at T can never edit audio
// earlier than T - lookahead, even when the decoder has read much farther.
final class NemoEpisodeScan:EpisodeDetector {
    private let model:NemoMetal
    private let budgetMS:Int
    private var partial = [Int16]()
    private var heard = 0
    private(set) var masks = [Mask]()

    init(model:NemoMetal,lookahead:EpisodeLookahead) {
        self.model = model
        budgetMS = lookahead.rawValue
        model.reset()
        partial.reserveCapacity(1280)
    }

    private func tick() throws {
        try Task.checkCancellation()
        heard += partial.count/16
        let labels = try model.push(partial[...])
        partial.removeAll(keepingCapacity:true)
        guard !labels.isEmpty else { return }
        var range = Mask(startMS:max(0,heard-budgetMS),endMS:heard+240)
        if let last = masks.last, last.endMS >= range.startMS {
            range.startMS = last.startMS
            masks.removeLast()
        }
        masks.append(range)
    }

    func append(_ mono:[Float],ending:Bool) throws {
        for value in mono {
            let sample = value.isFinite ? max(-1,min(1,value)):0
            partial.append(Int16(clamping:Int((sample*32768).rounded())))
            if partial.count == (heard == 0 ? 320:1280) { try tick() }
        }
        guard ending else { return }
        // Only drain ticks that can still affect a real sample. Silence counts
        // toward the deadline and never becomes part of the playback stream.
        let lastMS = heard + (partial.count+15)/16
        while heard + (heard == 0 ? 20:80) < lastMS + budgetMS {
            let missing = (heard == 0 ? 320:1280) - partial.count
            partial.append(contentsOf:repeatElement(0,count:missing))
            try tick()
        }
    }

    func discard(throughMS:Int) {
        masks.removeAll { $0.endMS <= throughMS }
    }
}

// Reproduce the 10 ms editor and the 20 ms safety margin of the study.
// Lookahead here is on the source timeline. Prerecorded blocks wait for
// processing before playback, so an overloaded device buffers instead of
// silently letting unchecked audio through.
final class RapidEpisodeScan:EpisodeDetector {
    private let model:NemoRapid
    private var gate:NemoRapidGate
    private var partial = [Int16]()
    private var watches = [(label:Int,heard:Int,end:Int)]()
    private(set) var masks = [Mask]()

    init(model:NemoRapid,lookahead:EpisodeLookahead) throws {
        self.model = model
        gate = try NemoRapidGate(model.rule(lookahead.rawValue))
        model.reset()
        partial.reserveCapacity(1280)
    }

    private func include(_ start:Int,_ end:Int) {
        guard end > start else { return }
        if let last = masks.last,last.endMS >= start {
            masks[masks.count-1] = Mask(startMS:min(last.startMS,start),endMS:max(last.endMS,end))
        } else { masks.append(Mask(startMS:start,endMS:end)) }
    }

    private func packet(until stop:Int = .max) throws {
        for scores in try model.push(partial[...]) {
            guard gate.heard+20 < stop else { break }
            let label = gate.push(scores)
            let now = gate.heard
            let rule = gate.rule
            let left = max(0,now+20-rule.ms+9)/10*10
            watches.removeAll { now > $0.heard+400 || left > $0.end }
            for i in watches.indices {
                let old = watches[i]
                if scores[5*5+old.label-1] >= rule.extension.threshold {
                    let end = now+rule.extension.padding
                    if end > old.end {
                        include(old.end,end)
                        watches[i].end = end
                    }
                }
            }
            if let label {
                include(left,now+240)
                watches.append((label,now,now+240))
            }
        }
        partial.removeAll(keepingCapacity:true)
    }

    func append(_ mono:[Float],ending:Bool) throws {
        for value in mono {
            let sample = value.isFinite ? max(-1,min(1,value)):0
            partial.append(Int16(clamping:Int((sample*32768).rounded())))
            if partial.count == 1280 { try packet() }
        }
        guard ending else { return }
        let stop = gate.heard+(partial.count+15)/16+gate.rule.ms-20
        while gate.heard+20 < stop {
            partial.append(contentsOf:repeatElement(0,count:1280-partial.count))
            try packet(until:stop)
        }
    }

    func discard(throughMS:Int) {
        masks.removeAll { $0.endMS <= throughMS }
    }
}

// All synchronous decoder, network and GPU work happens on a serial worker.
// Rebuilding a filter reuses the decoder, including its bounded PCM cache.
actor EpisodeWorker {
    private let queue = DispatchSerialQueue(label:"org.example.cutlinepods.decoder",qos:.userInitiated)
    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }
    private let url: URL
    private let offset, estimate: Double
    private var source: EpisodeSource?
    private var reader: EpisodeStream?
    private var last: EpisodeFilter?
    private var nextFrame = 0
    private var nemotron:NemoMetal?
    private var rapid:NemoRapid?
    #if canImport(TinyASRNative)
    private var tiny:TinyASRModel?
    #endif
    private var compact:SpeechModels?
    nonisolated let remote: RangedAudio?

    init(url:URL,from:Double,estimate:Double) {
        self.url = url
        offset = from
        self.estimate = estimate
        remote = url.isFileURL ? nil:RangedAudio(url,fullEpisode:true)
    }

    func next(_ filter:EpisodeFilter,from frame:Int,inspectSpeech:Bool = false) async throws -> ClearedBlock {
        try Task.checkCancellation()
        if source == nil { source = try EpisodeSource(url:url,backing:remote,from:offset,estimate:estimate) }
        guard let source else { throw PodError.invalid("Couldn’t open the episode.") }
        try Task.checkCancellation()
        if filter != last || frame != nextFrame || reader == nil {
            reader = nil
            // Release the other encoder before reserving Metal buffers.
            if filter.engine != .nemotron { nemotron = nil }
            if filter.engine != .rapid { rapid = nil }
            if filter.engine != .compact { compact = nil }
            #if canImport(TinyASRNative)
            if filter.engine != .tiny { tiny = nil }
            #endif
            let tinyScan:(any EpisodeDetector)?
            if filter.engine == .tiny {
                #if canImport(TinyASRNative)
                guard let folder = Bundle.main.resourceURL,TinyASRModel.bundled else {
                    throw PodError.invalid("The TinyASR speech files are missing.")
                }
                if tiny == nil { tiny = try TinyASRModel(folder:folder) }
                guard let tiny else { throw PodError.invalid("TinyASR couldn’t start.") }
                let resumeMS = EpisodeStream.warmupMS(source:source,fromFrame:frame)
                tinyScan = try TinyEpisodeScan(model:tiny,lookahead:filter.lookahead,resumeMS:resumeMS)
                #else
                throw PodError.invalid("TinyASR isn’t included in this build.")
                #endif
            } else {
                tinyScan = nil
            }
            switch filter.engine {
            case .tiny: break
            case .rapid:
                if rapid == nil {
                    guard let folder = Bundle.main.resourceURL,NemoRapid.bundled else {
                        throw PodError.invalid("Tuned Nemotron isn’t included in this build.")
                    }
                    rapid = try NemoRapid(folder:folder)
                }
            case .speech:
                guard #available(iOS 26,macOS 26,*),await EnglishSpeech.ready() else {
                    throw PodError.invalid("Install Apple’s English speech model under Settings → Advanced or choose another detector.")
                }
            case .compact:
                if compact == nil { compact = try SpeechModels() }
            case .nemotron:
                if nemotron == nil {
                    guard let folder = Bundle.main.resourceURL,NemoMetal.bundled else {
                        throw PodError.invalid("Nemotron isn’t included in this build.")
                    }
                    nemotron = try NemoMetal(folder:folder)
                }
            }
            try Task.checkCancellation()
            reader = try EpisodeStream(source:source,filter:filter,fromFrame:frame,models:compact,
                                       nemotron:nemotron,rapid:rapid,tinyScan:tinyScan,cancelled:{Task.isCancelled})
        }
        guard let stream = reader else { throw PodError.invalid("Couldn’t prepare the episode filter.") }
        // A cancelled SpeechAnalyzer may still be finishing on another executor.
        // Don't hand its cursor to a newer request while awaiting the next block.
        reader = nil
        let block = try await stream.next(inspectSpeech:inspectSpeech,isolation:self)
        try Task.checkCancellation()
        guard let block,block.firstFrame == frame else {
            throw PodError.invalid("The filtered stream ended unexpectedly. Tap play to retry.")
        }
        reader = stream
        last = filter
        nextFrame = block.endFrame
        return block
    }

    var cachedBlocks:Int { source?.cachedBlocks ?? 0 }
}

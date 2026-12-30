import Foundation

enum LabEngine: String, CaseIterable, Sendable {
    case nemotron = "Nemotron", apple = "Apple Speech"
}

enum LabAudio: String, CaseIterable, Sendable {
    case bleep = "Bleep", mute = "Mute", original = "Original"
}

struct LabWord: Codable, Sendable {
    let word:String
    let a,b,label:Int
    let first:Int?
    let agreement:Bool?
}

struct LabClip: Codable, Sendable {
    let clip,kind:String
    let a,b:Int
    let events:[LabWord]
    var kindText:String {
        switch kind {
        case "ordinary": return "Clean speech"
        case "confusable": return "Similar sound"
        case "target": return "Target word"
        default: return "Your excerpt"
        }
    }
}

struct LabRecord: Codable, Sendable {
    let clips:[LabClip]
    let samples:Int
    let pcmSha256:String
    let nemotron,apple:SpeechTrace
    var duration:Int { (samples+15)/16 }
    var words:[LabWord] { clips.flatMap(\.events) }
    func trace(_ engine:LabEngine) -> SpeechTrace { engine == .nemotron ? nemotron:apple }
    func validate(_ pcm:[Int16]) throws {
        let error = PodError.invalid("The results and audio do not match. Reload the comparison.")
        guard samples == pcm.count, samples > 0, PairedPCM.digest(pcm) == pcmSha256, !clips.isEmpty else { throw error }
        for clip in clips {
            guard 0 <= clip.a, clip.a < clip.b, clip.b <= duration else { throw error }
            for w in clip.events where w.a < clip.a || w.b > clip.b || w.b <= w.a { throw error }
        }
        for run in [nemotron,apple] {
            guard run.samples == samples, run.results >= 0, run.lastHeard >= duration+3000, run.elapsedMS >= run.lastHeard else { throw error }
            var last = 0
            for alert in run.alerts {
                guard (1...5).contains(alert.label), alert.heard > 0, alert.heard <= run.lastHeard,
                      alert.ready >= max(last,alert.heard), alert.ready <= run.elapsedMS else { throw error }
                last = alert.ready
            }
        }
    }
}

// Both detectors use this exact player. One packet is already queued for output.
// Only the as-yet-editable part of the buffer can be replaced. The renderer
// knows nothing about word labels, source boundaries, or later revisions.
enum LabPolicy {
    static let budgets = [100,250,500,3000]
    static func title(_ budget:Int) -> String { budget == 3000 ? "3 sec":"\(budget) ms" }
    static func cuts(_ alerts:[SpeechAlert],budget:Int,end:Int,shorter:Bool = false) -> [Range<Int>] {
        var ranges = [Range<Int>]()
        for alert in alerts {
            let earliest = shorter && budget == 3000 ? max(0,alert.heard-1500):0
            let a = max(earliest,((alert.ready + 20 - budget + 19)/20)*20)
            let b = min(end,alert.heard+240)
            guard b > a else { continue }
            if let last = ranges.last, last.upperBound >= a {
                ranges[ranges.count-1] = last.lowerBound..<max(b,last.upperBound)
            } else { ranges.append(a..<b) }
        }
        return ranges
    }

    static func render(_ pcm:ArraySlice<Int16>, cuts:[Range<Int>], sound:LabAudio) -> [Int16] {
        var out = Array(pcm)
        guard sound != .original else { return out }
        for cut in cuts {
            let from = max(pcm.startIndex,cut.lowerBound*16)
            let to = min(pcm.endIndex,cut.upperBound*16)
            guard from < to else { continue }
            for i in from..<to {
                let fade = min(1,Double(min(i-from,to-1-i))/80)
                out[i-pcm.startIndex] = sound == .mute ? 0:Int16(4587 * fade * sin(Double(i%16) * .pi/8))
            }
        }
        return out
    }
}

struct LabResult: Sendable {
    enum Outcome: String, Sendable { case full = "Full", partial = "Partial", missed = "Missed" }
    struct Detail: Sendable {
        let word:LabWord
        let readyAfter:Int?
        let audibleMS:Int
        let coversRest:Bool
        let outcome:Outcome
    }
    let cuts:[Range<Int>]
    let details:[Detail]
    let byStart,byFirst,controlClips,controlMS,unmatchedAlerts,unmatchedCuts:Int
    var full:Int { details.filter { $0.outcome == .full }.count }
    var partial:Int { details.filter { $0.outcome == .partial }.count }
    var missed:Int { details.count-full-partial }
    var tailCovered:Int { details.filter(\.coversRest).count }
    var matched:Int { details.filter { $0.readyAfter != nil }.count }
    var medianResponseMS:Int? {
        let times = details.compactMap(\.readyAfter).sorted()
        guard !times.isEmpty else { return nil }
        return (times[(times.count-1)/2]+times[times.count/2]+1)/2
    }
    var totalMS:Int { cuts.reduce(0) { $0+$1.count } }

    init(_ data:LabRecord, engine:LabEngine, budget:Int,shorter:Bool = false) {
        let alerts = data.trace(engine).alerts
        let masks = LabPolicy.cuts(alerts,budget:budget,end:data.duration,shorter:shorter)
        self.init(data,alerts:alerts,masks:masks,budget:budget)
    }

    init(_ data:LabRecord,alerts:[SpeechAlert],masks:[Range<Int>],budget:Int) {
        cuts = masks
        // Score only after all edits are fixed. Associate each label with
        // the first available same-class prediction. Never use a label twice.
        let words = data.words
        var matched = [Int:SpeechAlert]()
        for alert in alerts {
            if let i = words.indices.last(where:{ i in
                let w = words[i]
                return matched[i] == nil && w.label == alert.label && w.a <= alert.heard && alert.heard <= w.b+3000
            }) { matched[i] = alert }
        }
        unmatchedAlerts = alerts.count-matched.count
        unmatchedCuts = masks.filter { cut in !words.contains { cut.overlaps($0.a..<$0.b) } }.count
        func overlap(_ range:Range<Int>) -> Int {
            masks.reduce(0) { $0 + $1.clamped(to:range).count }
        }
        let controls = data.clips.filter { ["confusable","ordinary"].contains($0.kind) }.map { overlap($0.a..<$0.b) }
        controlClips = controls.filter { $0>0 }.count
        controlMS = controls.reduce(0,+)
        byStart = matched.filter { $0.value.ready <= words[$0.key].a+budget }.count
        byFirst = matched.filter { $0.value.ready <= (words[$0.key].first ?? words[$0.key].a)+budget }.count
        details = words.enumerated().map { i,word in
            let removed = overlap(word.a..<word.b)
            let covered = masks.contains { $0.lowerBound <= (word.first ?? word.a) && $0.upperBound >= word.b }
            return Detail(word:word,readyAfter:matched[i].map { $0.ready-word.a },
                          audibleMS:word.b-word.a-removed,coversRest:covered,
                          outcome:removed == word.b-word.a ? .full:removed == 0 ? .missed:.partial)
        }
    }
}

/// The new head uses different alerts per delay and can extend active cuts.
/// These are recorded Mac decisions, never inputs to either live detector.
struct TunedReplay:Decodable,Sendable {
    let alerts:[SpeechAlert]
    let cuts:[[Int]]
    let muted:String

    static func load(_ url:URL,record:LabRecord) throws -> [Int:LabResult] {
        let all = try JSONDecoder().decode([String:[String:Self]].self,from:Data(contentsOf:url))
        let invalid = PodError.invalid("The tuned comparison doesn’t match this audio.")
        guard let tracks = all[record.pcmSha256],Set(tracks.keys) == ["100","250","500"] else { throw invalid }
        var results = [Int:LabResult]()
        for (key,track) in tracks {
            guard let budget = Int(key) else { throw invalid }
            var previous = 0
            for a in track.alerts {
                guard (1...5).contains(a.label),a.heard > 0,a.heard.isMultiple(of:20),
                      a.ready >= max(previous,a.heard),a.heard <= record.duration+3100 else { throw invalid }
                previous = a.ready
            }
            var ranges = [Range<Int>]()
            for span in track.cuts {
                guard span.count == 2,span[0] >= (ranges.last?.upperBound ?? 0),
                      span[0] < span[1],span[1] <= record.duration else { throw invalid }
                ranges.append(span[0]..<span[1])
            }
            results[budget] = LabResult(record,alerts:track.alerts,masks:ranges,budget:budget)
        }
        return results
    }
}

struct LabSession: Sendable {
    let record:LabRecord
    let pcm:[Int16]
    let source:String
    let local:Bool
    let labeled:Bool
    var shorter = false
    private(set) var tuned = [Int:LabResult]()
    private let scores:[Int:[LabEngine:LabResult]]
    private let shortScores:[LabEngine:LabResult]

    init(record:LabRecord, pcm:[Int16], source:String, local:Bool, labeled:Bool = true) throws {
        try record.validate(pcm)
        self.record = record
        self.pcm = pcm
        self.source = source
        self.local = local
        self.labeled = labeled
        shortScores = Dictionary(uniqueKeysWithValues:LabEngine.allCases.map {
            ($0,LabResult(record,engine:$0,budget:3000,shorter:true))
        })
        scores = Dictionary(uniqueKeysWithValues:LabPolicy.budgets.map { delay in
            (delay,Dictionary(uniqueKeysWithValues:LabEngine.allCases.map { method in
                (method,LabResult(record,engine:method,budget:delay))
            }))
        })
    }

    func result(_ engine:LabEngine, _ budget:Int) -> LabResult {
        if shorter && budget == 3000,let value = shortScores[engine] { return value }
        return scores[budget]?[engine] ?? LabResult(record,engine:engine,budget:budget)
    }

    static func load(mix:Bool) async throws -> LabSession {
        guard let url = Bundle.main.url(forResource:mix ? "ComparisonMix":"ComparisonTest",withExtension:"json"),
              let audio = Bundle.main.url(forResource:mix ? "PodcastMix":"ComparisonTest",withExtension:"wav")
        else { throw PodError.invalid("The paired recording is missing from this build.") }
        let metadata = try JSONDecoder().decode(LabRecord.self,from:Data(contentsOf:url))
        let pcm = try PairedPCM.read(audio)
        try Task.checkCancellation()
        var session = try LabSession(record:metadata,pcm:pcm,source:mix ? "Podcast mix":"Test clips",local:false)
        if let replay = Bundle.main.url(forResource:"TunedReplay",withExtension:"json") {
            session.tuned = try TunedReplay.load(replay,record:metadata)
        }
        return session
    }
}

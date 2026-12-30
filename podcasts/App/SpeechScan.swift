import Foundation

// The same 20 ms speech analysis drives full episodes and the comparison sheet.
// A model instance belongs to one serial worker. Test fixtures never supply masks.
final class SpeechModels {
    static let bundled = Bundle.main.url(forResource:"Redactor",withExtension:"mlmodelc") != nil &&
        Bundle.main.url(forResource:"Phonetic",withExtension:"mlmodelc") != nil &&
        Bundle.main.url(forResource:"MFCC",withExtension:"bin") != nil

    let podcast: Detector
    let phonetic: Detector

    init(resources:URL? = nil) throws {
        #if targetEnvironment(simulator) || os(macOS)
        let cpu = true
        #else
        let cpu = false
        #endif
        guard let root = resources ?? Bundle.main.resourceURL else { throw PodError.invalid("Missing filter resources.") }
        let constants = root.appendingPathComponent("MFCC.bin")
        podcast = try Detector(modelURL:root.appendingPathComponent("Redactor.mlmodelc"),constantsURL:constants,cpuOnly:cpu)
        phonetic = try Detector(modelURL:root.appendingPathComponent("Phonetic.mlmodelc"),constantsURL:constants,cpuOnly:cpu)
        guard podcast.right == phonetic.right else { throw PodError.invalid("The speech models have different clocks.") }
    }
}

// Both checkpoints use the same five word classes. Require sustained support,
// and keep the original high-confidence podcast decisions available independently.
struct WordRules {
    private var strong = [Int](repeating:0,count:6)
    private var agreement = [Int](repeating:0,count:6)
    private var peak = [Float](repeating:0,count:6)
    private var longWordRun = 0
    private var longWordPeak: Float = 0
    private var lastSupport = -1000
    private var active = 0
    private var lastVoiceFrame = -1000
    private(set) var count = 0

    struct Update {
        let start: Int?
        let end: Int
        let seen: Int
    }

    mutating func consume(_ p:[Float], _ q:[Float], frame:Int, seen:Int) -> Update? {
        var best = 0, first = frame
        var strength: Float = 0
        for label in 1...5 {
            strong[label] = p[label] >= 0.975 ? strong[label]+1 : 0
            if p[label] >= 0.82 && q[label] >= 0.65 {
                agreement[label] += 1
                peak[label] = max(peak[label],p[label],q[label])
            } else {
                agreement[label] = 0
                peak[label] = 0
            }
            // Class 4 is a longer compound. The phonetic checkpoint can peak
            // on the second syllable when the podcast checkpoint is uncertain.
            if label == 4 {
                if p[label] >= 0.01 { lastSupport = frame }
                if q[label] >= 0.65 {
                    longWordRun += 1
                    longWordPeak = max(longWordPeak,q[label])
                } else { longWordRun = 0; longWordPeak = 0 }
            }
            let primary = strong[label] >= 5
            let joint = agreement[label] >= 7 && peak[label] >= 0.95
            let compound = label == 4 && longWordRun >= 3 && longWordPeak >= 0.8 && frame-lastSupport <= 8
            guard primary || joint || compound else { continue }
            let score = primary ? p[label] : max(p[label],q[label])
            if score > strength {
                strength = score
                best = label
                first = frame - (primary ? 5 : joint ? 7 : 3) + 1
            }
        }
        if active != 0 && (best == active || (best == 0 && max(p[active],q[active]) >= 0.30)) {
            lastVoiceFrame = frame
            return Update(start:nil,end:frame*10 + 180,seen:seen)
        }
        if frame-lastVoiceFrame > 4 { active = 0 }
        guard best != 0 else { return nil }
        count += 1
        active = best
        lastVoiceFrame = frame
        let lead = best == 4 ? 480:220
        return Update(start:max(0,first*10-lead),end:frame*10+180,seen:seen)
    }
}

private struct EditTimeline {
    let delay: Int
    var edits = [Mask]()
    var currentStart: Int?

    mutating func apply(_ update:WordRules.Update) {
        if let start = update.start { currentStart = max(start,update.seen+10-delay) }
        guard let start = currentStart else { return }
        // A late extension cannot reach back into already-played audio.
        let available = max(start,update.seen+10-delay)
        guard available < update.end else { return }
        var combined = Mask(startMS:available,endMS:update.end)
        while let last = edits.last, last.endMS >= combined.startMS {
            combined.startMS = min(last.startMS,combined.startMS)
            combined.endMS = max(last.endMS,combined.endMS)
            edits.removeLast()
        }
        edits.append(combined)
    }
}

final class SpeechScan {
    // Source time, not a wall-clock sleep. This is longer than the model's
    // right context, decision run and maximum backward mask combined.
    static let aheadMS = 2000
    private let podcast: Detector.Feed
    private let phonetic: Detector.Feed
    private var rules = WordRules()
    private var tracks: [EditTimeline]
    private var ended = false
    var samplesRead: Int { podcast.received }
    var detections: Int { rules.count }
    var pending: [Mask] { tracks[0].edits }

    init(_ models:SpeechModels, comparing:Bool = false,lookaheadMS:Int = 2000) throws {
        podcast = try Detector.Feed(models.podcast,policy:models.podcast.previewPolicy)
        phonetic = try Detector.Feed(models.phonetic,policy:models.phonetic.previewPolicy)
        tracks = (comparing ? [Self.aheadMS,100,250,500] : [lookaheadMS]).map { EditTimeline(delay:$0) }
    }

    func push(_ block:ArraySlice<Float>) throws {
        guard !ended, block.count == 320 else { throw PodError.invalid("Unexpected audio block.") }
        try step(block)
    }

    func finish(_ tail:ArraySlice<Float> = []) throws {
        guard !ended, tail.count < 320 else { throw PodError.invalid("Unexpected end of audio.") }
        ended = true
        if !tail.isEmpty { try step(tail) }
        while podcast.index*160 < podcast.received { try step([]) }
    }

    private func step(_ block:ArraySlice<Float>) throws {
        var frames = [[Float]]()
        let start = podcast.index
        try podcast.step(block) { frames.append($0) }
        try phonetic.step(block) { [self] q in
            let i = phonetic.index-start
            guard frames.indices.contains(i) else { return }
            if let update = rules.consume(frames[i],q,frame:phonetic.index,seen:phonetic.seen) {
                for index in tracks.indices { tracks[index].apply(update) }
            }
        }
        guard podcast.index == phonetic.index else { throw PodError.invalid("Speech analysis lost synchronization.") }
    }

    func discard(throughMS:Int) {
        for index in tracks.indices { tracks[index].edits.removeAll { $0.endMS <= throughMS } }
        podcast.discardPlayed(through:throughMS*16)
        phonetic.discardPlayed(through:throughMS*16)
    }

    func masks() -> [Int:[Mask]] {
        let end = (samplesRead+15)/16
        return Dictionary(uniqueKeysWithValues:tracks.map { t in
            (t.delay,t.edits.compactMap { mask -> Mask? in
                let finish = min(end,mask.endMS)
                return mask.startMS < finish ? Mask(startMS:mask.startMS,endMS:finish):nil
            })
        })
    }
}

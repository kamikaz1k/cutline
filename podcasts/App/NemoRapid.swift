import Foundation

/// Epoch 8 of the 20 ms fine-tune. A podcast gives us four ticks per GPU
/// submission. The encoder never mixes the four histories. In the head, only
/// phase zero updates the deep context and the residuals advance in time order.
final class NemoRapid {
    private let core:NemoEncoder
    private let head:RapidHead
    private var frame = 0
    static var bundled:Bool { NemoEncoder.bundled(.tuned) }

    init(folder:URL) throws {
        core = try NemoEncoder(folder:folder,edition:.tuned)
        head = RapidHead(core.w)
        reset()
    }

    func rule(_ ms:Int) throws -> NemoRapidRule {
        guard let rule = core.w.rules.first(where:{ $0.ms == ms }) else {
            throw PodError.invalid("Choose 100, 250 or 500 ms for tuned Nemotron.")
        }
        return rule
    }

    func reset() {
        frame = 0
        core.reset()
        head.reset()
    }

    func push(_ pcm:ArraySlice<Int16>) throws -> [[Float]] {
        guard pcm.count == 1280 else { throw PodError.invalid("Incomplete four-tick packet.") }
        return try autoreleasepool {
            try Task.checkCancellation()
            core.prepare(pcm,frame:frame)
            try core.dispatch { pass in core.encode(pass,frame:frame) }
            let scores = head.scores(early:core.early,slow:core.slow)
            guard scores.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
                throw PodError.invalid("Tuned Nemotron returned an invalid score.")
            }
            frame += 1
            return scores
        }
    }
}

private final class RapidHead {
    typealias Affine = NemoHead.Affine
    struct Projection {
        let mean,scale:[Float]
        let project:Affine
        init(_ prefix:String,_ weights:NemoWeights) {
            mean = weights.array("head."+prefix+"_mean")
            scale = weights.array("head."+prefix+"_scale")
            project = Affine(prefix,weights)
        }
        func call(_ x:[Float]) -> [Float] {
            var z = x
            for i in z.indices { z[i] = max(-6,min(6,(z[i]-mean[i])*scale[i])) }
            return RapidHead.gelu(project.linear(z))
        }
    }
    struct Residual {
        let norm,mix,finish:Affine
        let length:Int
        var history = [[Float]]()
        init(_ path:String,_ i:Int,_ weights:NemoWeights) {
            let key = path+".\(i)."
            norm = Affine(key+"norm",weights)
            mix = Affine(key+"mix",weights)
            finish = Affine(key+"finish",weights)
            length = 2 << i
        }
        mutating func reset() {
            history = Array(repeating:Array(repeating:0,count:192),count:length)
        }
        mutating func step(_ x:inout [Float]) {
            let y = norm.normalize(x)
            let input = history[0]+history[length/2]+y
            history.removeFirst()
            history.append(y)
            let residual = finish.linear(RapidHead.gelu(mix.linear(input)))
            for i in x.indices { x[i] += residual[i] }
        }
    }
    private let fast,deep:Projection
    private var acoustic,blocks:[Residual]
    private let join,norm,out:Affine
    private let phase:[Float]

    init(_ w:NemoWeights) {
        fast = Projection("fast",w)
        deep = Projection("slow",w)
        acoustic = (0..<2).map { Residual("acoustic",$0,w) }
        blocks = (0..<4).map { Residual("blocks",$0,w) }
        join = Affine("join",w)
        norm = Affine("norm",w)
        out = Affine("out",w)
        phase = w.array("head.phase")
    }

    func reset() {
        for i in acoustic.indices { acoustic[i].reset() }
        for i in blocks.indices { blocks[i].reset() }
    }

    private static func gelu(_ x:[Float]) -> [Float] {
        x.map { (0.5*$0)*(1+erff($0*0.70710678118)) }
    }

    func scores(early:NemoTensor,slow:NemoTensor) -> [[Float]] {
        let context = deep.call(slow.halves(4096))
        return (0..<4).map { tick -> [Float] in
            var u = fast.call(early.advanced(tick*2048).halves(1024))
            for i in acoustic.indices { acoustic[i].step(&u) }
            var z = Self.gelu(join.linear(u+context))
            for i in z.indices { z[i] += phase[tick*192+i] }
            for i in blocks.indices { blocks[i].step(&z) }
            let logits = out.linear(norm.normalize(z))
            var margins = [Float](repeating:0,count:75)
            for i in margins.indices {
                let base = (i/5)*6
                margins[i] = logits[base+1+i%5]-logits[base]
            }
            return margins
        }
    }
}

/// Three fixed rules from the locked development sweep. On each tick, compare
/// the best class to its threshold, then apply a per-class 720 ms cooldown.
struct NemoRapidGate {
    let rule:NemoRapidRule
    private var previous = [Float]()
    private var next = [Int](repeating:0,count:5)
    private(set) var heard = 0
    init(_ rule:NemoRapidRule) { self.rule = rule }

    private func combine(_ z:[Float],_ c:Int) -> Float {
        func m(_ i:Int) -> Float { z[5*i+c] }
        let mid:Float = 0.40*m(1)+0.40*m(7)+0.20*m(11)
        let late:Float = 0.52*m(2)+0.20*m(12)+0.28*m(14)
        let broad:Float = 0.46*m(8)+0.24*m(9)+0.30*m(14)
        switch rule.mode {
        case .opening:
            let early:Float = 0.42*m(0)+0.27*m(6)+0.31*m(13)
            return max(0.5*early+0.5*m(11)+1.5,mid,late-0.75,broad,m(3)-3)
        case .deadline:
            return max(mid+0.5,0.55*late+0.45*m(12)+0.75,broad,m(3)-1)
        case .late:
            return max(mid-1.5,late+1,broad,m(3)-1)
        }
    }

    mutating func push(_ margins:[Float]) -> Int? {
        heard += 20
        let raw = (0..<5).map { combine(margins,$0) }
        var scores = raw
        if !previous.isEmpty {
            for c in raw.indices { scores[c] = (1-rule.smooth)*raw[c]+rule.smooth*previous[c] }
        }
        previous = raw
        scores[1] -= rule.penalty
        var best = 0
        for i in 1..<5 where scores[i] > scores[best] { best = i }
        guard scores[best] >= rule.threshold,heard >= next[best] else { return nil }
        next[best] = heard+720
        return best+1
    }
}

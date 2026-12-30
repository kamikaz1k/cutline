import Accelerate
import Foundation

// Translation of the frozen NumPy early-head layers. Inputs are the two
// causal encoder taps, not transcripts or reference word marks.
final class NemoHead {
    struct Affine {
        let weight,bias:[Float]
        init(_ name:String,_ w:NemoWeights) {
            weight = w.array("head."+name+".weight")
            bias = w.array("head."+name+".bias")
        }
        func linear(_ x:[Float]) -> [Float] {
            var y = [Float](repeating:0,count:bias.count)
            vDSP_mmul(weight,1,x,1,&y,1,vDSP_Length(bias.count),1,vDSP_Length(x.count))
            for i in y.indices { y[i] += bias[i] }
            return y
        }
        func normalize(_ x:[Float]) -> [Float] {
            let avg = x.reduce(0,+)/Float(x.count)
            var variance:Float = 0
            for v in x { variance += (v-avg)*(v-avg) }
            let gain = 1/sqrt(variance/Float(x.count)+1e-5)
            return x.indices.map { (x[$0]-avg)*gain*weight[$0]+bias[$0] }
        }
    }

    private let mean,scales:[Float]
    private let project,norm,out:Affine
    private let blocks:[(Affine,Affine,Affine)]
    private var cache = [[[Float]]]()
    init(_ weights:NemoWeights) {
        mean = weights.array("head.mean")
        scales = weights.array("head.scale")
        project = Affine("project",weights)
        norm = Affine("norm",weights)
        out = Affine("out",weights)
        blocks = [0,1].map { i in
            let base = "blocks.\(i)."
            return (Affine(base+"norm",weights),Affine(base+"mix",weights),Affine(base+"finish",weights))
        }
        reset()
    }

    func reset() {
        let empty = [Float](repeating:0,count:160)
        cache = [[empty,empty],[empty,empty,empty,empty]]
    }

    private func gelu(_ x:[Float]) -> [Float] {
        x.map { (0.5*$0)*(1+erff($0*0.70710678118)) }
    }

    func margins(early:[Float],late:[Float]) -> [Float] {
        var x = [Float]()
        x.reserveCapacity(2048)
        for tap in [early,late] {
            let step = max(tap.reduce(Float(0)) { max($0,abs($1)) }/127,1e-6)
            let scale = Float(Float16(step))
            for v in tap {
                let i = x.count
                let raw = (v/step).rounded(.toNearestOrEven)*scale
                x.append(max(-6,min(6,(raw-mean[i])*scales[i])))
            }
        }
        var z = gelu(project.linear(x))
        for j in blocks.indices {
            let (standardize,mix,finish) = blocks[j]
            let y = standardize.normalize(z)
            let u = cache[j][0]+cache[j][cache[j].count/2]+y
            cache[j].removeFirst()
            cache[j].append(y)
            let h = finish.linear(gelu(mix.linear(u)))
            for i in z.indices { z[i] += h[i] }
        }
        let raw = out.linear(norm.normalize(z))
        return (0..<10).map { i in
            let start = i < 5 ? 0:6
            return raw[start+1+i%5]-raw[start]
        }
    }
}

struct NemoGate {
    let rule:NemoRule
    private var previous = [Float](repeating:-.infinity,count:10)
    private var early = [[Float]](repeating:[Float](repeating:-.infinity,count:5),count:3)
    private var next = [Int](repeating:0,count:6)
    private var merge = [Int](repeating:0,count:6)
    private var quiet = [Int](repeating:0,count:6)
    private var token = ""
    private var fired = false

    init(_ rule:NemoRule) { self.rule = rule }

    private mutating func text(_ pieces:[String]) -> [Int] {
        var found = [Int]()
        for piece in pieces {
            for ch in piece.lowercased() {
                if ch >= "a", ch <= "z", ch.isASCII {
                    if token.count < 16 { token.append(ch) }
                } else if (ch == "'" || ch == "’") && !token.isEmpty && token.last != "'" {
                    token.append("'")
                } else {
                    if token.last == "'" { token.removeLast() }
                    if !fired,let label = ProvisionalWords.classes[token] { found.append(label) }
                    token = ""
                    fired = false
                }
            }
            if !fired,let label = ProvisionalWords.classes[token] {
                found.append(label)
                fired = true
            }
        }
        return found
    }

    mutating func push(_ margins:[Float],pieces:[String],frame:Int) -> [Int] {
        let now = frame*80+20
        let smooth = margins.indices.map { 0.7*margins[$0]+0.3*previous[$0] }
        previous = margins
        var best = -Float.infinity
        var label = 1
        for i in 0..<5 {
            let joint = rule.second*smooth[5+i]+(1-rule.second)*early[0][i]+rule.boost
            let s = max(smooth[i],joint)
            if s > best { label = i+1; best = s }
        }
        early.removeFirst()
        early.append(Array(smooth.prefix(5)))
        var out = [Int]()
        if best >= rule.threshold && frame >= next[label] {
            next[label] = frame+rule.cooldown
            if now >= merge[label] {
                merge[label] = now+rule.cooldown*80
                quiet[label] = now+rule.spelling_delay
                out.append(label)
            }
        }
        for word in text(pieces) where now >= quiet[word] && now >= merge[word] {
            merge[word] = now+rule.cooldown*80
            out.append(word)
        }
        return out
    }
}

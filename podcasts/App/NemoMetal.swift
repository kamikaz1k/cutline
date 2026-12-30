import Foundation
import Metal

/// Native, single-stream version of the cached 24-layer encoder and greedy RNN-T.
/// Keep 56 prior encoder frames and 8 convolution states per layer. No microphone,
/// network, transcripts, Swift package or Python runtime is needed on the phone.
final class NemoMetal {
    private typealias Pass = NemoEncoder.Pass
    private let encoder:NemoEncoder
    private let w:NemoWeights
    private let rule:NemoRule
    private let head:NemoHead
    private var gate:NemoGate
    private var frame = 0
    private let prompt,enc,pred,hidden,cell,gates,joint,classes:NemoTensor
    #if NEMO_CHECK
    private(set) var lastTokens = [Int]()
    private(set) var lastMargins = [Float]()
    func taps() -> [[Float]] { [encoder.early.halves(1024),encoder.act.halves(1024)] }
    #endif

    static var bundled:Bool { NemoEncoder.bundled(.staged) }

    init(folder:URL) throws {
        let core = try NemoEncoder(folder:folder,edition:.staged)
        encoder = core
        w = core.w
        guard let rule = w.rule else { throw PodError.invalid("Missing Nemotron rule.") }
        self.rule = rule
        head = NemoHead(w)
        gate = NemoGate(rule)
        func allocate(_ halves:Int) throws -> NemoTensor { try NemoEncoder.buffer(core.device,halves) }
        prompt = try allocate(1024)
        pred = try allocate(640)
        enc = try allocate(640)
        hidden = try allocate(2*640)
        cell = try allocate(2*640)
        gates = try allocate(2560)
        joint = try allocate(640)
        classes = try allocate(13088)
        reset()
    }

    func reset() {
        encoder.reset()
        // One-hot en-US language prompt follows the final encoder output.
        encoder.act.pointer.assumingMemoryBound(to:Float16.self)[1024] = 1
        for i in 0..<2 {
            hidden.advanced(i*1280).pointer.copyMemory(from:w["initial.h.\(i)"].pointer,byteCount:1280)
            cell.advanced(i*1280).pointer.copyMemory(from:w["initial.c.\(i)"].pointer,byteCount:1280)
        }
        pred.pointer.copyMemory(from:w["initial.pred"].pointer,byteCount:1280)
        frame = 0
        gate = NemoGate(rule)
        head.reset()
    }

    func warm() throws {
        let silence = [Int16](repeating:0,count:1280)
        for i in 0..<4 {
            try Task.checkCancellation()
            _ = try push(silence.prefix(i==0 ? 320:1280))
        }
        reset()
    }

    private func encode(_ pass:Pass) {
        encoder.encode(pass,frame:frame)
        pass.dense("prompt_kernel.0",encoder.act,encoder.ff,2048,1152,true)
        pass.dense("prompt_kernel.2",encoder.ff,prompt,1024,2048)
        pass.dense("joint.enc",prompt,enc,640,1024)
    }

    private func predict(_ token:Int,_ pass:Pass) {
        var input = w["decoder.prediction.embed.weight"].advanced(token*1280)
        for i in 0..<2 {
            let prefix = "decoder.prediction.dec_rnn.lstm.\(i)."
            let h = hidden.advanced(i*1280)
            pass.run("dense",2560*32,[input,w[prefix+"Wx"],w[prefix+"bias"],gates],640)
            pass.run("dense",2560*32,[h,w[prefix+"Wh"],w[prefix+"bias"],gates],640,2)
            pass.run("lstm",640,[gates,h,cell.advanced(i*1280)])
            input = h
        }
        pass.dense("joint.pred",input,pred,640,640)
    }

    private func decode(_ pass:Pass) {
        pass.run("joint",640,[enc,pred,joint])
        pass.dense("joint.joint_net.2",joint,classes,13088,640)
    }

    private func best() throws -> Int {
        let scores = classes.pointer.assumingMemoryBound(to:Float16.self)
        var index = 0
        for i in 1...13087 where scores[i] > scores[index] { index = i }
        guard scores[index].isFinite else { throw PodError.invalid("Invalid detector output.") }
        return index
    }

    func push(_ pcm:ArraySlice<Int16>) throws -> [Int] {
        try autoreleasepool {
            encoder.prepare(pcm,frame:frame)
            try encoder.dispatch { pass in encode(pass); decode(pass) }
            var pieces = [String]()
            #if NEMO_CHECK
            lastTokens.removeAll(keepingCapacity:true)
            #endif
            for j in 0..<10 {
                let token = try best()
                if token == 13087 { break }
                #if NEMO_CHECK
                lastTokens.append(token)
                #endif
                pieces.append(w.vocabulary[token])
                try encoder.dispatch { pass in
                    predict(token,pass)
                    if j<9 { decode(pass) }
                }
            }
            let margins = head.margins(early:encoder.early.halves(1024),late:encoder.act.halves(1024))
            guard margins.allSatisfy(\.isFinite) else { throw PodError.invalid("The detector returned an invalid score.") }
            #if NEMO_CHECK
            lastMargins = margins
            #endif
            let alerts = gate.push(margins,pieces:pieces,frame:frame)
            frame += 1
            return alerts
        }
    }
}

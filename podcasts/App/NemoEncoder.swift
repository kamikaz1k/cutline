import Foundation
import Metal

/// Shared streaming Conformer. Staged uses one 4-bit path. The tuned model
/// reuses the front end with four independent phases and FP16 layers.
final class NemoEncoder {
    let device:MTLDevice
    private let queue:MTLCommandQueue
    private let kernels:[String:MTLComputePipelineState]
    let w:NemoWeights
    private let features:NemoFeatures
    private let tuned:Bool
    private let lanes:Int
    private let mel,c1,c2,c3,norm,q,logits,att,depth,keys,values,conv:NemoTensor
    let act,ff,early,slow:NemoTensor
    private let prefixes = (0..<24).map { "encoder.layers.\($0)." }

    static func bundled(_ edition:NemoWeights.Edition) -> Bool {
        Bundle.main.url(forResource:edition.rawValue,withExtension:"bin") != nil &&
        Bundle.main.url(forResource:edition.rawValue,withExtension:"json") != nil
    }

    init(folder:URL,edition:NemoWeights.Edition) throws {
        guard let device = MTLCreateSystemDefaultDevice(),let queue = device.makeCommandQueue() else {
            throw PodError.invalid("Metal isn’t available on this device.")
        }
        self.device = device
        self.queue = queue
        let lib = try device.makeLibrary(source:NemoKernels.source,options:nil)
        var kernels = [String:MTLComputePipelineState]()
        let extra = edition == .tuned ? ["rescale","linear16"]:["packed","lstm","joint"]
        for name in ["down","point","dense","norm","causal","scores","attend"] + extra {
            guard let f = lib.makeFunction(name:name) else { throw PodError.invalid("Missing GPU function.") }
            let pipeline = try device.makeComputePipelineState(function:f)
            guard pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 256 else {
                throw PodError.invalid("This GPU doesn’t support the streaming model.")
            }
            kernels[name] = pipeline
        }
        self.kernels = kernels
        w = try NemoWeights(device:device,folder:folder,edition:edition)
        features = try NemoFeatures(w)
        tuned = edition == .tuned
        lanes = tuned ? 4:1
        let states = 8*lanes+16
        func allocate(_ halves:Int) throws -> NemoTensor { try Self.buffer(device,halves) }
        mel = try allocate(lanes*17*128)
        c1 = try allocate(9*65*256)
        c2 = try allocate(5*33*256)
        c3 = try allocate(5*33*256)
        act = try allocate(tuned ? 4096:1152)
        norm = try allocate(lanes*1024)
        ff = try allocate(lanes*4096)
        q = try allocate(lanes*1024)
        logits = try allocate(lanes*2*57*8)
        att = try allocate(lanes*1024)
        depth = try allocate(lanes*1024)
        early = try allocate(lanes*1024)
        slow = try allocate(tuned ? 4096:1)
        keys = try allocate(states*57*1024)
        values = try allocate(states*57*1024)
        conv = try allocate(states*8*1024)
    }

    static func buffer(_ device:MTLDevice,_ halves:Int) throws -> NemoTensor {
        guard let buffer = device.makeBuffer(length:halves*2,options:.storageModeShared) else {
            throw PodError.invalid("Couldn’t allocate detector state.")
        }
        return NemoTensor(buffer)
    }

    func reset() {
        for cache in [keys,values,conv,act] { memset(cache.pointer,0,cache.storage.length) }
        features.reset()
    }

    func prepare(_ pcm:ArraySlice<Int16>,frame:Int) {
        for phase in 0..<lanes {
            let start = pcm.startIndex + phase*320
            let chunk = tuned ? pcm[start..<(start+320)]:pcm
            let inputs = features.push(chunk,rapidFrame:tuned ? frame:nil)
            inputs.withUnsafeBytes {
                mel.advanced(phase*17*128*2).pointer.copyMemory(from:$0.baseAddress!,byteCount:$0.count)
            }
        }
    }

    struct Pass {
        let commands:MTLComputeCommandEncoder
        let kernels:[String:MTLComputePipelineState]
        let w:NemoWeights

        func run(_ name:String,_ count:Int,_ buffers:[NemoTensor],_ a:Int = 0,_ b:Int = 0,_ c:Int = 0,_ d:Int = 0) {
            commands.setComputePipelineState(kernels[name]!)
            for (i,x) in buffers.enumerated() { commands.setBuffer(x.storage,offset:x.offset,index:i) }
            var dims = SIMD4<UInt32>(UInt32(a),UInt32(b),UInt32(c),UInt32(d))
            commands.setBytes(&dims,length:16,index:8)
            let width = name == "norm" ? 256:128
            commands.dispatchThreads(MTLSize(width:count,height:1,depth:1),
                                     threadsPerThreadgroup:MTLSize(width:width,height:1,depth:1))
        }

        var tuned = false
        var count = 1

        func linear(_ key:String,_ input:NemoTensor,_ output:NemoTensor,_ rows:Int = 1024,_ width:Int = 1024,_ op:Int = 0,stride:Int? = nil) {
            if tuned {
                run("linear16",rows*32,[input,w[key+".weight"],output],width,op,count,stride ?? rows)
                return
            }
            run("packed",rows*32,[input,w[key+".weight"],w[key+".scales"],w[key+".biases"],output],width,op)
        }
        func dense(_ key:String,_ input:NemoTensor,_ output:NemoTensor,_ rows:Int,_ width:Int,_ relu:Bool = false) {
            run("dense",rows*32,[input,w[key+".weight"],w[key+".bias"],output],width,relu ? 1:0)
        }
        func norm(_ key:String,_ input:NemoTensor,_ output:NemoTensor,_ silu:Bool = false) {
            run("norm",256*count,[input,w[key+".weight"],w[key+".bias"],output],silu ? 1:0)
        }
    }

    func dispatch(_ encode:(Pass)->Void) throws {
        try Task.checkCancellation()
        guard let cmd = queue.makeCommandBuffer(),let encoder = cmd.makeComputeCommandEncoder() else {
            throw PodError.invalid("The GPU could not start a streaming step.")
        }
        encode(Pass(commands:encoder,kernels:kernels,w:w))
        encoder.endEncoding()
        try Task.checkCancellation()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else {
            throw cmd.error ?? PodError.invalid("The GPU interrupted this test. Keep the app open while testing.")
        }
    }

    func encode(_ base:Pass,frame:Int) {
        var pass = base
        pass.tuned = tuned
        let t = min(frame,2)
        let key = "encoder.pre_encode.conv."
        for phase in 0..<lanes {
            let src = mel.advanced(phase*17*128*2)
            pass.run("down",(4*t+1)*65*256,[src,w[key+"0.weight"],w[key+"0.bias"],c1],128,65,8*t+1,1)
            pass.run("down",(2*t+1)*33*256,[c1,w[key+"2.weight"],w[key+"2.bias"],c2],65,33,4*t+1,256)
            pass.run("point",(2*t+1)*33*256,[c2,w[key+"3.weight"],w[key+"3.bias"],c3])
            pass.run("down",(t+1)*17*256,[c3,w[key+"5.weight"],w[key+"5.bias"],c2],33,17,2*t+1,256)
            pass.run("point",(t+1)*17*256,[c2,w[key+"6.weight"],w[key+"6.bias"],c3])
            pass.dense("encoder.pre_encode.out",c3.advanced(t*4352*2),act.advanced(phase*2048),1024,4352)
        }
        if tuned { pass.run("rescale",lanes*1024,[act]) }
        for i in 0..<24 {
            // Use consecutive slots for each phase of the first eight layers.
            // Only phase zero reaches the four deeper taps.
            let count = i < 8 ? lanes:1
            let cache = i < 8 ? i*lanes:8*lanes+i-8
            pass.count = count
            let p = prefixes[i]
            let a = p+"self_attn."
            let c = p+"conv."
            let k = keys.advanced(cache*57*2048)
            let v = values.advanced(cache*57*2048)
            let slot = (frame%57)*2048
            pass.norm(p+"norm_feed_forward1",act,norm)
            pass.linear(p+"feed_forward1.linear1",norm,ff,4096,1024,1)
            pass.linear(p+"feed_forward1.linear2",ff,act,1024,4096,2)
            pass.norm(p+"norm_self_att",act,norm)
            pass.linear(a+"linear_q",norm,q)
            pass.linear(a+"linear_k",norm,k.advanced(slot),stride:57*1024)
            pass.linear(a+"linear_v",norm,v.advanced(slot),stride:57*1024)
            pass.run("scores",count*8*57*32,[q,k,w["position.\(i)"],w[a+"pos_bias_u"],w[a+"pos_bias_v"],logits],frame)
            pass.run("attend",count*1024,[logits,v,att],frame)
            pass.linear(a+"linear_out",att,act,1024,1024,3)
            pass.norm(p+"norm_conv",act,norm)
            pass.linear(c+"pointwise_conv1",norm,ff,2048)
            pass.run("causal",count*1024,[ff,w[c+"depthwise_conv.weight"],conv.advanced(cache*8*2048),depth])
            pass.norm(c+"batch_norm",depth,norm,true)
            pass.linear(c+"pointwise_conv2",norm,act,1024,1024,3)
            pass.norm(p+"norm_feed_forward2",act,norm)
            pass.linear(p+"feed_forward2.linear1",norm,ff,4096,1024,1)
            pass.linear(p+"feed_forward2.linear2",ff,act,1024,4096,2)
            if i == (tuned ? 7:15) { pass.norm(p+"norm_out",act,early) }
            if tuned && i >= 11 && i%4 == 3 {
                pass.norm(p+"norm_out",act,slow.advanced(((i-11)/4)*2048))
            }
            pass.norm(p+"norm_out",act,act)
        }
    }
}

import Accelerate
import Foundation

// Centered 512-point transform, 10 ms hops. The last center in an
// encoder tick is 320 samples behind the submitted packet boundary.
final class NemoFeatures {
    private let fft:FFTSetup
    private let hann:[Float]
    private let mel:[Float]
    private var history = [Float16]()
    private var real = [Float](repeating:0,count:512)
    private var imag = [Float](repeating:0,count:512)
    private var power = [Float](repeating:0,count:257)
    private var bands = [Float](repeating:0,count:128)
    private var tail = [Int16]()

    init(_ weights:NemoWeights) throws {
        guard let setup = vDSP_create_fftsetup(9,FFTRadix(kFFTRadix2)) else {
            throw PodError.invalid("Couldn’t set up the audio transform.")
        }
        fft = setup
        hann = weights.array("hann")
        mel = weights.array("mel")
    }
    deinit { vDSP_destroy_fftsetup(fft) }

    func reset() { history.removeAll(keepingCapacity:true); tail.removeAll(keepingCapacity:true) }

    func push(_ samples:ArraySlice<Int16>,rapidFrame:Int? = nil) -> [Float16] {
        let count = tail.isEmpty ? 1:(rapidFrame == nil ? 8:2)
        precondition(samples.count == (count == 8 ? 1280:320))
        let input = tail + Array(samples)
        let excess = history.count + count*128 - 17*128
        if excess > 0 { history.removeFirst(excess) }
        let start = input.count-320-(count-1)*160
        for j in 0..<count {
            let base = start+160*j-256
            for i in 0..<512 {
                let k = base+i
                let v:Float = k < 0 ? 0:Float(input[k])
                let prev:Float = k <= 0 ? 0:Float(input[k-1])
                real[i] = ((v-0.97*prev)/32768) * hann[i]
                imag[i] = 0
            }
            real.withUnsafeMutableBufferPointer { r in
                imag.withUnsafeMutableBufferPointer { m in
                    var split = DSPSplitComplex(realp:r.baseAddress!,imagp:m.baseAddress!)
                    vDSP_fft_zip(fft,&split,1,9,FFTDirection(FFT_FORWARD))
                    vDSP_zvmags(&split,1,&power,1,257)
                }
            }
            vDSP_mmul(mel,1,power,1,&bands,1,128,1,257)
            for value in bands { history.append(Float16(logf(value+5.9604645e-8))) }
        }
        // The next first new frame starts 416 samples before this boundary.
        tail = Array(input.suffix(417))
        // Staggered phases each start at their own first frame. The initial
        // convolution must see zeros before it, even on phases 1, 2 and 3.
        if let frame = rapidFrame { return Array(history.suffix((1+8*min(2,frame))*128)) }
        return history
    }
}

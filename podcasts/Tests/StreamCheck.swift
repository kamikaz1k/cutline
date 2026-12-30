import Foundation

// Compare a decoded file with the same recording streamed over loopback at two offsets.
@main struct StreamCheck {
    // Compare the speech envelope instead of individual samples. Independently opened
    // MP3 windows can have a different decoder priming delay than the complete file.
    static func envelope(_ samples:[Float]) -> [Double] {
        stride(from:0,to:samples.count-80,by:80).map { lo in
            let power = samples[lo..<(lo+80)].reduce(0.0) { $0 + Double($1*$1) }
            return sqrt(power/80)
        }
    }
    static func compare(_ a:[Double],_ b:[Double]) -> (delay:Int, agreement:Double) {
        var best = (delay:0,agreement:-1.0)
        for d in -40...40 {
            var aa = 0.0, bb = 0.0, ab = 0.0
            for i in 40..<(min(a.count,b.count)-40) {
                aa += a[i]*a[i]
                bb += b[i+d]*b[i+d]
                ab += a[i]*b[i+d]
            }
            let agreement = ab / sqrt(max(aa*bb,1e-12))
            if agreement > best.agreement { best = (d*5,agreement) }
        }
        return best
    }

    static func main() async {
        do {
            let file = URL(fileURLWithPath:CommandLine.arguments[1])
            let source = URL(string:CommandLine.arguments[2])!
            let offsets = CommandLine.arguments.last == "long" ? [0.0,661.0,1005.0] : [0.0,25.0,63.0]
            for start in offsets {
                let local = try await AudioWindow.decode(file,from:start)
                let stream = try await AudioWindow.decode(source,from:start)
                let size = min(local.samples.count,stream.samples.count)
                let alignment = compare(envelope(local.samples),envelope(stream.samples))
                let energy = stream.samples.reduce(0.0) { $0 + Double($1*$1) } / Double(size)
                print(file.pathExtension,start,"samples",local.samples.count,stream.samples.count,"lag ms",alignment.delay,"agreement",alignment.agreement)
                guard size > 40_000, size <= 480_000, local.offset == stream.offset,
                      abs(local.samples.count-stream.samples.count) < 3200, abs(alignment.delay) <= 100,
                      alignment.agreement > 0.88, energy > 0.000001 else {
                    throw PodError.invalid("Remote audio differs from the requested passage.")
                }
            }
        } catch {
            print("Stream check failed",error)
            exit(1)
        }
    }
}

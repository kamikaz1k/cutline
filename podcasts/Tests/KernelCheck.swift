import Metal
import Foundation

@main struct KernelCheck {
    static func main() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("Missing Metal GPU") }
        let library = try device.makeLibrary(source:NemoKernels.source,options:nil)
        for k in library.functionNames.sorted() {
            let state = try device.makeComputePipelineState(function:library.makeFunction(name:k)!)
            print(k,state.threadExecutionWidth,state.maxTotalThreadsPerThreadgroup)
        }
    }
}

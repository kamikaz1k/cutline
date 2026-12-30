import CoreML
import Foundation

@main
enum Query {
  static func name(_ d: MLComputeDevice) -> String {
    switch d {
    case .neuralEngine: return "ane"
    case .cpu: return "cpu"
    case .gpu: return "gpu"
    @unknown default: return "other"
    }
  }
  static func main() async {
    do { try await run() } catch {
      FileHandle.standardError.write(Data("Error: \(error.localizedDescription)\n".utf8))
      exit(1)
    }
  }

  static func run() async throws {
    print("Available", MLComputeDevice.allComputeDevices.map(name))
    for path in CommandLine.arguments.dropFirst() {
      let url = try await MLModel.compileModel(at: URL(fileURLWithPath: path))
      defer { try? FileManager.default.removeItem(at: url) }
      let conf = MLModelConfiguration()
      conf.computeUnits = .cpuAndNeuralEngine
      let plan = try await MLComputePlan.load(contentsOf: url, configuration: conf)
      print(path)
      if case .program(let program) = plan.modelStructure {
        var counts = [String: Int]()
        for f in program.functions.values {
          for op in f.block.operations {
            if let usage = plan.deviceUsage(for: op) {
              let key = "\(op.operatorName) \(name(usage.preferred)) \(usage.supported.map(name))"
              counts[key, default: 0] += 1
            }
          }
        }
        print(counts)
      }
    }
  }
}

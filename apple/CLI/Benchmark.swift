import CoreML
import Foundation

@main
enum Benchmark {
  static func main() async {
    do { try await run() } catch {
      FileHandle.standardError.write(Data("Error: \(error.localizedDescription)\n".utf8))
      exit(1)
    }
  }

  static func run() async throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard args.count >= 3 else {
      throw DetectorError.invalid(
        "Usage: censor-bench ASSETS input.f32 output-prefix [cpu|ane] [delay] [threshold] [hits]")
    }
    let assets = URL(fileURLWithPath: args[0], isDirectory: true)
    let url = try await MLModel.compileModel(
      at: assets.appendingPathComponent("Redactor.mlpackage"))
    defer { try? FileManager.default.removeItem(at: url) }
    let cpu = args.count > 3 && args[3] == "cpu"
    let plan = try await Detector.plan(url: url, cpuOnly: cpu)
    let model = try Detector(
      modelURL: url, constantsURL: assets.appendingPathComponent("MFCC.bin"), cpuOnly: cpu)
    if args[1] == "--pipe" {
      // One uint32 sample count followed by that many Float32 samples.
      // Independent clips share only the warmed model, never gate state.
      let encoder = JSONEncoder()
      func readExactly(_ size: Int) throws -> Data {
        var data = Data()
        while data.count < size {
          guard let next = try FileHandle.standardInput.read(upToCount: size - data.count),
            !next.isEmpty
          else { break }
          data.append(next)
        }
        return data
      }
      while true {
        let head = try readExactly(4)
        if head.isEmpty { return }
        guard head.count == 4 else { throw DetectorError.invalid("Partial header.") }
        let count = head.withUnsafeBytes {
          Int(UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)))
        }
        guard (1...16000 * 120).contains(count) else {
          throw DetectorError.invalid("Provide a clip up to two minutes.")
        }
        let data = try readExactly(count * 4)
        guard data.count == count * 4 else { throw DetectorError.invalid("Truncated samples.") }
        let clip = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let report = try model.scan(clip, policy: model.previewPolicy)
        var line = try encoder.encode(report)
        line.append(10)
        try FileHandle.standardOutput.write(contentsOf: line)
      }
    }
    let data = try Data(contentsOf: URL(fileURLWithPath: args[1]))
    let audio = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var policy = model.previewPolicy
    if args.count > 4, let delay = Int(args[4]) { policy.delayMS = delay }
    if args.count > 5, let threshold = Float(args[5]) { policy.threshold = threshold }
    if args.count > 6, let hits = Int(args[6]) { policy.hits = hits }
    var scores = [Float]()
    let report = try model.scan(audio, policy: policy) { scores += $0 }
    try scores.withUnsafeBytes { bytes in
      try Data(bytes).write(to: URL(fileURLWithPath: args[2] + ".scores"))
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(report).write(to: URL(fileURLWithPath: args[2] + ".json"))
    try encoder.encode(plan).write(to: URL(fileURLWithPath: args[2] + "-plan.json"))
    print("Preferred operations", plan)
    print("20 ms blocks", report.blocks, "p95 ms", report.p95MS, "max ms", report.maxMS)
    print("Events", report.events.count, "masks", report.masks.count)
  }
}

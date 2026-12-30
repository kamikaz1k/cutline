import CoreML
import Foundation

@main
enum StreamCLI {
  static func main() async {
    do { try await run() } catch {
      FileHandle.standardError.write(Data("Error: \(error.localizedDescription)\n".utf8))
      exit(1)
    }
  }

  static func run() async throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard (1...3).contains(args.count), args.count < 2 || ["mute", "beep"].contains(args[1]) else {
      throw DetectorError.invalid(
        "Usage: censor-stream ASSETS [beep|mute] [delay-ms] < mono.f32 > filtered.f32")
    }
    let assets = URL(fileURLWithPath: args[0], isDirectory: true)
    let url = try await MLModel.compileModel(
      at: assets.appendingPathComponent("Redactor.mlpackage"))
    defer { try? FileManager.default.removeItem(at: url) }
    let detector = try Detector(
      modelURL: url, constantsURL: assets.appendingPathComponent("MFCC.bin"), cpuOnly: false)
    var policy = detector.previewPolicy
    if args.count > 2 {
      guard let d = Int(args[2]), (0...10000).contains(d) else {
        throw DetectorError.invalid("Invalid delay.")
      }
      policy.delayMS = d
    }
    let live = try LiveRedactor(
      detector: detector, policy: policy, mute: args.count > 1 && args[1] == "mute")
    var pending = Data()
    func write(_ samples: [Float]) throws {
      if !samples.isEmpty {
        try samples.withUnsafeBytes { bytes in
          try FileHandle.standardOutput.write(contentsOf: Data(bytes))
        }
      }
    }
    while let data = try FileHandle.standardInput.read(upToCount: 1280 - pending.count),
      !data.isEmpty
    {
      pending.append(data)
      if pending.count == 1280 {
        let audio = pending.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        try write(live.push(audio))
        pending.removeAll(keepingCapacity: true)
      }
    }
    guard pending.count % 4 == 0 else { throw DetectorError.invalid("Partial float sample.") }
    let tail = pending.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    try write(live.finish(tail))
  }
}

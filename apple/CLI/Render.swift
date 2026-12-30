import CoreML
import Foundation

@main
enum Render {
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
        "Usage: censor-render MODEL_DIR source output.caf [beep|mute] [delay] [threshold] [hits]")
    }
    let assets = URL(fileURLWithPath: args[0], isDirectory: true)
    let source = URL(fileURLWithPath: args[1])
    let destination = URL(fileURLWithPath: args[2])
    guard !FileManager.default.fileExists(atPath: destination.path) else {
      throw DetectorError.invalid("Choose a new output filename.")
    }
    let compiled = try await MLModel.compileModel(
      at: assets.appendingPathComponent("Redactor.mlpackage"))
    defer { try? FileManager.default.removeItem(at: compiled) }
    let detector = try Detector(
      modelURL: compiled, constantsURL: assets.appendingPathComponent("MFCC.bin"), cpuOnly: false)
    var policy = detector.previewPolicy
    if args.count > 4, let delay = Int(args[4]) { policy.delayMS = delay }
    if args.count > 5, let threshold = Float(args[5]) { policy.threshold = threshold }
    if args.count > 6, let hits = Int(args[6]) { policy.hits = hits }
    let samples = try Media.mono16k(source)
    let report = try detector.scan(samples, policy: policy)
    try Media.render(
      source: source, destination: destination, masks: report.masks,
      mute: args.count > 3 && args[3] == "mute")
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    print(String(decoding: try encoder.encode(report), as: UTF8.self))
  }
}

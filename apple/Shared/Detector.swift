import Accelerate
import CoreML
import Foundation

enum DetectorError: LocalizedError {
  case invalid(String)
  var errorDescription: String? {
    switch self {
    case .invalid(let reason): return reason
    }
  }
}

/// MFCC matrices from the same NeMo checkpoint as the encoder. Run on
/// a worker, never on an audio render callback.
final class Frontend {
  private let fft: FFTSetup
  private let window, dct: [Float]
  let banks: [[Float]]
  let normalize: Bool
  private var real = [Float](repeating: 0, count: 512)
  private var imag = [Float](repeating: 0, count: 512)
  private var power = [Float](repeating: 0, count: 257)
  private var energy = [Float](repeating: 0, count: 64)

  init(url: URL, views: Int, normalize: Bool) throws {
    self.normalize = normalize
    let data = try Data(contentsOf: url)
    guard data.count == (400 + 257 * 64 * views + 64 * 64) * 4,
      let setup = vDSP_create_fftsetup(9, FFTRadix(kFFTRadix2))
    else {
      throw DetectorError.invalid("Invalid MFCC constants or FFT setup.")
    }
    let weights = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    window = Array(weights.prefix(400))
    banks = (0..<views).map { index in
      let offset = 400 + index * 257 * 64
      return Array(weights[offset..<(offset + 257 * 64)])
    }
    dct = Array(weights.suffix(64 * 64))
    fft = setup
  }
  deinit { vDSP_destroy_fftsetup(fft) }

  func features(_ pcm: [Float], start: Int) -> [Float] {
    var mean: Float = 0
    var gain: Float = 1
    if normalize {
      for i in 0..<400 { mean += pcm[start + i] }
      mean /= 400
      var energy: Float = 0
      for i in 0..<400 {
        let centered = pcm[start + i] - mean
        energy += centered * centered
      }
      gain = 0.05 / sqrtf(energy / 400 + 0.000025)
    }
    for i in 0..<400 { real[i] = (pcm[start + i] - mean) * gain * window[i] }
    for i in 400..<512 { real[i] = 0 }
    for i in 0..<512 { imag[i] = 0 }
    real.withUnsafeMutableBufferPointer { rp in
      imag.withUnsafeMutableBufferPointer { ip in
        var complex = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
        vDSP_fft_zip(fft, &complex, 1, 9, FFTDirection(FFT_FORWARD))
        vDSP_zvmags(&complex, 1, &power, 1, 257)
      }
    }
    var result = [Float](repeating: 0, count: 64 * banks.count)
    for (index, mel) in banks.enumerated() {
      vDSP_mmul(power, 1, mel, 1, &energy, 1, 1, 64, 257)
      for i in 0..<64 { energy[i] = logf(energy[i] + 1e-6) }
      result.withUnsafeMutableBufferPointer { output in
        vDSP_mmul(energy, 1, dct, 1, output.baseAddress! + 64 * index, 1, 1, 64, 64)
      }
    }
    return result
  }
}

struct Mask: Codable, Equatable {
  var startMS, endMS: Int
}

struct Trigger: Codable {
  var label, frame, seenMS: Int
  var score: Float
  var endFrame: Int
}

struct Policy: Decodable {
  enum CodingKeys: String, CodingKey {
    case threshold, hits
    case preMS = "pre_ms"
    case postMS = "post_ms"
    case reserveMS = "reserve_ms"
  }
  static func decode(_ value: String?) throws -> Policy {
    guard let text = value else { return Policy() }
    return try JSONDecoder().decode(Policy.self, from: Data(text.utf8))
  }
  var threshold: Float = 0.85
  var hits = 3
  var delayMS = 500
  var preMS = 110
  var postMS = 120
  var reserveMS = 10
}

/// A low threshold sustains a confirmed event until speech tails off.
struct Gate {
  let policy: Policy
  private var label = 0, count = 0
  private var active = false
  private(set) var events = [Trigger]()
  private(set) var pending = [Mask]()
  init(policy: Policy) { self.policy = policy }

  mutating func consume(_ probabilities: [Float], frame: Int, seen: Int) {
    let best = probabilities.indices.max(by: { probabilities[$0] < probabilities[$1] })!
    let score = probabilities[best]
    if active, let last = events.last {
      if probabilities[last.label] >= 0.30 {
        events[events.count - 1].endFrame = frame
        extend(startFrame: last.frame, endFrame: frame, seen: seen)
        return
      }
      if frame - last.endFrame < 4 && (best == 0 || score < policy.threshold) { return }
      active = false
      count = 0
    }
    guard best != 0 && score >= policy.threshold else {
      count = 0
      return
    }
    count = best == label ? count + 1 : 1
    label = best
    if count >= policy.hits {
      active = true
      events.append(
        Trigger(
          label: label, frame: frame - count + 1, seenMS: seen,
          score: score, endFrame: frame))
      extend(startFrame: frame - count + 1, endFrame: frame, seen: seen)
    }
  }

  private mutating func extend(startFrame: Int, endFrame: Int, seen: Int) {
    let start = max(0, startFrame * 10 - policy.preMS, seen + policy.reserveMS - policy.delayMS)
    let end = endFrame * 10 + policy.postMS
    guard end > start else { return }
    if let last = pending.last, start <= last.endMS {
      pending[pending.count - 1].endMS = max(last.endMS, end)
    } else {
      pending.append(Mask(startMS: start, endMS: end))
    }
  }

  mutating func discardPlayed(through sample: Int) {
    while let first = pending.first, first.endMS * 16 <= sample { pending.removeFirst() }
    if events.count > 1 { events.removeFirst(events.count - 1) }
  }

  func masks(durationMS: Int) -> [Mask] {
    pending.compactMap { span in
      let end = min(span.endMS, durationMS)
      return span.startMS < end ? Mask(startMS: span.startMS, endMS: end) : nil
    }
  }
}

struct Report: Codable {
  let events: [Trigger]
  let masks: [Mask]
  let durationMS, firstResultMS, delayMS: Int
  let p50MS, p95MS, p99MS, maxMS, elapsedMS: Double
  let overReserve, blocks: Int
}

final class Detector {
  let right: Int
  let previewPolicy, quietPolicy: Policy
  private let agc: Bool
  private let returnsLogits: Bool
  private let model: MLModel
  private let front: Frontend
  private let input: MLMultiArray
  private let provider: MLDictionaryFeatureProvider

  static func configuration(cpuOnly: Bool) -> MLModelConfiguration {
    let config = MLModelConfiguration()
    config.computeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
    return config
  }

  init(modelURL: URL, constantsURL: URL, cpuOnly: Bool) throws {
    model = try MLModel(contentsOf: modelURL, configuration: Self.configuration(cpuOnly: cpuOnly))
    guard let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String],
      let n = Int(meta["right"] ?? ""), (0...108).contains(n)
    else {
      throw DetectorError.invalid("Encoder is missing timing metadata.")
    }
    right = n
    agc = meta["agc"] == "1"
    returnsLogits = meta["output_type"] == "logits"
    previewPolicy = try Policy.decode(meta["preview"])
    quietPolicy = try Policy.decode(meta["quiet"])
    guard let views = Int(meta["views"] ?? ""), views == 1 || views == 6 else {
      throw DetectorError.invalid("Invalid spectral view count.")
    }
    front = try Frontend(url: constantsURL, views: views, normalize: meta["normalize"] == "1")
    input = try MLMultiArray(shape: [1, 64, NSNumber(value: views), 110], dataType: .float32)
    provider = try MLDictionaryFeatureProvider(dictionary: [
      "mfcc": MLFeatureValue(multiArray: input)
    ])
    for i in 0..<input.count { input[i] = 0 }
    _ = try predict()  // warm up before measuring
  }

  static func plan(url: URL, cpuOnly: Bool) async throws -> [String: Int] {
    let plan = try await MLComputePlan.load(
      contentsOf: url, configuration: configuration(cpuOnly: cpuOnly))
    var counts = [String: Int]()
    if case .program(let program) = plan.modelStructure {
      for function in program.functions.values {
        for op in function.block.operations {
          guard let device = plan.deviceUsage(for: op)?.preferred else { continue }
          let name: String
          switch device {
          case .neuralEngine: name = "Neural Engine"
          case .cpu: name = "CPU"
          case .gpu: name = "GPU"
          @unknown default: name = "other"
          }
          counts[name, default: 0] += 1
        }
      }
    }
    return counts
  }

  private func predict() throws -> [[Float]] {
    guard
      let scores = try model.prediction(from: provider).featureValue(for: "scores")?
        .multiArrayValue,
      scores.count == 12
    else { throw DetectorError.invalid("Unexpected Core ML output.") }
    return (0..<2).map { frame in
      let row = (0..<6).map { label in
        scores[[0, NSNumber(value: label), NSNumber(value: frame)]].floatValue
      }
      guard returnsLogits else { return row }
      // Preserve probability precision at the high decision thresholds.
      let maximum = row.max()!
      let values = row.map { expf($0 - maximum) }
      let total = values.reduce(0, +)
      return values.map { $0 / total }
    }
  }

  /// A single serial worker owns a detector and its stream. Never run
  /// inference or memory allocation in an audio I/O render callback.
  final class Feed {
    private let detector: Detector
    private var pcm: [Float]
    private var history: [[Float]]
    private var energies = [Double]()
    private(set) var gate: Gate
    private(set) var seen = 0
    private(set) var index = 0
    private(set) var received = 0
    let firstResultMS: Int

    init(_ detector: Detector, policy: Policy) throws {
      guard policy.delayMS >= 0, policy.hits > 0, policy.threshold > 0,
        policy.threshold < 1, policy.preMS >= 0, policy.postMS >= 0,
        policy.reserveMS >= 0
      else {
        throw DetectorError.invalid("Invalid detection settings.")
      }
      self.detector = detector
      gate = Gate(policy: policy)
      firstResultMS = (detector.right * 160 + 360 + 319) / 320 * 20
      // The -10 ms feature includes the first 40 live samples.
      let primed = max(0, 107 - detector.right)
      pcm = [Float](repeating: 0, count: 200 + (108 - detector.right - primed) * 160)
      let zero = detector.front.features([Float](repeating: 0, count: 400), start: 0)
      history = Array(repeating: zero, count: primed)
    }

    /// Supply up to 320 real samples. A short block signals the final
    /// partial block. Use empty blocks only to drain the analysis tail.
    @discardableResult
    func step(_ samples: ArraySlice<Float>, observer: (([Float]) -> Void)? = nil) throws -> Bool {
      guard samples.count <= 320 else { throw DetectorError.invalid("Oversized input block.") }
      received += samples.count
      if detector.agc {
        // Match the 600 ms trailing energy in matchbox/level.py.
        // This copy is for analysis only, never for playback.
        let energy = samples.reduce(0.0) { $0 + Double($1) * Double($1) } / 320
        energies.append(energy)
        if energies.count > 30 { energies.removeFirst() }
        let avg = energies.reduce(0, +) / Double(energies.count)
        let gain = Float(min(12, max(0.4, 0.045 / sqrt(avg + 0.000009))))
        pcm.append(contentsOf: samples.map { $0 * gain })
      } else {
        pcm.append(contentsOf: samples)
      }
      pcm.append(contentsOf: repeatElement(0, count: 320 - samples.count))
      seen += 20
      guard seen >= firstResultMS else { return false }
      try autoreleasepool {
        let needed = 110 - history.count
        for j in 0..<needed { history.append(detector.front.features(pcm, start: j * 160)) }
        pcm.removeFirst(needed * 160)
        let views = detector.front.banks.count
        detector.input.withUnsafeMutableBufferPointer(ofType: Float.self) { values, strides in
          for column in 0..<110 {
            for view in 0..<views {
              let base = view * strides[2] + column * strides[3]
              for mel in 0..<64 {
                values[base + mel * strides[1]] = history[column][view * 64 + mel]
              }
            }
          }
        }
        history.removeFirst(2)
        for probabilities in try detector.predict() where index * 160 < received {
          gate.consume(probabilities, frame: index, seen: seen)
          observer?(probabilities)
          index += 1
        }
      }
      return true
    }

    func discardPlayed(through sample: Int) { gate.discardPlayed(through: sample) }
  }

  /// Analyze a whole file using the same worker as continuous PCM. This adds
  /// timing and debugging history, which the live worker is free to discard.
  func scan(_ samples: [Float], policy: Policy, observer: (([Float]) -> Void)? = nil) throws
    -> Report
  {
    guard !samples.isEmpty else { throw DetectorError.invalid("Empty input.") }
    let feed = try Feed(self, policy: policy)
    let duration = (samples.count + 15) / 16
    var costs = [Double]()
    let began = CFAbsoluteTimeGetCurrent()
    while feed.index * 160 < samples.count {
      try Task.checkCancellation()
      let tick = CFAbsoluteTimeGetCurrent()
      let start = feed.received
      let end = min(start + 320, samples.count)
      if try feed.step(samples[start..<end], observer: observer) {
        costs.append((CFAbsoluteTimeGetCurrent() - tick) * 1000)
      }
    }
    let elapsed = (CFAbsoluteTimeGetCurrent() - began) * 1000
    costs.sort()
    func p(_ q: Double) -> Double { costs[Int((Double(costs.count - 1) * q).rounded())] }
    return Report(
      events: feed.gate.events, masks: feed.gate.masks(durationMS: duration),
      durationMS: duration, firstResultMS: feed.firstResultMS, delayMS: policy.delayMS,
      p50MS: p(0.5), p95MS: p(0.95), p99MS: p(0.99), maxMS: p(1), elapsedMS: elapsed,
      overReserve: costs.filter { $0 > Double(policy.reserveMS) }.count, blocks: costs.count)
  }
}

/// Bounded PCM queue for a source the app controls. 16 kHz mono Float32,
/// a single serial producer, and no need for a transcript or full input file.
/// The playback client provides transport buffering and scheduling.
final class LiveRedactor {
  private let feed: Detector.Feed
  private let mute: Bool
  private let delay: Int
  private var samples = [Float]()
  private var cursor = 0
  private var finished = false

  init(detector: Detector, policy: Policy, mute: Bool) throws {
    feed = try Detector.Feed(detector, policy: policy)
    self.mute = mute
    self.delay = policy.delayMS * 16
  }

  func push(_ block: [Float]) throws -> [Float] {
    guard !finished, block.count == 320 else {
      throw DetectorError.invalid("Supply exactly 320 samples per live block.")
    }
    return try process(block[...])
  }

  func finish(_ tail: [Float] = []) throws -> [Float] {
    guard !finished, tail.count < 320 else {
      throw DetectorError.invalid("Supply at most 319 samples to finish once.")
    }
    finished = true
    var output = [Float]()
    if !tail.isEmpty { output += try process(tail[...]) }
    while !samples.isEmpty { output += try process([]) }
    return output
  }

  private func process(_ input: ArraySlice<Float>) throws -> [Float] {
    try feed.step(input)
    samples.append(contentsOf: input)
    let end = min(feed.received, max(cursor, feed.seen * 16 - delay))
    let count = end - cursor
    guard count > 0 else { return [] }
    var out = Array(samples.prefix(count))
    samples.removeFirst(count)
    for m in feed.gate.pending {
      let a = m.startMS * 16
      let b = min(feed.received, m.endMS * 16)
      let lo = max(cursor, a)
      let hi = min(end, b)
      if lo >= hi { continue }
      for i in lo..<hi {
        let fade = min(1, Double(min(i - a, b - 1 - i)) / 80)
        out[i - cursor] = mute ? 0 : Float(0.14 * fade * sin(2 * Double.pi * Double(i % 16) / 16))
      }
    }
    cursor = end
    feed.discardPlayed(through: cursor)
    return out
  }
}

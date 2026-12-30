import AVFoundation
import Foundation

enum Media {
  /// Decode into a mono analysis copy. The render pass reads original channels.
  static func mono16k(_ source: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: source)
    guard let mono = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
      let converter = AVAudioConverter(from: file.processingFormat, to: mono),
      let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 8192),
      let output = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: 4096)
    else {
      throw DetectorError.invalid("Could not decode that audio format.")
    }
    converter.downmix = true
    var samples = [Float]()
    var failure: Error?
    while true {
      try Task.checkCancellation()
      var error: NSError?
      let status = converter.convert(to: output, error: &error) { packets, inputStatus in
        let remaining = file.length - file.framePosition
        guard remaining > 0 else {
          inputStatus.pointee = .endOfStream
          return nil
        }
        do {
          let requested = min(packets, input.frameCapacity, AVAudioFrameCount(clamping: remaining))
          try file.read(into: input, frameCount: requested)
        } catch {
          failure = error
          inputStatus.pointee = .endOfStream
          return nil
        }
        if input.frameLength == 0 {
          inputStatus.pointee = .endOfStream
          return nil
        }
        inputStatus.pointee = .haveData
        return input
      }
      if let issue = failure { throw issue }
      if let issue = error { throw issue }
      if status == .error { throw DetectorError.invalid("Audio conversion failed.") }
      if output.frameLength > 0, let data = output.floatChannelData {
        samples.append(
          contentsOf: UnsafeBufferPointer(start: data[0], count: Int(output.frameLength)))
      }
      if status == .endOfStream { break }
    }
    guard !samples.isEmpty else { throw DetectorError.invalid("The selected audio is empty.") }
    return samples
  }

  static func peaks(_ samples: [Float], count: Int = 120) -> [Float] {
    let values = (0..<count).map { i -> Float in
      let range = (i * samples.count / count)..<((i + 1) * samples.count / count)
      return samples[range].reduce(Float(0)) { max($0, abs($1)) }
    }
    let scale = max(0.0001, values.max() ?? 0)
    return values.map { sqrt($0 / scale) }
  }

  /// Postprocess in small blocks, preserving the PCM format and channel count.
  static func render(source: URL, destination: URL, masks: [Mask], mute: Bool) throws {
    guard source.standardizedFileURL != destination.standardizedFileURL else {
      throw DetectorError.invalid("The output must be separate from the original.")
    }
    let file = try AVAudioFile(forReading: source)
    let format = file.processingFormat
    let rate = format.sampleRate
    var settings = format.settings
    settings[AVLinearPCMIsNonInterleaved] = false
    let out = try AVAudioFile(forWriting: destination, settings: settings)
    guard let block = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8192),
      let data = block.floatChannelData
    else { throw DetectorError.invalid("Cannot access PCM data.") }
    var cursor = 0
    var next = 0
    while file.framePosition < file.length {
      try Task.checkCancellation()
      try file.read(
        into: block,
        frameCount: min(
          block.frameCapacity, AVAudioFrameCount(clamping: file.length - file.framePosition)))
      if block.frameLength == 0 { break }
      let end = cursor + Int(block.frameLength)
      while next < masks.count {
        let a = Int(Double(masks[next].startMS) * rate / 1000)
        let b = Int(ceil(Double(masks[next].endMS) * rate / 1000))
        if a >= end { break }
        let lo = max(cursor, a)
        let hi = min(end, b)
        if lo < hi {
          // Replace all masked samples. Fade the tone, never the speech.
          for i in lo..<hi {
            let gain = min(1, Double(min(i - a, b - 1 - i)) / (0.005 * rate))
            let value: Float =
              mute ? 0 : Float(0.14 * gain * sin(2000 * Double.pi * Double(i) / rate))
            for channel in 0..<Int(format.channelCount) { data[channel][i - cursor] = value }
          }
        }
        if b > end { break }
        next += 1
      }
      try out.write(from: block)
      cursor = end
    }
  }
}

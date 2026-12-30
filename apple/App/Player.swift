import AVFoundation
import CoreML
import SwiftUI

struct Preview {
  let file: URL
  let peaks: [Float]
  let report: Report
  let placement: [String: Int]
}

/// A local media player. File I/O and Core ML stay off
/// the main actor. Playback starts only after the user presses Play.
actor Analysis {
  func prepare(source: URL, delay: Int, strict: Bool, cpu: Bool, mute: Bool) async throws -> Preview
  {
    guard let model = Bundle.main.url(forResource: "Redactor", withExtension: "mlmodelc"),
      let constants = Bundle.main.url(forResource: "MFCC", withExtension: "bin")
    else {
      throw DetectorError.invalid("Model resources are missing from the build.")
    }
    let detector = try Detector(modelURL: model, constantsURL: constants, cpuOnly: cpu)
    var policy = strict ? detector.quietPolicy : detector.previewPolicy
    policy.delayMS = delay
    let placement = (try? await Detector.plan(url: model, cpuOnly: cpu)) ?? [:]
    let samples = try Media.mono16k(source)
    let report = try detector.scan(samples, policy: policy)
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(
      "Cutline-\(UUID().uuidString).caf")
    do {
      try Media.render(source: source, destination: file, masks: report.masks, mute: mute)
      return Preview(file: file, peaks: Media.peaks(samples), report: report, placement: placement)
    } catch {
      try? FileManager.default.removeItem(at: file)
      throw error
    }
  }
}

@MainActor final class Player: ObservableObject {
  @Published var preview: Preview?
  @Published var isPlaying = false
  @Published var position = 0.0
  @Published var label = "Voice study 01"
  @Published var filtered = true
  @Published var processing = false
  @Published var issue: String?
  @Published var mute = false
  @Published var delay = 500
  @Published var strict = false
  @Published var cpu = false
  private var original: AVAudioPlayer?
  private var edited: AVAudioPlayer?
  private var scopedURL: URL?
  private var current: URL?
  private let analysis = Analysis()
  private var active: AVAudioPlayer? { filtered ? edited : original }
  var duration: Double { original?.duration ?? 0 }

  func demo() {
    guard let file = Bundle.main.url(forResource: "Example", withExtension: "wav")
    else {
      issue = "Bundled demo missing."
      return
    }
    load(file, demo: true)
  }

  func load(_ source: URL, demo: Bool = false) {
    guard !processing else { return }
    stop()
    scopedURL?.stopAccessingSecurityScopedResource()
    scopedURL = !demo && source.startAccessingSecurityScopedResource() ? source : nil
    current = source
    label = demo ? "Voice study 01" : source.deletingPathExtension().lastPathComponent
    position = 0
    filtered = true
    refresh()
  }

  func refresh() {
    guard let file = current, !processing else { return }
    stop()
    original = nil
    edited = nil
    if let old = preview?.file { try? FileManager.default.removeItem(at: old) }
    preview = nil
    processing = true
    issue = nil
    Task {
      defer { processing = false }
      do {
        let result = try await analysis.prepare(
          source: file, delay: delay, strict: strict, cpu: cpu, mute: mute)
        preview = result
        original = try AVAudioPlayer(contentsOf: file)
        edited = try AVAudioPlayer(contentsOf: result.file)
        seek(position)
      } catch {
        issue = error.localizedDescription
      }
    }
  }

  func stop() {
    original?.pause()
    edited?.pause()
    isPlaying = false
  }

  func seek(_ t: Double) {
    position = min(duration, max(0, t))
    active?.currentTime = position
  }

  func switchTrack() {
    let resume = isPlaying
    let time = active?.currentTime ?? position
    stop()
    filtered.toggle()
    seek(time)
    if resume { toggle() }
  }

  func toggle() {
    guard let player = active else { return }
    if isPlaying {
      stop()
      return
    }
    do {
      try AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
      try AVAudioSession.sharedInstance().setActive(true)
    } catch {
      issue = error.localizedDescription
      return
    }
    if position >= duration - 0.01 { seek(0) }
    isPlaying = player.play()
    if !isPlaying { issue = "This audio format could not be played." }
  }

  func update() {
    guard isPlaying, let player = active else { return }
    if player.isPlaying {
      position = player.currentTime
    } else {
      isPlaying = false
      seek(0)
    }
  }
}

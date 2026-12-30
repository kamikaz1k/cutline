import SwiftUI
import UniformTypeIdentifiers

private let paper = Color(red: 0.965, green: 0.952, blue: 0.913)
private let ink = Color(red: 0.072, green: 0.104, blue: 0.099)
private let accent = Color(red: 0.95, green: 0.30, blue: 0.15)
private let mint = Color(red: 0.59, green: 0.89, blue: 0.77)

@main
struct CutlineApp: App {
  var body: some Scene { WindowGroup { Studio() } }
}

private func clockLabel(_ seconds: Double) -> String {
  let t = Int(max(seconds, 0))
  return String(format: "%02d:%02d", t / 60, t % 60)
}

struct Studio: View {
  @StateObject private var player = Player()
  @State private var importing = false
  @State private var details = false
  @Environment(\.scenePhase) private var phase
  private let tick = Timer.publish(every: 0.05, on: .main, in: .common).autoconnect()

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 19) {
        HStack(spacing: 10) {
          Image(systemName: "waveform.badge.minus").font(.title).foregroundStyle(accent)
          Text("Cutline").font(
            .custom("Baskerville-SemiBoldItalic", size: 42, relativeTo: .largeTitle))
          Spacer()
          Menu {
            Button("Open audio file", systemImage: "folder") { importing = true }
            Button("Load voice study", systemImage: "waveform") { player.demo() }
          } label: {
            Label("Open", systemImage: "folder").font(.subheadline.weight(.semibold))
              .padding(.vertical, 11).padding(.horizontal, 15)
              .overlay(Capsule().stroke(ink.opacity(0.18)))
          }.disabled(player.processing)
        }
        deck
        settings
        diagnostics
        Text(
          "Both tracks may contain explicit speech. Audio stays on this device. Research preview only."
        )
        .font(.footnote).foregroundStyle(ink.opacity(0.7))
      }.padding(.horizontal, 20).padding(.vertical, 14)
    }
    .foregroundStyle(ink)
    .background(paper.ignoresSafeArea())
    .preferredColorScheme(.light)
    .tint(ink)
    .onAppear { if player.preview == nil { player.demo() } }
    .onChange(of: phase) { _, p in if p != .active { player.stop() } }
    .onReceive(tick) { _ in player.update() }
    .fileImporter(isPresented: $importing, allowedContentTypes: [.audio]) { choice in
      do { player.load(try choice.get()) } catch { player.issue = error.localizedDescription }
    }
    .alert(
      "Could not prepare audio",
      isPresented: Binding(get: { player.issue != nil }, set: { if !$0 { player.issue = nil } })
    ) {
      Button("OK") { player.issue = nil }
    } message: {
      Text(player.issue ?? "")
    }
  }

  var deck: some View {
    VStack(spacing: 16) {
      HStack {
        Text(player.label).lineLimit(1).font(.title3.weight(.semibold))
        Spacer()
        if let preview = player.preview {
          Text("\(preview.report.masks.count) CUTS").font(.caption.monospaced().weight(.semibold))
            .foregroundStyle(mint)
        }
      }
      ZStack {
        if let preview = player.preview {
          Waveform(
            preview: preview, filtered: player.filtered,
            progress: player.position / max(player.duration, 0.01)
          )
          .contentShape(Rectangle())
          .overlay {
            GeometryReader { geo in
              Color.clear.contentShape(Rectangle()).gesture(
                DragGesture(minimumDistance: 0).onChanged { value in
                  player.seek(player.duration * value.location.x / max(geo.size.width, 1))
                })
            }
          }.accessibilityLabel("Playback position")
          .accessibilityValue(clockLabel(player.position))
          .accessibilityAdjustableAction { side in
            player.seek(player.position + (side == .increment ? 1 : -1))
          }
        } else if player.processing {
          ProgressView("Analyzing on device…").tint(mint)
        } else {
          Text("Open a file to start.")
        }
      }.frame(height: 90)
      HStack {
        Text(clockLabel(player.position))
        Spacer()
        Text(clockLabel(player.duration))
      }.font(.caption.monospacedDigit()).foregroundStyle(paper.opacity(0.75))
      HStack(spacing: 16) {
        Button {
          player.toggle()
        } label: {
          Image(systemName: player.isPlaying ? "pause.fill" : "play.fill").font(.title2)
            .frame(width: 56, height: 56).foregroundStyle(ink).background(mint, in: Circle())
        }.accessibilityLabel(player.isPlaying ? "Pause" : "Play")
        HStack(spacing: 3) {
          ForEach([true, false], id: \.self) { filtered in
            Button {
              if player.filtered != filtered { player.switchTrack() }
            } label: {
              Text(filtered ? "Filtered" : "Original")
                .font(.subheadline.weight(.semibold))
                .frame(maxWidth: .infinity, minHeight: 39)
                .foregroundStyle(player.filtered == filtered ? ink : paper)
                .background(player.filtered == filtered ? paper : Color.clear, in: Capsule())
            }
          }
        }.padding(4).background(paper.opacity(0.12), in: Capsule())
      }.disabled(player.preview == nil || player.processing)
    }.padding(21).foregroundStyle(paper).background(ink, in: RoundedRectangle(cornerRadius: 22))
  }

  var settings: some View {
    VStack(alignment: .leading, spacing: 14) {
      HStack {
        Text("Playback delay").font(.headline)
        Spacer()
        Text("SIMULATED").font(.caption2.monospaced().weight(.medium)).foregroundStyle(
          ink.opacity(0.64))
      }
      Picker("Playback delay", selection: $player.delay) {
        ForEach([150, 250, 500, 750], id: \.self) { delay in Text("\(delay) ms").tag(delay) }
      }.pickerStyle(.segmented).onChange(of: player.delay) { player.refresh() }
      HStack {
        Text("Replacement").font(.headline)
        Spacer()
        Picker("Replacement", selection: $player.mute) {
          Text("Bleep").tag(false)
          Text("Mute").tag(true)
        }.pickerStyle(.segmented).frame(maxWidth: 168).onChange(of: player.mute) {
          player.refresh()
        }
      }
      Toggle("Reduce false alarms", isOn: $player.strict)
        .font(.subheadline.weight(.medium)).onChange(of: player.strict) { player.refresh() }
    }.disabled(player.processing).padding(.vertical, 2)
  }

  var diagnostics: some View {
    VStack(alignment: .leading, spacing: 13) {
      Divider()
      if let p = player.preview {
        HStack {
          Text("Core ML plan").font(.headline)
          Spacer()
          Text(
            p.placement["Neural Engine"] != nil
              ? "Neural Engine + CPU" : p.placement.isEmpty ? "Unavailable" : "CPU"
          )
          .font(.subheadline.weight(.medium))
        }
        HStack(spacing: 0) {
          metric("Updates", "\(p.report.blocks)")
          metric("P95 time", String(format: "%.2f ms", p.report.p95MS))
          metric("Triggers", "\(p.report.events.count)")
        }
        DisclosureGroup("Run details", isExpanded: $details) {
          VStack(alignment: .leading, spacing: 12) {
            Text(
              "The player scans 20 ms at a time and simulates the selected delay. Core ML lists preferred devices. Actual usage can differ."
            )
            LabeledContent("First prediction", value: "\(p.report.firstResultMS) ms")
            LabeledContent("Slowest update", value: String(format: "%.2f ms", p.report.maxMS))
            LabeledContent("Updates over 10 ms", value: "\(p.report.overReserve)")
            ForEach(p.placement.keys.sorted(), id: \.self) { key in
              Text("\(key) · \(p.placement[key] ?? 0) operations")
            }
            Toggle("CPU only", isOn: $player.cpu).onChange(of: player.cpu) { player.refresh() }
            ForEach(p.report.masks.indices, id: \.self) { i in
              let mask = p.report.masks[i]
              Button {
                player.seek(Double(mask.startMS) / 1000 - 0.4)
              } label: {
                HStack {
                  Image(systemName: "forward.end.fill").foregroundStyle(accent)
                  Text("Cut \(i+1)")
                  Spacer()
                  Text(
                    String(
                      format: "%.2f – %.2f s", Double(mask.startMS) / 1000,
                      Double(mask.endMS) / 1000)
                  ).monospacedDigit()
                }
              }
            }
          }.padding(.top, 8)
        }.font(.subheadline)
      }
    }
  }

  func metric(_ name: String, _ value: String) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(name).font(.caption).foregroundStyle(ink.opacity(0.72))
      Text(value).font(.system(.title3, design: .rounded).weight(.semibold)).monospacedDigit()
    }.frame(maxWidth: .infinity, alignment: .leading)
  }
}

private struct Waveform: View {
  let preview: Preview
  let filtered: Bool
  let progress: Double
  var body: some View {
    Canvas { context, size in
      let duration = Double(max(1, preview.report.durationMS))
      for mark in preview.report.masks where filtered {
        let x = Double(mark.startMS) / duration * size.width
        let width = Double(mark.endMS - mark.startMS) / duration * size.width
        context.fill(
          Path(CGRect(x: x, y: 0, width: width, height: size.height)),
          with: .color(accent.opacity(0.2)))
      }
      let width = size.width / CGFloat(preview.peaks.count)
      for (i, v) in preview.peaks.enumerated() {
        let h = max(CGFloat(2), CGFloat(v) * size.height * 0.93)
        let x = CGFloat(i) * width
        let time = Int(duration * (x + width / 2) / size.width)
        let cut =
          filtered && preview.report.masks.contains { $0.startMS <= time && time < $0.endMS }
        let color = cut ? accent : x / size.width < progress ? mint : paper.opacity(0.71)
        let bar = CGRect(x: x, y: (size.height - h) / 2, width: max(1, width * 0.65), height: h)
        context.fill(Path(roundedRect: bar, cornerRadius: 1), with: .color(color))
      }
      let cursor = CGRect(x: progress * size.width, y: 0, width: 2, height: size.height)
      context.fill(Path(cursor), with: .color(.white))
    }
  }
}

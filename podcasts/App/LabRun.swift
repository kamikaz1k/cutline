import SwiftUI

@MainActor final class LabRun:ObservableObject {
    @Published private(set) var running = false
    @Published private(set) var apple = 0
    @Published private(set) var nemo = 0
    @Published private(set) var duration = 0
    @Published private(set) var status = ""
    @Published var problem:String?
    private var current:Task<Void,Never>?
    private var active:UUID?
    private var oldIdleSetting = false

    func start(inspectSpeech:Bool = true,_ input:@escaping () async throws -> LabInput, completion:@escaping (LabSession)->Void) {
        guard !running else { return }
        let id = UUID()
        active = id
        running = true
        apple = 0
        nemo = 0
        duration = 0
        problem = nil
        status = "Preparing audio…"
        oldIdleSetting = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        current = Task { [weak self] in
            guard let self else { return }
            defer { if active == id { finish() } }
            do {
                let samples = try await input()
                try Task.checkCancellation()
                duration = samples.pcm.count/16+3000
                status = "Preparing both models…"
                let result = try await PhoneComparison.run(samples,inspectSpeech:inspectSpeech) { [weak self] engine,done,goal in
                    Task { @MainActor in
                        guard let self,self.active == id else { return }
                        self.status = "Listening at 1×"
                        if engine == .apple { self.apple = done } else { self.nemo = done }
                    }
                }
                try Task.checkCancellation()
                if active == id { completion(result) }
            } catch {
                if active == id && !Task.isCancelled { problem = error.localizedDescription }
            }
        }
    }

    func cancel(interrupted:Bool = false) {
        guard running else { return }
        current?.cancel()
        if interrupted { problem = "Test stopped when the app left the foreground. Keep Cutline open during a timed test." }
        finish()
    }

    private func finish() {
        UIApplication.shared.isIdleTimerDisabled = oldIdleSetting
        active = nil
        running = false
        current = nil
    }
}

struct LabRunProgress:View {
    @ObservedObject var run:LabRun
    var body:some View {
        VStack(alignment:.leading,spacing:22) {
            HStack(alignment:.firstTextBaseline) {
                Text(run.status).font(.system(.title3,design:.rounded,weight:.bold))
                Spacer()
                if run.duration > 0 {
                    let fraction = min(1,Double(min(run.apple,run.nemo))/Double(run.duration))
                    Text(fraction,format:.percent.precision(.fractionLength(0))).font(.headline.monospacedDigit())
                }
            }
            if run.duration > 0 {
                line("Nemotron",run.nemo)
                line("Apple Speech",run.apple)
                Text("Both models are running on this iPhone. Keep Cutline open while the audio is analyzed. The same run will cover all four delays.")
                    .font(.footnote).foregroundStyle(.white.opacity(0.8)).lineSpacing(3)
            } else { ProgressView().tint(Theme.lime) }
            Button("Cancel test") { run.cancel() }.buttonStyle(Primary(light:true))
        }.padding(21).foregroundStyle(.white).background(Theme.dark,in:.rect(cornerRadius:22))
    }
    private func line(_ title:String,_ done:Int) -> some View {
        VStack(spacing:7) {
            HStack {
                Text(title).font(.subheadline.weight(.semibold))
                Spacer()
                Text(ClockText.time(Double(min(run.duration,done))/1000)+" / "+ClockText.time(Double(run.duration)/1000))
                    .font(.caption.monospacedDigit())
            }
            ProgressView(value:min(1,Double(done)/Double(max(1,run.duration)))).tint(Theme.lime)
        }
    }
}

import Foundation

@main struct PairedEpisodeCheck {
    static func main() async {
        do {
            let url = URL(string:CommandLine.arguments[2])!
            let input = try await LabInput.episode(url,start:40,title:"Loopback")
            guard input.pcm.count == 480_000, input.source == "0:40 · Loopback", !input.labeled else {
                throw PodError.invalid("Incorrect passage or labels.")
            }
            print("Loaded 30 seconds at 0:40",PairedPCM.digest(input.pcm))
            fflush(stdout)
            let session = try await PhoneComparison.run(input) { engine,done,goal in
                if done%10000<80 { print(engine.rawValue,done,"of",goal); fflush(stdout) }
            }
            precondition(!session.labeled && session.local && session.record.words.isEmpty)
            precondition(LabArchive.save(session) == nil)
            precondition(session.pcm == input.pcm)
            for engine in LabEngine.allCases {
                let trace = session.record.trace(engine)
                print(engine.rawValue,"elapsed ms",trace.elapsedMS,"alerts",trace.alerts.count)
                precondition(!trace.alerts.isEmpty)
                for budget in LabPolicy.budgets {
                    let result = session.result(engine,budget)
                    precondition(result.details.isEmpty && result.controlClips == 0 && result.totalMS > 0)
                    let masked = LabPolicy.render(session.pcm[...],cuts:result.cuts,sound:.mute)
                    precondition(masked.count == session.pcm.count && masked != session.pcm)
                }
            }
            print("Verified both ungraded detectors and all four edit budgets.")
        } catch { print("Episode comparison failed",error); exit(1) }
    }
}

import Foundation

// One explicitly requested paired diagnostic. No stored recording, word marks,
// user episodes or transcripts in the result. The two input digests must agree.
enum DeviceCheck {
    private struct Report:Encodable {
        let pcmSha256:String
        let system:String
        let nemotron,apple:SpeechTrace
        let removedMS:[String:[Int]]
    }

    private static func url(_ id:UUID) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("CutlinePair-\(id.uuidString).json")
    }

    static func write(_ session:LabSession,id:UUID) {
        guard session.local, session.labeled, ["Podcast mix","Test clips"].contains(session.source) else { return }
        var totals = [String:[Int]]()
        for engine in LabEngine.allCases {
            totals[engine == .nemotron ? "nemotron":"apple"] = LabPolicy.budgets.map {
                session.result(engine,$0).totalMS
            }
        }
        let data = session.record
        let report = Report(pcmSha256:data.pcmSha256,system:ProcessInfo.processInfo.operatingSystemVersionString,
                            nemotron:data.nemotron,apple:data.apple,removedMS:totals)
        do { try JSONEncoder().encode(report).write(to:url(id),options:.atomic) }
        catch { Self.error(error.localizedDescription,id:id) }
    }

    static func error(_ message:String,id:UUID) {
        try? JSONEncoder().encode(["error":message]).write(to:url(id),options:.atomic)
    }
}

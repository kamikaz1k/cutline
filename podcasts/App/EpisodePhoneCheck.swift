import Foundation
import UIKit

// Development launch argument only. Use a separate silent player and a throwaway
// library so checking the installed binary never changes listening preferences.
@MainActor enum EpisodePhoneCheck {
    struct Mark:Encodable {
        let action:String
        let detector:String
        let lookaheadMS:Int
        let position:Double
        let seconds:Double
    }
    struct Report:Encodable {
        let version:String
        var streams = [String:FullEpisodeCheck.Result]()
        var transport = [Mark]()
        var error:String?
    }

    static func run(_ id:UUID) async {
        let idle = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = idle }
        let root = FileManager.default.temporaryDirectory
        let file = root.appendingPathComponent("CutlinePlayer-\(id.uuidString).json")
        let temp = root.appendingPathComponent("Shelf-\(id.uuidString).json")
        var report = Report(version:Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "")
        defer {
            try? FileManager.default.removeItem(at:temp)
            try? JSONEncoder().encode(report).write(to:file,options:.atomic)
        }
        do {
            let url = QueueItem.podcastMix.mediaURL
            guard let study = DetectorStudy.shared,study.rows.map(\.best) == [156,602,741] else {
                throw PodError.invalid("The detector guide is missing.")
            }
            let lab = try await LabSession.load(mix:true)
            guard lab.tuned.count == 3,lab.tuned[500]?.cuts.count == 4 else {
                throw PodError.invalid("The tuned lab replay is missing.")
            }
            for delay in EpisodeLookahead.tuned {
                report.streams["tuned-\(delay.rawValue)"] = try await FullEpisodeCheck.measure(url,changes:[(0,.rapid,delay)])
            }
            report.streams["staged-500"] = try await FullEpisodeCheck.measure(url,changes:[(0,.nemotron,.ms500)])
            report.streams["switches"] = try await FullEpisodeCheck.measure(url)
            report.streams["apple"] = try await FullEpisodeCheck.measure(url,changes:[(0,.speech,.twoSeconds)])
            report.streams["nemotron"] = try await FullEpisodeCheck.measure(url,changes:[(0,.nemotron,.twoSeconds)])
            let player = Playback(library:Library(file:temp),silentCheck:true)
            defer { player.stop() }
            try await transport(player) { report.transport.append($0) }
        } catch { report.error = error.localizedDescription }
    }

    private static func transport(_ audio:Playback,save:(Mark)->Void) async throws {
        func verify(_ condition:Bool,_ text:String) throws {
            guard condition else { throw PodError.invalid(text) }
        }
        func observe(_ action:String,_ expected:FilterEngine,_ budget:EpisodeLookahead,
                     from lower:Double,until target:Double = 0) async throws {
            let start = ProcessInfo.processInfo.systemUptime
            var previous = lower
            while true {
                try Task.checkCancellation()
                if let issue = audio.issue { throw PodError.invalid(issue) }
                try verify(audio.position + 0.002 >= previous,"The playhead went backwards during \(action).")
                previous = audio.position
                let dt = ProcessInfo.processInfo.systemUptime - start
                if let actual = audio.applied,audio.playing,!audio.switching,
                   actual.engine == expected,actual.lookahead == budget,audio.position >= target {
                    save(Mark(action:action,detector:actual.engine.rawValue,lookaheadMS:actual.lookahead.rawValue,
                              position:audio.position,seconds:dt))
                    return
                }
                try verify(dt < 14,"Timed out during \(action).")
                try await Task.sleep(for:.milliseconds(55))
            }
        }

        await audio.refreshSpeech()
        try verify(audio.speechReady == true,"Apple Speech isn’t ready.")
        try verify(audio.mode == .bleep,"Filtering was off on a fresh launch.")
        audio.start(.podcastMix,at:8)
        try await observe("start",.nemotron,.ms500,from:8,until:8.6)
        audio.choose(.speech)
        try await observe("apple long",.speech,.twoSeconds,from:audio.position)
        audio.choose(.nemotron)
        try await observe("live detector",.nemotron,.ms500,from:audio.position)
        audio.choose(.rapid)
        try verify(audio.availableLookaheads == [.ms100,.ms250,.ms500],"Invalid tuned choices.")
        try await observe("tuned detector",.rapid,.ms250,from:audio.position)
        audio.choose(.nemotron)
        try verify(audio.lookahead == .ms500,"Lost Nemotron’s lookahead.")
        try await observe("restore detector lookahead",.nemotron,.ms500,from:audio.position)
        audio.setDetector(.rapid,lookahead:.ms100)
        try await observe("tuned fast",.rapid,.ms100,from:audio.position)
        audio.setLookahead(.ms500)
        try await observe("tuned long",.rapid,.ms500,from:audio.position)
        audio.setBackground(true)
        try await observe("tuned background",.speech,.twoSeconds,from:audio.position)
        audio.setBackground(false)
        try await observe("tuned restore",.rapid,.ms500,from:audio.position)
        audio.setDetector(.nemotron,lookahead:.ms250)
        try await observe("live lookahead",.nemotron,.ms250,from:audio.position)
        audio.pause()
        let paused = audio.position
        audio.choose(.speech)
        audio.setLookahead(.ms100)
        try verify(!audio.engaged && audio.position == paused,"Settings resumed or moved a paused episode.")
        audio.changeSpeed(1.25)
        audio.resume()
        try await observe("paused change",.speech,.ms100,from:paused,until:paused+0.4)
        audio.seek(32.75)
        try await observe("seek",.speech,.ms100,from:32.75,until:33.1)
        audio.choose(.nemotron)
        audio.setLookahead(.threeSeconds)
        audio.setLookahead(.ms500)
        try await observe("rapid changes",.nemotron,.ms500,from:audio.position)
        audio.setBackground(true)
        try await observe("background policy",.speech,.ms100,from:audio.position)
        audio.setBackground(false)
        try await observe("restore policy",.nemotron,.ms500,from:audio.position)
        try verify(audio.speed == 1.25,"Playback speed changed during a switch.")
        audio.seek(49.85)
        try await observe("end seek",.nemotron,.ms500,from:49.85)
        audio.choose(.speech)
        try await observe("end change",.speech,.ms100,from:audio.position)
        let deadline = ProcessInfo.processInfo.systemUptime+8
        while audio.engaged && ProcessInfo.processInfo.systemUptime < deadline {
            try await Task.sleep(for:.milliseconds(100))
        }
        try verify(!audio.engaged && abs(audio.position-50.97)<0.002,"Changed duration or premature EOF.")
        save(Mark(action:"finished",detector:"Apple Speech",lookaheadMS:audio.lookahead.rawValue,position:audio.position,seconds:0))
    }
}

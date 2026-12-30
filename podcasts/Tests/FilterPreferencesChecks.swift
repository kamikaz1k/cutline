import Foundation

@main struct FilterPreferencesChecks {
    static func main() {
        let name = "CutlineFilterChecks.\(UUID().uuidString)"
        let prefs = UserDefaults(suiteName:name)!
        defer { prefs.removePersistentDomain(forName:name) }

        func read(nemotron:Bool = true,tuned:Bool = true) -> EpisodeFilter {
            EpisodeFilter.restored(from:prefs,nemotron:nemotron,tuned:tuned)
        }
        let expected = EpisodeFilter(engine:.nemotron,lookahead:.ms500,mode:.bleep)
        precondition(read() == expected)
        precondition(EpisodeFilter.restored(from:nil,nemotron:true,tuned:true) == expected)
        precondition(read(nemotron:false,tuned:false) == EpisodeFilter(engine:.speech,lookahead:.twoSeconds,mode:.bleep))
        var fresh = DetectorLookaheads(from:nil)
        precondition(fresh[.nemotron] == .ms500 && fresh[.rapid] == .ms250)
        precondition(fresh[.speech] == .twoSeconds && fresh[.compact] == .twoSeconds)
        fresh.select(.speech,lookahead:.ms100,in:nil)
        precondition(fresh[.speech] == .ms100 && fresh[.compact] == .twoSeconds && fresh[.nemotron] == .ms500)
        fresh.select(.rapid,lookahead:.threeSeconds,in:nil)
        precondition(fresh[.rapid] == .ms250)

        prefs.set(true,forKey:"podcast.compact")
        precondition(read().engine == .compact)
        precondition(EpisodeFilter.restored(from:prefs,nemotron:true,tuned:true,compact:false) == expected)
        let phone = DetectorAvailability(nemotron:true,tuned:true,speech:false,compact:false)
        precondition(phone.engines == [.nemotron,.rapid])
        precondition(phone.resolve(.speech,backgrounded:false) == .nemotron)
        precondition(phone.resolve(.compact,backgrounded:false) == .nemotron)
        precondition(phone.resolve(.rapid,backgrounded:false) == .rapid)
        precondition(phone.resolve(.rapid,backgrounded:true) == nil)
        precondition(phone.resolve(.nemotron,backgrounded:true) == nil)
        let installed = DetectorAvailability(nemotron:true,tuned:true,speech:true,compact:false)
        precondition(installed.resolve(.nemotron,backgrounded:true) == .speech)
        precondition(installed.resolve(.speech,backgrounded:false) == .speech)
        let research = DetectorAvailability(nemotron:true,tuned:true,speech:false,compact:true)
        precondition(research.resolve(.rapid,backgrounded:true) == .compact)
        precondition(research.resolve(.speech,backgrounded:false) == .compact)
        let unavailable = DetectorAvailability(nemotron:false,tuned:false,speech:false,compact:false)
        precondition(unavailable.resolve(.speech,backgrounded:false) == nil)
        precondition(unavailable.engines.isEmpty)
        prefs.set(false,forKey:"podcast.compact")
        precondition(read().engine == .speech)
        prefs.set("Nemotron",forKey:"podcast.detector")
        prefs.set(2000,forKey:"podcast.lookaheadMS")
        prefs.set("Mute",forKey:"podcast.sound")
        precondition(read() == EpisodeFilter(engine:.nemotron,lookahead:.twoSeconds,mode:.mute))
        prefs.set("Tuned 20 ms",forKey:"podcast.detector")
        precondition(read().engine == .rapid && read().lookahead == .ms250)
        precondition(read(tuned:false).engine == .speech)
        prefs.set(250,forKey:"podcast.lookaheadMS")
        prefs.set("Original",forKey:"podcast.sound")
        precondition(read() == EpisodeFilter(engine:.rapid,lookahead:.ms250,mode:.original))
        prefs.removeObject(forKey:"podcast.compact")
        prefs.set("unknown",forKey:"podcast.detector")
        prefs.set(-1,forKey:"podcast.lookaheadMS")
        prefs.set("unknown",forKey:"podcast.sound")
        precondition(read() == expected)
        prefs.set("Nemotron",forKey:"podcast.detector")
        prefs.set(100,forKey:"podcast.lookaheadMS")
        precondition(read(nemotron:false).lookahead == .twoSeconds)
        var times = DetectorLookaheads(from:prefs)
        precondition(times[.nemotron] == .ms100 && times[.speech] == .twoSeconds)
        times.select(.speech,lookahead:.threeSeconds,in:prefs)
        precondition(read().lookahead == .threeSeconds && read().engine == .speech)
        times.select(.rapid,lookahead:.ms500,in:prefs)
        let restored = DetectorLookaheads(from:prefs)
        precondition(restored[.nemotron] == .ms100 && restored[.speech] == .threeSeconds)
        precondition(restored[.rapid] == .ms500 && restored[.compact] == .twoSeconds)
        precondition(read().engine == .rapid && read().lookahead == .ms500)
        precondition(read(tuned:false).lookahead == .threeSeconds)
        times.select(.speech,lookahead:FilterEngine.speech.recommendedLookahead,in:prefs)
        precondition(read().lookahead == .twoSeconds)
        precondition(DetectorLookaheads(from:prefs)[.rapid] == .ms500)
        print("Podcast filter preferences passed (defaults, migration, model changes, reset, missing weights, invalid).")
        for value in EpisodeLookahead.allCases {
            let ms = value.rawValue
            precondition(WordCheck.cadence(for:ms) <= ms)
            precondition(WordCheck(lookaheadMS:ms,checkedMS:1950).needMS == 1950+ms)
        }
        let tokens = [TimedWord(token:"class",startMS:0,endMS:200),
                      TimedWord(token:"ass",startMS:520,endMS:640),
                      TimedWord(token:"hole",startMS:690,endMS:850),
                      TimedWord(token:"damnation",startMS:900,endMS:1180)]
        let found = TimedWord.matches(in:tokens)
        precondition(found.map(\.token) == ["asshole"])
        precondition(TimedWord.edits(for:tokens,durationMS:1000) == [Mask(startMS:200,endMS:1000)])
        print("Player window limits, split words and exact matches passed.")
    }
}

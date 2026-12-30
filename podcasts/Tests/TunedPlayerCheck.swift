import Foundation

@main struct TunedPlayerCheck {
    static func main() async throws {
        let url = URL(fileURLWithPath:CommandLine.arguments[1])
        let output = URL(fileURLWithPath:"artifacts/podcasts/checks/tuned-player.json")
        var streams = [String:FullEpisodeCheck.Result]()
        for limit in EpisodeLookahead.tuned {
            let result = try await FullEpisodeCheck.measure(url,changes:[(0,.rapid,limit)])
            streams[limit.title] = result
            print(limit.title,result.frames,result.seconds/result.elapsed,result.replacements)
            fflush(stdout)
        }
        let changes:[(Double,FilterEngine,EpisodeLookahead)] = [
            (0,.nemotron,.ms500),(3,.rapid,.ms100),(7,.rapid,.ms250),
            (10,.rapid,.ms500),(13,.nemotron,.ms500)]
        let result = try await FullEpisodeCheck.measure(url,from:33.125,changes:changes)
        streams["switch"] = result
        try JSONEncoder().encode(streams).write(to:output,options:.atomic)
        print("Switched and sought",result.frames,result.peakBlocks,result.segments.count)
    }
}

import Foundation

@main struct FullPlayerCheck {
    static func main() async {
        do {
            let args = CommandLine.arguments
            let file = URL(fileURLWithPath:args[1])
            if args[2] == "--tiny-seek" {
                // Seek positions are supplied by the test driver. The player
                // only receives a start time and the normal playback request.
                var results = [FullEpisodeCheck.Result]()
                for value in args.dropFirst(3) {
                    guard let offset = Double(value),offset.isFinite,offset >= 0 else {
                        throw PodError.invalid("Invalid seek request.")
                    }
                    results.append(try await FullEpisodeCheck.measure(file,from:offset,
                                   changes:[(0,.tiny,.threeSeconds)],stopAfter:1.6))
                }
                print(String(decoding:try JSONEncoder().encode(results),as:UTF8.self))
                return
            }
            if let url = URL(string:args[2]),url.host == "127.0.0.1" {
                try await remote(file,url:url,seconds:Double(args[3])!,tiny:args.contains("--tinyasr"))
                return
            }
            var changes = FullEpisodeCheck.switches
            if args[2] != "switch" {
                guard let engine = FilterEngine(rawValue:args[2]),
                      let ms = Int(args[3]),let budget = EpisodeLookahead(rawValue:ms) else {
                    throw PodError.invalid("Invalid detector or budget.")
                }
                changes = [(0,engine,budget)]
            }
            let stop = args.count > 4 ? Double(args[4]):nil
            let result = try await FullEpisodeCheck.measure(file,changes:changes,stopAfter:stop)
            let data = try JSONEncoder().encode(result)
            print(String(decoding:data,as:UTF8.self))
        } catch { print("ERROR",error); exit(1) }
    }

    // A loopback publisher supplies real byte ranges. Compare the output to a
    // separate local decoder, including after every handoff and near EOF.
    static func remote(_ file:URL,url:URL,seconds:Double,tiny:Bool = false) async throws {
        let clock = ContinuousClock.now
        let local = try EpisodeSource(url:file,backing:nil,from:0,estimate:seconds)
        let player = EpisodeWorker(url:url,from:0,estimate:seconds)
        let rate = local.clock.rate
        var frame = 0, changes = 0, lateCuts = 0, unmasked = 0
        var schedule:[(Double,FilterEngine,EpisodeLookahead)] = [
            (0,.speech,.twoSeconds),(12,.nemotron,.ms500),(31,.nemotron,.threeSeconds),
            (39,.speech,.ms250),(45,.speech,.threeSeconds)
        ]
        if seconds > 360 {
            schedule.append((seconds*0.34,.nemotron,.ms500))
            schedule.append((seconds*0.75,.speech,.twoSeconds))
        }
        schedule.append((seconds-14,.nemotron,.twoSeconds))
        if tiny {
            // Switch at awkward edges and again just before the final word.
            schedule = [(0,.tiny,.threeSeconds),(12.3,.tiny,.twoSeconds),
                        (31.15,.tiny,.threeSeconds),(47.8,.tiny,.twoSeconds),
                        (seconds/2,.tiny,.threeSeconds),(seconds-12,.tiny,.twoSeconds),
                        (seconds-3,.tiny,.threeSeconds)]
        }
        while true {
            let time = Double(frame)/Double(rate)
            if changes < schedule.count,time >= schedule[changes].0 { changes += 1 }
            let (_,engine,lookahead) = schedule[changes-1]
            let filter = EpisodeFilter(engine:engine,lookahead:lookahead,mode:.mute)
            let output = try await player.next(filter,from:frame)
            let expected = try local.read()
            guard output.clock.rate == 48000,output.firstFrame == frame,expected.count == output.samples.count,
                  await player.cachedBlocks <= EpisodeSource.cacheBlocks,
                  let stats = player.remote?.transferStats,stats.cachedPages <= 8 else {
                throw PodError.invalid("Stream continuity, memory or channel check failed.")
            }
            if frame == 0 && stats.bytes > 4*384*1024 { throw PodError.invalid("Excessive startup transfer.") }
            var edited = [Bool](repeating:false,count:output.frames)
            for span in output.replaced {
                for pos in span { edited[pos-frame] = true }
            }
            for j in 0..<output.frames {
                if !edited[j] { unmasked += 1 }
                for ch in 0...1 {
                    let v:Float = edited[j] ? 0:expected[2*j+ch]
                    if output.samples[2*j+ch] != v { throw PodError.invalid("Unexpected stereo sample.") }
                }
            }
            lateCuts += output.editStarts.filter { $0 > 30*rate }.count
            frame = output.endFrame
            if output.final { break }
            if time.truncatingRemainder(dividingBy:120) < 0.01 {
                print(url.pathExtension,"checked",Int(time),"of",Int(seconds),"seconds")
                fflush(stdout)
            }
        }
        guard try local.read().isEmpty,abs(Double(frame)/Double(rate) - seconds) < 0.25,
              unmasked > frame/2,changes == schedule.count,lateCuts > 0 else {
            throw PodError.invalid("Missing end, handoff, or late edit.")
        }
        print(url.pathExtension,"OK",frame,"frames,",changes-1,"switches,",lateCuts,"cuts after 30s in",clock.duration(to:.now))
    }
}

import Foundation

// Explicit, silent device test. No user episode, player state, transcripts,
// answer key, microphone or network are needed for this diagnostic.
enum FullEpisodeCheck {
    struct Segment:Codable {
        let engine:String
        let lookaheadMS,firstFrame:Int
        var frames = 0
        var seconds = 0.0
        var startup = 0.0
        var elapsed = 0.0
    }

    struct Result:Codable {
        let rate,frames,peakBlocks:Int
        let seconds,elapsed:Double
        let segments:[Segment]
        let replacements:[[Int]]
    }

    static let switches:[(Double,FilterEngine,EpisodeLookahead)] = [
        (0,.speech,.twoSeconds),(4,.nemotron,.ms100),(8,.speech,.ms250),
        (12,.nemotron,.ms500),(18,.speech,.threeSeconds),(24,.nemotron,.threeSeconds),
        (32,.speech,.ms100),(37,.nemotron,.ms250),(42,.speech,.ms500),(47,.nemotron,.twoSeconds)
    ]

    static func measure(_ url:URL, from:Double = 0,
                        changes:[(Double,FilterEngine,EpisodeLookahead)] = switches,
                        stopAfter:Double? = nil,inspect:((SpeechWindow)->Void)? = nil,
                        progress:((Int)->Void)? = nil) async throws -> Result {
        guard url.isFileURL,!changes.isEmpty else { throw PodError.invalid("Missing test audio.") }
        let worker = EpisodeWorker(url:url,from:from,estimate:0)
        let original = try EpisodeSource(url:url,backing:nil,from:from,estimate:0)
        let rate = original.clock.rate
        while original.framesRead + original.clock.framesPerBlock <= original.startFrame {
            guard try !original.read().isEmpty else { throw PodError.invalid("Bad reference seek.") }
        }
        var segments = [Segment](), ranges = [Range<Int>]()
        var index = -1, frames = 0, peak = 0
        let clock = { ProcessInfo.processInfo.systemUptime }
        let start = clock()
        var began = start
        while true {
            let seconds = Double(frames)/Double(rate)
            if index+1 < changes.count && seconds >= changes[index+1].0 {
                index += 1
                segments.append(Segment(engine:changes[index].1.rawValue,
                                        lookaheadMS:changes[index].2.rawValue,firstFrame:frames))
                began = clock()
            }
            guard index >= 0 else { throw PodError.invalid("Missing first detector.") }
            let filter = EpisodeFilter(engine:changes[index].1,lookahead:changes[index].2,mode:.mute)
            let block = try await worker.next(filter,from:frames,inspectSpeech:inspect != nil)
            if let inspect { block.speechWindows.forEach(inspect) }
            else if !block.speechWindows.isEmpty { throw PodError.invalid("Unexpected transcript.") }
            if segments[index].frames == 0 { segments[index].startup = clock()-began }
            peak = max(peak,await worker.cachedBlocks)
            guard block.firstFrame == frames,block.frames > 0,block.clock.rate == rate,
                  block.readThrough >= block.endFrame,peak <= EpisodeSource.cacheBlocks else {
                throw PodError.invalid("Playback clock or memory check failed.")
            }
            let expected = try original.decoded(at:(frames+original.startFrame)/original.clock.framesPerBlock*original.clock.framesPerBlock)
            let skip = (frames+original.startFrame)%original.clock.framesPerBlock
            guard (skip+block.frames)*2 == expected.data.count else { throw PodError.invalid("A block changed duration.") }
            let output = try block.pcm()
            guard let channels = output.floatChannelData else { throw PodError.invalid("No stereo output.") }
            var muted = [Bool](repeating:false,count:block.frames)
            for span in block.replaced {
                guard span.lowerBound >= frames,span.upperBound <= block.endFrame else {
                    throw PodError.invalid("Edit outside the returned audio.")
                }
                for i in span { muted[i-frames] = true }
                if let last = ranges.last,span.lowerBound == last.upperBound {
                    ranges[ranges.count-1] = last.lowerBound..<span.upperBound
                } else { ranges.append(span) }
            }
            for i in 0..<block.frames {
                for ch in 0..<2 {
                    let sample:Float = muted[i] ? 0:expected.data[(skip+i)*2+ch]
                    guard sample == channels[ch][i] else { throw PodError.invalid("Unexpected stereo sample.") }
                }
            }
            if block.endFrame/(30*rate) > frames/(30*rate) { progress?(block.endFrame/rate) }
            frames = block.endFrame
            segments[index].frames += block.frames
            segments[index].seconds = Double(segments[index].frames)/Double(rate)
            segments[index].elapsed = clock()-began
            if block.final {
                guard try original.read().isEmpty else { throw PodError.invalid("Premature end of episode.") }
                break
            }
            if let stopAfter, Double(frames)/Double(rate) >= stopAfter { break }
        }
        let ms = rate/1000
        return Result(rate:rate,frames:frames,peakBlocks:peak,seconds:Double(frames)/Double(rate),
                      elapsed:clock()-start,segments:segments,
                      replacements:ranges.map { [$0.lowerBound/ms,$0.upperBound/ms] })
    }
}

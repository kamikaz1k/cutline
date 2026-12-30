import Foundation

// Opt-in development check invoked by the installer. Only the two bundled WAV
// files can be measured. It runs silently and does not inspect the user's library.
// This report contains predicted intervals, never a transcript or reference labels.
enum ListeningCheck {
    struct Result: Encodable {
        let engine: String
        let seconds: Double
        let firstBlock: Double
        let elapsed: Double
        let replacementMS: [[Int]]
        let peakBlocks: Int
    }

    static func runIfRequested() async {
        let args = ProcessInfo.processInfo.arguments
        guard let index = args.firstIndex(of:"-checkCutlineMix"), index+1 < args.count,
              let id = UUID(uuidString:args[index+1]) else { return }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("Cutline-\(id.uuidString).json")
        do {
            let detector = await FilterEngine.available(preferCompact:false)
            var reports = [String:Result]()
            for (name,item) in [("PodcastMix",QueueItem.podcastMix),("Example",QueueItem.example)] {
                guard item.mediaURL.isFileURL else { throw PodError.invalid("Missing test audio.") }
                reports[name] = try await measure(item.mediaURL,engine:detector)
            }
            let encoded = try JSONEncoder().encode(reports)
            try encoded.write(to:file,options:.atomic)
        } catch {
            try? JSONEncoder().encode(["error":error.localizedDescription]).write(to:file,options:.atomic)
        }
    }

    private static func measure(_ url:URL,engine:FilterEngine) async throws -> Result {
        let start = ProcessInfo.processInfo.systemUptime
        let source = try EpisodeSource(url:url,backing:nil,from:0,estimate:0)
        let models = engine == .compact ? try SpeechModels():nil
        let stream = try EpisodeStream(source:source,models:models,mode:.mute,cancelled:{Task.isCancelled})
        var frames = 0, masks = [Range<Int>](), first = 0.0, done = false
        while let block = try await stream.next() {
            try Task.checkCancellation()
            if frames == 0 { first = ProcessInfo.processInfo.systemUptime-start }
            guard !done, frames == block.firstFrame else { throw PodError.invalid("Discontinuous output.") }
            let pcm = try block.pcm()
            for range in block.replaced {
                for i in range {
                    guard let channels = pcm.floatChannelData,
                          channels[0][i-frames] == 0, channels[1][i-frames] == 0 else {
                        throw PodError.invalid("Unexpected audio inside mute.")
                    }
                }
                if let last = masks.last, range.lowerBound == last.upperBound {
                    masks[masks.count-1] = last.lowerBound..<range.upperBound
                } else { masks.append(range) }
            }
            frames = block.endFrame
            done = block.final
        }
        guard done else { throw PodError.invalid("Incomplete audio.") }
        let perMS = source.clock.framesPerMS
        return Result(engine:engine.rawValue,seconds:Double(frames)/Double(source.clock.rate),
                      firstBlock:first,elapsed:ProcessInfo.processInfo.systemUptime-start,
                      replacementMS:masks.map { [$0.lowerBound/perMS,$0.upperBound/perMS] },
                      peakBlocks:stream.highWater)
    }
}

import AVFoundation
import Foundation

// Exercise the same decoder, feature extractor, edit rules, stereo replacement
// and AVAudioPCMBuffer conversion used by the iPhone. Labels are read only after
// draining a stream. They never drive playback.
@main struct EpisodeCheck {
    struct Segment: Decodable {
        let events:[Target]
        let start:Double
        let end:Double?
        struct Target: Decodable { let start:Double; let end:Double; let word:String }
    }
    static let output = URL(fileURLWithPath:"artifacts/podcasts",isDirectory:true)
    static func expect(_ condition:Bool,_ reason:String) throws {
        if !condition { throw PodError.invalid(reason) }
    }

    static func main() async {
        do {
            let compact = try SpeechModels(resources:output.appendingPathComponent("checks/analysis"))
            let engine = await FilterEngine.available(preferCompact:false)
            print("Default",engine.rawValue)
            let models:SpeechModels? = engine == .speech ? nil:compact
            if CommandLine.arguments.dropFirst().first == "--measure" {
                let file = URL(fileURLWithPath:CommandLine.arguments[2])
                let destination = URL(fileURLWithPath:CommandLine.arguments[3])
                let selected = CommandLine.arguments[4]
                if selected == "speech" && engine != .speech {
                    throw PodError.invalid("Install Apple’s offline English model before the speech benchmark.")
                }
                try await measure(file,destination,selected == "compact" ? compact:nil)
                return
            }
            if CommandLine.arguments.count > 1 {
                let url = URL(string:CommandLine.arguments[1])!
                try await checkRemote(models,url,Double(CommandLine.arguments[2])!)
                return
            }
            for name in ["PodcastMix","Example"] {
                try await checkLocal(models,name)
                if engine == .speech { try await checkLocal(compact,name) }
            }
            print("Continuous playback checks passed.")
        } catch { print("ERROR",error); exit(1) }
    }

    // Receives only an audio file. A separate evaluator reads the answer key
    // after this process exits. Keep one continuous clock and bounded buffers.
    static func measure(_ file:URL,_ destination:URL,_ models:SpeechModels?) async throws {
        let source = try EpisodeSource(url:file,backing:nil,from:0,estimate:0)
        let stream = try EpisodeStream(source:source,models:models,mode:.mute)
        let before = ProcessInfo.processInfo.systemUptime
        var seconds = 0.0, first = 0.0, last = false, batches = 0
        var report = 120.0
        while let block = try await stream.next() {
            if batches == 0 { first = ProcessInfo.processInfo.systemUptime-before }
            seconds = Double(block.endFrame)/Double(source.clock.rate)
            batches += 1
            last = block.final
            if seconds >= report {
                print("Checked",Int(seconds),"of",Int(source.duration),"seconds",batches,"buffers")
                fflush(stdout)
                report += 120
            }
        }
        try expect(last && abs(seconds-source.duration) < 0.1 && stream.highWater <= 15,"Incomplete evaluation")
        let time = ProcessInfo.processInfo.systemUptime-before
        let masks = stream.edits.map{[$0.startMS,$0.endMS]}
        let reportData:[String:Any] = ["seconds":seconds,"first":first,"compute":time,"edits":masks]
        try JSONSerialization.data(withJSONObject:reportData,options:.sortedKeys).write(to:destination,options:.atomic)
    }

    static func checkLocal(_ models:SpeechModels?,_ name:String) async throws {
        let url = URL(fileURLWithPath:"podcasts/App/Resources/"+name+".wav")
        let file = try AVAudioFile(forReading:url)
        let rate = Int(file.processingFormat.sampleRate)
        let expected = Int(file.length)
        let id = name + (models == nil ? "":"-Compact")
        var reference = [[Int]]()
        for mode in [SoundMode.bleep,.mute] {
            let start = ContinuousClock.now
            let original = try EpisodeSource(url:url,backing:nil,from:0,estimate:0)
            let source = try EpisodeSource(url:url,backing:nil,from:0,estimate:0)
            let stream = try EpisodeStream(source:source,models:models,mode:mode)
            var frames = 0, edits = [Int](), final = false
            let export = output.appendingPathComponent(id+"-"+mode.rawValue+".wav")
            let settings = AVAudioFormat(commonFormat:.pcmFormatInt16,sampleRate:Double(rate),channels:2,interleaved:true)!.settings
            let writer = try AVAudioFile(forWriting:export,settings:settings)
            while let block = try await stream.next() {
                try expect(!final && block.firstFrame == frames && block.frames > 0,"Output gap, duplicate, or early EOF")
                try expect(block.readThrough-block.endFrame >= source.clock.holdback || abs(block.readThrough-expected) <= 3,
                           "Unscanned window")
                let raw = try original.read()
                try expect(raw.count == block.samples.count,"Altered block length")
                let pcm = try block.pcm()
                try expect(Int(pcm.frameLength) == block.frames,"Incorrect PCM frame length")
                let channels = pcm.floatChannelData!
                for i in 0..<block.frames {
                    let f = frames+i
                    let edited = stream.edits.last(where: { $0.startMS*(rate/1000) <= f }).map { f < $0.endMS*(rate/1000) } ?? false
                    for c in 0..<2 {
                        let sample = channels[c][i]
                        try expect(sample == block.samples[i*2+c],"Incorrect channel order")
                        if !edited { try expect(sample == raw[2*i+c],"Unmarked change outside predicted edit") }
                        else if mode == .mute { try expect(sample == 0,"Mute leak") }
                        else {
                            let span = stream.edits.last(where: { $0.startMS*(rate/1000) <= f })!
                            let fade = min(1,Double(min(f-span.startMS*(rate/1000),min(expected,span.endMS*(rate/1000))-f-1))/Double(rate/200))
                            let tone = 0.14*sin(Double(f%(rate/1000))*2*Double.pi/Double(rate/1000))*fade
                            try expect(abs(Double(sample)-tone) < 1e-6,"Bleep leak")
                        }
                    }
                }
                try writer.write(from:pcm)
                frames += block.frames
                edits += block.editStarts
                final = block.final
            }
            try expect(final && abs(frames-expected) <= 3 && stream.highWater <= (models == nil ? 15:6),"EOF, sample count or buffer size")
            try expect(edits == stream.edits.map { $0.startMS*(rate/1000) },"Duplicate/missing edit markers")
            print(id,mode.rawValue,"seconds",Double(frames)/Double(rate),"compute and verify",start.duration(to:.now),
                  "peak blocks",stream.highWater)
            let masks = stream.edits.map{[$0.startMS,$0.endMS]}
            if mode == .bleep {
                reference = masks
                try grade(name,stream.edits,usingSpeech:models == nil)
            } else { try expect(reference == masks,"Modes disagree") }
        }
        let seeking = try EpisodeSource(url:url,backing:nil,from:Double(expected)/Double(rate)-1.75,estimate:0)
        let tail = try EpisodeStream(source:seeking,models:models,mode:.mute)
        var count = 0
        while let next = try await tail.next() { count += next.frames }
        try expect(abs(count-rate*7/4) < 4,"Seek or final short block drifted by \(count - rate*7/4) frames")
        let cancelled = try EpisodeStream(source:seeking,models:models,mode:.bleep,cancelled:{true})
        do { _ = try await cancelled.next(); throw PodError.invalid("Ignored cancellation") }
        catch is CancellationError {}
    }

    static func grade(_ name:String,_ edits:[Mask],usingSpeech:Bool) throws {
        let file = URL(fileURLWithPath:name == "Example" ? "apple/Assets/Example.json" : "podcasts/Tests/PodcastMix.labels.json")
        let segments = try JSONDecoder().decode([Segment].self,from:Data(contentsOf:file))
        let targets = segments.flatMap(\.events)
        var full = 0, partial = 0
        for word in targets {
            let a = Int((word.start*1000).rounded()), b = Int((word.end*1000).rounded())
            let hits = edits.filter { $0.startMS < b && $0.endMS > a }
            let complete = hits.contains { $0.startMS <= a && $0.endMS >= b }
            if complete { full += 1 } else if !hits.isEmpty { partial += 1 }
            print(" ",a,b,word.word,complete ? "full":hits.isEmpty ? "miss":"partial",hits.map{[$0.startMS,$0.endMS]})
        }
        let extra = edits.filter { e in
            !targets.contains { w in Double(e.startMS) < w.end*1000 && Double(e.endMS) > w.start*1000 }
        }
        print("Fully covered",full,"of",targets.count,"partial",partial,"extra cuts",extra.map{[$0.startMS,$0.endMS]})
        if name == "Example" { try expect(full == 5 && extra.isEmpty,"Synthetic regression") }
        else {
            try expect(targets.count == 8 && segments.count == 12,"Changed listening mix")
            if usingSpeech { try expect(full == 8 && extra.isEmpty,"Check Apple Speech listening mix edits") }
        }
    }

    static func checkRemote(_ models:SpeechModels?,_ url:URL,_ duration:Double) async throws {
        for prefix in ["no-ranges","bad-offset"] {
            let invalid = url.deletingLastPathComponent().appendingPathComponent(prefix+"."+url.pathExtension)
            let input = RangedAudio(invalid,fullEpisode:true)
            do {
                _ = try EpisodeSource(url:invalid,backing:input,from:0,estimate:duration)
            } catch PodError.invalid { continue }
            throw PodError.invalid("An unsupported server was treated as safe to filter.")
        }
        let cancelled = RangedAudio(url,fullEpisode:true)
        cancelled.cancel()
        do {
            _ = try EpisodeSource(url:url,backing:cancelled,from:0,estimate:duration)
            throw PodError.invalid("Cancelled source opened.")
        } catch is CancellationError {}
        try expect(cancelled.transferStats.bytes == 0,"Downloaded after cancellation")
        print("Refused missing ranges, invalid offsets and cancelled reads")
        for offset in [0.0,duration-9] {
            let input = RangedAudio(url,fullEpisode:true)
            let source = try EpisodeSource(url:url,backing:input,from:offset,estimate:duration)
            let rate = source.clock.rate
            let stream = try EpisodeStream(source:source,models:models,mode:.mute)
            var frames = 0, markers = [Int](), final = false
            var left = 0.0, right = 0.0
            let start = ContinuousClock.now
            while let block = try await stream.next() {
                if frames == 0 {
                    print("Initial transfer",input.transferStats.bytes,"first block in",start.duration(to:.now))
                    try expect(input.transferStats.bytes <= 4*384*1024,"Excessive startup download")
                }
                try expect(block.firstFrame == frames && !final,"Discontinuous output")
                if frames < 6*rate {
                    let pcm = try block.pcm()
                    let channels = pcm.floatChannelData!
                    for i in 0..<block.frames {
                        left += abs(Double(channels[0][i]))
                        right += abs(Double(channels[1][i]))
                    }
                }
                try expect(input.transferStats.cachedPages <= 8 && stream.highWater <= (models == nil ? 15:6),"Unbounded stream")
                frames += block.frames
                final = block.final
                markers += block.editStarts
            }
            let length = Double(frames)/Double(rate)
            print(url.pathExtension,"seek",offset,"played",length,"computed in",start.duration(to:.now),
                  "edits",markers.count,"transfers",input.transferStats)
            try expect(final && abs(length+offset-duration) < 0.25,"Compressed file truncated or seek inaccurate")
            try expect(left > 0 && (0.4...0.6).contains(right/left),"Stereo channels lost or swapped")
            if offset == 0 {
                try expect(markers.contains(where: { $0 > 30*rate }) && markers.contains(where:{ $0 > frames-10*rate }),
                           "No edits beyond 30s or near EOF")
            }
        }
    }
}

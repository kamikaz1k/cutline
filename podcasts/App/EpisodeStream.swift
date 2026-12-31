import Accelerate
import AVFoundation
import AudioToolbox
import Foundation

enum SoundMode: String, CaseIterable, Sendable {
    case original = "Original", bleep = "Bleep", mute = "Mute"
}

// Keep 16 kHz recordings at their native sample rate. Higher-rate enclosures
// keep stereo playback quality while a low-pass mono copy feeds the detector.
struct StreamClock: Sendable {
    let rate: Int
    var framesPerMS: Int { rate / 1000 }
    var framesPerBlock: Int { 400 * framesPerMS }
    var holdback: Int { SpeechScan.aheadMS * framesPerMS }
    static let history = 1.6
    var format: AVAudioFormat { AVAudioFormat(standardFormatWithSampleRate:Double(rate),channels:2)! }
}

final class EpisodeSource {
    private(set) var clock = StreamClock(rate:48_000)
    private var downmix = SpeechDownmix()
    private var recent = [(frame:Int,data:[Float],mono:[Float])]()
    // 10 queued blocks, one in flight, eight of future input, four of history
    // and two unaligned edges. Even stereo 48 kHz stays under 5 MB of PCM.
    static let cacheBlocks = 25
    var cachedBlocks:Int { recent.count }

    private var file: AudioFileID?
    private var reader: ExtAudioFileRef?
    private let remote: RangedAudio?
    private(set) var duration = 0.0
    private(set) var startFrame = 0
    private(set) var anchorMS = 0
    private(set) var framesRead = 0
    private let error = PodError.invalid("Couldn’t decode this episode for filtering. Try again or set Language filter to Off.")

    init(url:URL, backing:RangedAudio?, from position:Double, estimate:Double) throws {
        remote = backing
        guard position.isFinite && position >= 0 && position < 1e8 else { throw error }
        let warm = max(0,position-StreamClock.history)
        anchorMS = Int((warm*1000).rounded())
        let base:Double
        if let remote {
            let opened = try remote.open(from:warm)
            file = opened.file
            base = opened.base
        } else {
            guard url.isFileURL else { throw error }
            var local: AudioFileID?
            guard AudioFileOpenURL(url as CFURL,.readPermission,0,&local) == noErr else { throw error }
            file = local
            base = 0
        }
        guard let file else { throw error }
        var ref: ExtAudioFileRef?
        try require(ExtAudioFileWrapAudioFileID(file,false,&ref))
        reader = ref
        guard let reader else { throw error }
        var original = AudioStreamBasicDescription()
        var n = UInt32(MemoryLayout.size(ofValue:original))
        try require(ExtAudioFileGetProperty(reader,kExtAudioFileProperty_FileDataFormat,&n,&original))
        guard original.mSampleRate > 0, original.mSampleRate <= 384000,
              original.mChannelsPerFrame > 0, original.mChannelsPerFrame <= 8 else { throw error }
        if original.mSampleRate == 16000 { clock = StreamClock(rate:16000) }
        startFrame = Int(((position-warm)*Double(clock.rate)).rounded())
        duration = estimate.isFinite && estimate > 0 ? estimate:0
        if base == 0 || duration == 0 {
            var seconds = 0.0
            n = UInt32(MemoryLayout.size(ofValue:seconds))
            if AudioFileGetProperty(file,kAudioFilePropertyEstimatedDuration,&n,&seconds) == noErr,
               seconds.isFinite, seconds > 0, seconds < 1e8 {
                duration = seconds + base
            }
        }
        guard let conversion = AVAudioFormat(commonFormat:.pcmFormatFloat32,sampleRate:Double(clock.rate),
                                             channels:2,interleaved:true) else { throw error }
        var dst = conversion.streamDescription.pointee
        try require(ExtAudioFileSetProperty(reader,kExtAudioFileProperty_ClientDataFormat,
                                           UInt32(MemoryLayout.size(ofValue:dst)),&dst))
        let seek = max(0,warm-base)
        if seek > 0 { try require(ExtAudioFileSeek(reader,Int64((seek*original.mSampleRate).rounded()))) }
    }

    deinit {
        if let reader { ExtAudioFileDispose(reader) }
        if let file { AudioFileClose(file) }
    }

    private func require(_ status:OSStatus) throws {
        try remote?.check()
        guard status == noErr else { throw error }
    }

    // Decoder and HTTP connection survive a live detector or budget change.
    // Replay past PCM from this small ring without performing a lossy MP3 seek.
    func decoded(at frame:Int) throws -> (data:[Float],mono:[Float]) {
        if frame < framesRead {
            guard let cached = recent.first(where:{ $0.frame == frame }) else {
                throw PodError.invalid("This part of the episode is no longer buffered. Tap play to reload.")
            }
            return (cached.data,cached.mono)
        }
        guard frame == framesRead else { throw PodError.invalid("The decoder lost its place.") }
        let data = try read()
        if data.isEmpty { return ([],[]) }
        let mono = downmix.apply(data,clock:clock)
        recent.append((frame,data,mono))
        if recent.count > Self.cacheBlocks { recent.removeFirst() }
        return (data,mono)
    }

    func read() throws -> [Float] {
        guard let reader else { throw error }
        let requested = clock.framesPerBlock
        var samples = [Float](repeating:0,count:requested*2)
        var used = 0
        try samples.withUnsafeMutableBytes { bytes in
            while used < requested {
                var n = UInt32(requested-used)
                let buffer = AudioBuffer(mNumberChannels:2,mDataByteSize:n*8,mData:bytes.baseAddress!.advanced(by:used*8))
                var buffers = AudioBufferList(mNumberBuffers:1,mBuffers:buffer)
                try require(ExtAudioFileRead(reader,&n,&buffers))
                if n == 0 { break }
                used += Int(n)
            }
        }
        samples.removeLast((requested-used)*2)
        framesRead += used
        return samples
    }
}

// 61-tap Blackman-windowed low pass. Keep the inter-block history so a 400 ms
// boundary never introduces a new onset or a discontinuity in the analysis copy.
private struct SpeechDownmix {
    private static let taps: [Float] = {
        let cutoff = 7200.0/48000.0
        let weights: [Double] = (0...60).map { n in
            let x = Double(n-30)
            let angle = Double(n)*Double.pi/30
            let window = 0.42 - 0.5*cos(angle) + 0.08*cos(2*angle)
            let sinc = x == 0 ? 2*cutoff:sin(2*Double.pi*cutoff*x)/(Double.pi*x)
            return sinc * window
        }
        let sum = weights.reduce(0,+)
        return weights.map { Float($0/sum) }
    }()
    private var tail = [Float](repeating:0,count:60)
    mutating func apply(_ stereo:[Float],clock:StreamClock) -> [Float] {
        let n = stereo.count/2
        if clock.rate == 16000 {
            var mono = [Float](repeating:0,count:n)
            for i in 0..<n { mono[i] = (stereo[2*i]+stereo[2*i+1])*0.5 }
            return mono
        }
        var mono = tail
        mono.reserveCapacity(n+60)
        for i in 0..<n { mono.append((stereo[2*i]+stereo[2*i+1])*0.5) }
        tail = Array(mono.suffix(60))
        var analysis = [Float](repeating:0,count:(n+2)/3)
        let count = analysis.count
        vDSP_desamp(mono,3,Self.taps,&analysis,vDSP_Length(count),61)
        return analysis
    }
}

struct ClearedBlock: Sendable {
    let clock: StreamClock
    let samples: [Float]
    let firstFrame: Int
    let readThrough: Int
    let duration: Double
    let editStarts: [Int]
    let replaced: [Range<Int>]
    let final: Bool
    var speechWindows:[SpeechWindow] = []
    var frames: Int { samples.count/2 }
    var endFrame: Int { firstFrame+frames }

    func pcm() throws -> AVAudioPCMBuffer {
        guard let out = AVAudioPCMBuffer(pcmFormat:clock.format,frameCapacity:AVAudioFrameCount(frames)),
              let channels = out.floatChannelData else { throw PodError.invalid("Couldn’t buffer the episode.") }
        out.frameLength = AVAudioFrameCount(frames)
        samples.withUnsafeBufferPointer { buffer in
            for ch in 0..<2 {
                vDSP_mmov(buffer.baseAddress!+ch,channels[ch],1,vDSP_Length(frames),2,1)
            }
        }
        return out
    }
}

// Serial, pull-driven producer. There is one decoder and one continuously
// advancing model state from the last seek to EOF. Only checked audio escapes.
final class EpisodeStream {
    private let source: EpisodeSource
    private let scan: SpeechScan?
    private let words: WordCheck?
    private var clock: StreamClock { source.clock }
    private let mode: SoundMode
    private let cancelled: ()->Bool
    private let detector: (any EpisodeDetector)?
    private let lookahead: EpisodeLookahead
    private let origin: Int
    private let resumeFrame: Int
    private var decodedThrough: Int
    private var held = [(first:Int,data:[Float])]()
    private var ended = false
    private let tone: [Float]
    private(set) var highWater = 0
    #if STREAM_CHECK
    private(set) var edits = [Mask]()
    #endif

    convenience init(source:EpisodeSource, models:SpeechModels?, mode:SoundMode, cancelled:@escaping ()->Bool = {false}) throws {
        let filter = EpisodeFilter(engine:models == nil ? .speech:.compact,lookahead:.twoSeconds,mode:mode)
        try self.init(source:source,filter:filter,models:models,cancelled:cancelled)
    }

    private static func start(source:EpisodeSource,fromFrame:Int) -> Int {
        let clock = source.clock
        return max(0,source.startFrame+fromFrame-WordCheck.historyMS*clock.framesPerMS)
            / clock.framesPerBlock * clock.framesPerBlock
    }

    static func warmupMS(source:EpisodeSource,fromFrame:Int) -> Int {
        (source.startFrame+fromFrame-start(source:source,fromFrame:fromFrame))/source.clock.framesPerMS
    }

    init(source:EpisodeSource, filter:EpisodeFilter, fromFrame:Int = 0, models:SpeechModels? = nil,
         nemotron:NemoMetal? = nil, rapid:NemoRapid? = nil, tinyScan:(any EpisodeDetector)? = nil,
         cancelled:@escaping ()->Bool = {false}) throws {
        guard filter.mode != .original,fromFrame >= 0 else { throw PodError.invalid("Invalid filter request.") }
        self.source = source
        mode = filter.mode
        lookahead = filter.lookahead
        self.cancelled = cancelled
        let period = source.clock.framesPerMS
        resumeFrame = source.startFrame + fromFrame
        origin = Self.start(source:source,fromFrame:fromFrame)
        decodedThrough = origin
        tone = (0..<period).map { Float(0.14*sin(Double($0)*2*Double.pi/Double(period))) }
        switch filter.engine {
        case .tiny:
            guard let tinyScan else { throw PodError.invalid("The TinyASR model is missing.") }
            detector = tinyScan
            scan = nil
            words = nil
        case .rapid:
            guard let rapid else { throw PodError.invalid("The tuned Nemotron model is missing.") }
            detector = try RapidEpisodeScan(model:rapid,lookahead:filter.lookahead)
            scan = nil
            words = nil
        case .nemotron:
            guard let nemotron else { throw PodError.invalid("The Nemotron model is missing.") }
            detector = NemoEpisodeScan(model:nemotron,lookahead:filter.lookahead)
            scan = nil
            words = nil
        case .speech:
            words = WordCheck(lookaheadMS:filter.lookahead.rawValue,checkedMS:(resumeFrame-origin)/period)
            scan = nil
            detector = nil
        case .compact:
            guard let models else { throw PodError.invalid("The MatchboxNet models are missing.") }
            scan = try SpeechScan(models,lookaheadMS:filter.lookahead.rawValue)
            words = nil
            detector = nil
        }
    }

    private func fill() throws {
        try Task.checkCancellation()
        if cancelled() { throw CancellationError() }
        let first = decodedThrough
        let (audio,analysis) = try source.decoded(at:first)
        decodedThrough += audio.count/2
        if !audio.isEmpty {
            // Warmup context is for analysis only.
            if decodedThrough > resumeFrame {
                held.append((first,audio))
                highWater = max(highWater,held.count)
            }
        }
        ended = audio.count/2 < clock.framesPerBlock
        if let words {
            words.append(analysis)
        } else if let detector {
            try detector.append(analysis,ending:ended)
        } else if let scan {
            var i = 0
            while i+320 <= analysis.count {
                if cancelled() { throw CancellationError() }
                try scan.push(analysis[i..<(i+320)])
                i += 320
            }
            if ended { try scan.finish(analysis[i...]) }
        }
    }

    func next(inspectSpeech:Bool = false,isolation: isolated (any Actor)? = #isolation) async throws -> ClearedBlock? {
        while true {
            try Task.checkCancellation()
            if cancelled() { throw CancellationError() }
            let framesPerMS = clock.framesPerMS
            let future = lookahead.rawValue * framesPerMS
            while !ended {
                if let block = held.first, decodedThrough >= block.first + block.data.count/2 + future { break }
                try fill()
            }
            guard !held.isEmpty else {
                if decodedThrough <= source.startFrame { throw PodError.invalid("No audio at this position. Try seeking earlier.") }
                return nil
            }
            let block = held.removeFirst()
            let first = max(resumeFrame,block.first)
            let end = block.first+block.data.count/2
            var windows = [SpeechWindow]()
            if let words {
                let anchor = inspectSpeech ? source.anchorMS + origin/framesPerMS:nil
                while words.checkedMS * framesPerMS < end - origin {
                    let before = words.checkedMS
                    if let snapshot = try await words.check(ending:ended,inspectionOriginMS:anchor) {
                        windows.append(snapshot)
                    }
                    try Task.checkCancellation()
                    guard words.checkedMS > before else { throw PodError.invalid("Speech analysis fell behind the player.") }
                }
            }
            defer {
                let through = (end-origin)/framesPerMS
                scan?.discard(throughMS:through)
                words?.discard(throughMS:through)
                detector?.discard(throughMS:through)
            }
            guard end > first else { continue }
            var out = first == block.first ? block.data : Array(block.data.dropFirst((first-block.first)*2))
            var starts = [Int]()
            var replaced = [Range<Int>]()
            for span in words?.masks ?? scan?.pending ?? detector?.masks ?? [] {
                let a = origin + span.startMS*framesPerMS
                let b = min(decodedThrough,origin + span.endMS*framesPerMS)
                let lower = max(first,a), upper = min(end,b)
                guard lower < upper else { continue }
                replaced.append((lower-source.startFrame)..<(upper-source.startFrame))
                if a >= first || first == resumeFrame { starts.append(lower-source.startFrame) }
                #if STREAM_CHECK
                if edits.last?.startMS == span.startMS { edits[edits.count-1] = span } else { edits.append(span) }
                #endif
                for i in lower..<upper {
                    let fade = min(1,Float(min(i-a,b-1-i))/Float(5*framesPerMS))
                    let value:Float = mode == .bleep ? tone[i%framesPerMS]*fade : 0
                    let j = (i-first)*2
                    out[j] = value
                    out[j+1] = value
                }
            }
            return ClearedBlock(clock:clock,samples:out,firstFrame:first-source.startFrame,
                                readThrough:decodedThrough-source.startFrame,duration:source.duration,
                                editStarts:starts,replaced:replaced,final:ended && held.isEmpty,speechWindows:windows)
        }
    }
}

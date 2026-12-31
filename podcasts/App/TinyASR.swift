#if canImport(TinyASRNative)
import Foundation
import TinyASRNative

// Owned by one EpisodeWorker. The Rust decoder is synchronous and is never
// shared between workers. Only matched times leave the decoder.
final class TinyASRModel {
    private let model:OpaquePointer
    private struct Word:Decodable {
        let text:String
        let start,end:Double
    }

    static var bundled:Bool {
        tinyasr_version() == 10 &&
        Bundle.main.url(forResource:"TinyASR",withExtension:"tzf") != nil &&
        Bundle.main.url(forResource:"TinyVAD",withExtension:"onnx") != nil
    }

    init(folder:URL) throws {
        let asr = folder.appendingPathComponent("TinyASR.tzf")
        let vad = folder.appendingPathComponent("TinyVAD.onnx")
        var error = [CChar](repeating:0,count:512)
        guard tinyasr_version() == 10,
              let loaded = tinyasr_load_file(asr.path,vad.path,&error,error.count) else {
            throw PodError.invalid("TinyASR couldn’t load. Choose another detector in Advanced settings.")
        }
        model = loaded
        tinyasr_set_threads(model,1)
    }

    deinit { tinyasr_free(model) }

    func recognize(_ audio:ArraySlice<Float>) throws -> [TimedWord] {
        try Task.checkCancellation()
        var error = [CChar](repeating:0,count:512)
        guard !audio.isEmpty,let file = tinyasr_file_new(model,"en",4,&error,error.count) else {
            throw PodError.invalid("TinyASR couldn’t start the speech check.")
        }
        defer { tinyasr_file_free(file) }
        audio.withUnsafeBufferPointer { tinyasr_file_push(file,$0.baseAddress,$0.count) }
        let decoder = JSONDecoder()
        var matches = [TimedWord]()
        // Drain available segments, then flush the remaining sentence. The
        // pointer returned by file_next expires on the very next native call.
        for final in [false,true] {
            if final { tinyasr_file_finish(file) }
            while let raw = tinyasr_file_next(file) {
                try Task.checkCancellation()
                let data = Data(bytes:raw,count:strlen(raw))
                let words = try decoder.decode([Word].self,from:data)
                let tokens = try words.map { word -> TimedWord in
                    guard word.start >= 0,word.end >= word.start,word.end <= 10 else {
                        throw PodError.invalid("TinyASR returned invalid word times.")
                    }
                    return TimedWord(token:TimedWord.normalized(word.text),
                                     startMS:Int((word.start*1000).rounded()),
                                     endMS:Int((word.end*1000).rounded()))
                }
                matches += TimedWord.matches(in:tokens)
            }
        }
        return matches
    }
}

// Reproduce the E18 podcast windows on the 16 kHz analysis copy. Windows
// overlap, but each onset belongs to only one commit interval. Keep a guard
// after the onset so clipped words can finish in the next window.
final class TinyEpisodeScan:EpisodeDetector {
    private let model:TinyASRModel
    private let width,hop,guardMS,budgetMS:Int
    private var audio = [Float]()
    private var base = 0
    private var nextEnd:Int
    private var committedMS = 0
    private(set) var masks = [Mask]()

    init(model:TinyASRModel,lookahead:EpisodeLookahead,resumeMS:Int) throws {
        self.model = model
        budgetMS = lookahead.rawValue
        let windowMS,hopMS:Int
        switch lookahead {
        case .threeSeconds: (windowMS,hopMS,guardMS) = (4800,1600,960)
        case .twoSeconds: (windowMS,hopMS,guardMS) = (2560,640,480)
        default: throw PodError.invalid("TinyASR needs two or three seconds of podcast audio ahead.")
        }
        width = windowMS*16
        hop = hopMS*16
        // On a seek use the warm-up audio and the preview in a single pass.
        // Playback at zero follows the benchmark schedule from the first hop.
        nextEnd = resumeMS == 0 ? hop : min(width,(resumeMS+budgetMS)*16)
        audio.reserveCapacity(width+6400)
    }

    func append(_ mono:[Float],ending:Bool) throws {
        audio.append(contentsOf:mono)
        let stop = base+audio.count
        while nextEnd < stop || (nextEnd == stop && !ending) {
            try scan(until:nextEnd,final:false)
            nextEnd += hop
        }
        // ExtAudioFile may signal EOF with an empty read exactly at a hop.
        // In that case release the guarded tail of the previous window too.
        if ending && stop > 0 { try scan(until:stop,final:true) }
        let drop = max(0,audio.count-width)
        if drop > 0 { audio.removeFirst(drop); base += drop }
    }

    private func scan(until end:Int,final:Bool) throws {
        let start = max(0,end-width)
        let through = (end+15)/16
        let limit = final ? through : max(0,through-guardMS)
        guard limit > committedMS else { return }
        let found = try model.recognize(audio[(start-base)..<(end-base)])
        try Task.checkCancellation()
        for word in found {
            let onset = start/16+word.startMS
            guard onset >= committedMS,onset < limit else { continue }
            var edit = Mask(startMS:max(0,through-budgetMS,onset-320),
                            endMS:start/16+word.endMS+320)
            guard edit.startMS < edit.endMS else { continue }
            if let last = masks.last,last.endMS >= edit.startMS {
                edit.startMS = min(edit.startMS,last.startMS)
                edit.endMS = max(edit.endMS,last.endMS)
                masks.removeLast()
            }
            masks.append(edit)
        }
        committedMS = limit
    }

    func discard(throughMS:Int) { masks.removeAll { $0.endMS <= throughMS } }
}
#endif

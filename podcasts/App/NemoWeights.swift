import Foundation
import CryptoKit
import Metal

struct NemoTensor {
    let storage:MTLBuffer
    let offset:Int
    init(_ storage:MTLBuffer,_ offset:Int=0) { self.storage = storage; self.offset = offset }
    func advanced(_ bytes:Int) -> NemoTensor { NemoTensor(storage,offset+bytes) }
    var pointer:UnsafeMutableRawPointer { storage.contents().advanced(by:offset) }
    func floats(_ count:Int) -> [Float] {
        Array(UnsafeBufferPointer(start:pointer.assumingMemoryBound(to:Float.self),count:count))
    }
    func halves(_ count:Int) -> [Float] {
        UnsafeBufferPointer(start:pointer.assumingMemoryBound(to:Float16.self),count:count).map(Float.init)
    }
}

struct NemoRule:Decodable {
    let threshold,second,boost:Float
    let lag,cooldown,spelling_delay:Int
}

struct NemoRapidRule:Decodable {
    enum Mode:String,Decodable { case opening,deadline,late }
    struct Extension:Decodable {
        let threshold:Float
        let padding:Int
    }
    let ms:Int
    let mode:Mode
    let threshold,smooth,penalty:Float
    let `extension`:Extension
}

final class NemoWeights {
    enum Edition:String { case staged = "NemoStream", tuned = "NemoRapid" }
    private struct Index:Decodable {
        let version,size:Int
        let sha256:String
        let tensors:[String:[Int]]
        let vocabulary:[String]?
        let rule:NemoRule?
        let rules:[NemoRapidRule]?
        let checkpoint:String?
    }
    let rule:NemoRule?
    let rules:[NemoRapidRule]
    let vocabulary:[String]
    private let names:[String:NemoTensor]
    private let lengths:[String:Int]

    // Bundle files are immutable throughout an installed app's process.
    // Retain only validated read-only file mappings, never a second set of GPU
    // buffers or another episode’s speech history. Clean pages are reclaimable.
    // Non-bundle test files are always rechecked.
    private static let verified:NSCache<NSString,NSData> = {
        let cache = NSCache<NSString,NSData>()
        cache.countLimit = 2
        return cache
    }()

    init(device:MTLDevice,folder:URL,edition:Edition = .staged) throws {
        // These tensors come only from the signed app resources. Never load
        // models, shaders or offsets from feeds or user-supplied audio.
        let stem = folder.appendingPathComponent(edition.rawValue)
        let data = try Data(contentsOf:stem.appendingPathExtension("json"))
        let meta = try JSONDecoder().decode(Index.self,from:data)
        let file = stem.appendingPathExtension("bin")
        let mismatch = PodError.invalid("The Nemotron weights don’t match this app version.")
        switch edition {
        case .staged:
            guard meta.version == 1, meta.size == 398721024, meta.vocabulary?.count == 13087,
                  meta.tensors.count == 1160, meta.rule?.lag == 3 else { throw mismatch }
        case .tuned:
            // Pin the exact export, including FP16 weights digest, tensor offsets and
            // the three operating points chosen using development recordings.
            let digest = SHA256.hash(data:data).map { String(format:"%02x",$0) }.joined()
            guard digest == "e20ad064c4649561261ff3953c7964004e5997566111f45cf5fc7559ea52511f",
                  meta.version == 2, meta.checkpoint == "step8", meta.size == 1178796032,
                  meta.tensors.count == 689, meta.rules?.map(\.ms) == [100,250,500] else { throw mismatch }
        }
        try Task.checkCancellation()
        #if os(iOS)
        let signed = folder.standardizedFileURL == Bundle.main.resourceURL?.standardizedFileURL
        #else
        let signed = false
        #endif
        let key = meta.sha256 as NSString
        let known = signed ? Self.verified.object(forKey:key):nil
        let image = try known ?? NSData(contentsOf:file,options:.alwaysMapped)
        guard image.length == meta.size else { throw mismatch }
        // The simulator may expose a smaller maximum Metal buffer than the
        // physical phone. Split only at complete, aligned tensor boundaries.
        // The indexed offsets, checksum and total allocation remain unchanged.
        #if targetEnvironment(simulator) || STREAM_CHECK
        let limit = min(128 * 1024 * 1024,device.maxBufferLength)
        #else
        let limit = min(256 * 1024 * 1024,device.maxBufferLength)
        #endif
        var offsets = [0]
        var lastEnd = 0
        let tensors = meta.tensors.sorted { ($0.value.first ?? -1) < ($1.value.first ?? -1) }
        for (_,d) in tensors {
            guard d.count >= 2,d[0] >= lastEnd,d[0].isMultiple(of:256),d[1] > 0,
                  d[1] <= limit,d[0] <= meta.size-d[1] else { throw PodError.invalid("Invalid model tensor.") }
            lastEnd = d[0] + d[1]
            if lastEnd-offsets.last! > limit { offsets.append(d[0]) }
        }
        offsets.append(meta.size)

        var map = [String:NemoTensor](), sizes = [String:Int]()
        var hash:SHA256? = known == nil ? SHA256():nil
        var cursor = 0
        for (start,end) in zip(offsets,offsets.dropFirst()) {
            try Task.checkCancellation()
            guard end-start <= limit,let memory = device.makeBuffer(length:end-start,options:.storageModeShared)
            else { throw PodError.invalid("The GPU couldn’t reserve memory for Nemotron.") }
            var read = start
            while read < end {
                try Task.checkCancellation()
                let size = min(end-read,4*1024*1024)
                let source = image.bytes.advanced(by:read)
                memory.contents().advanced(by:read-start).copyMemory(from:source,byteCount:size)
                hash?.update(bufferPointer:UnsafeRawBufferPointer(start:source,count:size))
                read += size
            }
            while cursor < tensors.count {
                let (name,d) = tensors[cursor]
                guard d[0] < end else { break }
                map[name] = NemoTensor(memory,d[0]-start)
                sizes[name] = d[1]
                cursor += 1
            }
        }
        guard map.count == tensors.count else { throw mismatch }
        if let hash {
            guard hash.finalize().map({ String(format:"%02x",$0) }).joined() == meta.sha256 else {
                throw PodError.invalid("The Nemotron checksum failed.")
            }
            if signed { Self.verified.setObject(image,forKey:key) }
        }
        names = map
        lengths = sizes
        vocabulary = meta.vocabulary ?? []
        rule = meta.rule
        rules = meta.rules ?? []
    }

    subscript(_ name:String) -> NemoTensor { names[name]! }
    func array(_ name:String) -> [Float] { self[name].floats(lengths[name]! / 4) }
}

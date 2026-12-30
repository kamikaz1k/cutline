import Foundation
import CryptoKit

/// The fixed research tracks use canonical 44-byte PCM WAV headers.
/// Preserve every sample, including leading/trailing zeros, on both platforms.
enum PairedPCM {
    static func read(_ url:URL) throws -> [Int16] {
        let data = try Data(contentsOf:url,options:.mappedIfSafe)
        guard data.count > 44, data.count.isMultiple(of:2),
              data.prefix(4) == Data("RIFF".utf8), data[8..<16] == Data("WAVEfmt ".utf8),
              data[16..<36] == Data([16,0,0,0, 1,0, 1,0, 128,62,0,0, 0,125,0,0, 2,0, 16,0]),
              data[36..<40] == Data("data".utf8),
              data.withUnsafeBytes({ Int($0.loadUnaligned(fromByteOffset:40,as:UInt32.self)) }) == data.count-44
        else { throw PodError.invalid("Expected a 16 kHz, 16-bit mono test track.") }
        return data.withUnsafeBytes { Array($0.dropFirst(44).withUnsafeBytes { $0.bindMemory(to:Int16.self) }) }
    }

    static func digest(_ samples:[Int16]) -> String {
        samples.withUnsafeBytes { SHA256.hash(data:$0).map{String(format:"%02x",$0)}.joined() }
    }

    static func wav(_ pcm:[Int16]) -> Data {
        let rate = 16_000
        var data = Data()
        func word<T:FixedWidthInteger>(_ value:T) {
            var n = value.littleEndian
            withUnsafeBytes(of:&n) { data.append(contentsOf:$0) }
        }
        data.append(Data("RIFF".utf8))
        word(UInt32(36+pcm.count*2))
        data.append(Data("WAVEfmt ".utf8))
        word(UInt32(16)); word(UInt16(1)); word(UInt16(1))
        word(UInt32(rate)); word(UInt32(rate*2)); word(UInt16(2)); word(UInt16(16))
        data.append(Data("data".utf8))
        word(UInt32(pcm.count*2))
        pcm.withUnsafeBytes { data.append(contentsOf:$0) }
        return data
    }
}

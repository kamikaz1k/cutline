import Foundation

/// Keep the last *completed* full-track device results. User podcast audio,
/// URLs and transcripts never enter this archive. The digest binds the
/// measurements to the exact continuous track and its original clip order.
enum LabArchive {
    private struct Entry:Codable {
        let date:Date
        let apple,nemotron:SpeechTrace
    }

    private static func key(_ s:LabSession) -> String {
        "Cutline.pair.v1."+s.record.pcmSha256
    }

    static func save(_ s:LabSession) -> Date? {
        guard s.local,s.labeled,[12,236].contains(s.record.clips.count) else { return nil }
        let result = Entry(date:Date(),apple:s.record.apple,nemotron:s.record.nemotron)
        guard let bytes = try? JSONEncoder().encode(result) else { return nil }
        UserDefaults.standard.set(bytes,forKey:key(s))
        return result.date
    }

    static func last(_ s:LabSession) -> Date? { read(s)?.date }

    static func load(_ s:LabSession) async throws -> LabSession {
        guard let entry = read(s) else { throw PodError.invalid("No saved iPhone result for this recording.") }
        let r = s.record
        let record = LabRecord(clips:r.clips,samples:r.samples,pcmSha256:r.pcmSha256,
                               nemotron:entry.nemotron,apple:entry.apple)
        return try LabSession(record:record,pcm:s.pcm,source:s.source,local:true)
    }

    private static func read(_ s:LabSession) -> Entry? {
        guard s.labeled,let data = UserDefaults.standard.data(forKey:key(s)) else { return nil }
        return try? JSONDecoder().decode(Entry.self,from:data)
    }
}

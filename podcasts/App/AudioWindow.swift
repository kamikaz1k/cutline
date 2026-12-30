import AVFoundation
import CoreMedia

// Only direct episode audio goes through this path. The player handles its own network buffering.
enum AudioWindow {
    private static let rate = 16_000
    private static let span = 30

    static func decode(_ url:URL, from time:Double) async throws -> (samples:[Float],offset:Double) {
        if !url.isFileURL { return try await RangedAudio(url).read(from:time) }
        let asset = AVURLAsset(url:url)
        let duration = try await asset.load(.duration).seconds
        let offset = duration.isFinite && time >= duration - 0.25 ? max(0,duration - Double(span)) : max(0,time)
        let start = CMTime(seconds:offset,preferredTimescale:16_000)
        let seconds = min(Double(span),duration.isFinite && duration > 0 ? duration - offset:Double(span))
        guard seconds > 0 else { throw PodError.invalid("Choose an earlier point in the episode.") }
        let window = CMTimeRange(start:start,duration:CMTime(seconds:seconds,preferredTimescale:16_000))
        let samples = try await extract(asset,range:window)
        try Task.checkCancellation()
        return (samples,offset)
    }

    private static func extract(_ asset:AVURLAsset,range:CMTimeRange) async throws -> [Float] {
        guard try await asset.load(.isReadable), let track = try await asset.loadTracks(withMediaType:.audio).first else {
            throw PodError.invalid("This publisher doesn’t allow a preview of this stream.")
        }
        try Task.checkCancellation()
        let reader = try AVAssetReader(asset:asset)
        reader.timeRange = range
        let settings: [String:Any] = [
            AVFormatIDKey:kAudioFormatLinearPCM, AVSampleRateKey:rate, AVNumberOfChannelsKey:1,
            AVLinearPCMIsFloatKey:true, AVLinearPCMBitDepthKey:32, AVLinearPCMIsNonInterleaved:false,
            AVLinearPCMIsBigEndianKey:false
        ]
        let output = AVAssetReaderTrackOutput(track:track,outputSettings:settings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw PodError.invalid("This audio format isn’t available for preview.") }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? PodError.invalid("Couldn’t open the excerpt.") }
        defer { if reader.status == .reading { reader.cancelReading() } }
        let limit = min(rate*span, Int((range.duration.seconds * Double(rate)).rounded(.up)))
        var pcm = [Float](repeating:0,count:limit)
        var count = 0
        while count < limit, let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let source = CMSampleBufferGetDataBuffer(sample) else { continue }
            let n = min(CMBlockBufferGetDataLength(source)/4,limit-count)
            guard n > 0 else { continue }
            let status = pcm.withUnsafeMutableBytes { buffer in
                CMBlockBufferCopyDataBytes(source,atOffset:0,dataLength:n*4,destination:buffer.baseAddress!.advanced(by:count*4))
            }
            guard status == kCMBlockBufferNoErr else { throw PodError.invalid("The audio data couldn’t be decoded.") }
            count += n
        }
        if let error = reader.error { throw error }
        guard count > rate / 5 else { throw PodError.invalid("This clip is too short. Choose an earlier point in the episode.") }
        pcm.removeLast(limit-count)
        return pcm
    }
}

import AudioToolbox
import AVFoundation
import Foundation

// A seekable view of a progressive RSS enclosure. Each instance is confined to
// its own decode worker. Only cancellation can come from another queue.
final class RangedAudio: @unchecked Sendable {
    private static let worker = DispatchQueue(label:"org.example.cutlinepods.excerpt",qos:.userInitiated)
    private let pageSize = 384*1024
    private let maxBytes = 12*1024*1024
    private let stopLock = NSLock()
    private var cancelled = false
    private var currentTask: URLSessionDataTask?
    // The following fields are confined to the worker queue.
    private var url: URL
    private var size = 0
    private var origin = 0
    private var endByte = 0
    private var signature: String?
    private var pages = [Int:Data]()
    private var pageOrder = [Int]()
    private let fullEpisode: Bool
    private var problem: Error?
    private var downloaded = 0
    private let deadline = ContinuousClock.now.advanced(by:.seconds(60))

    init(_ url:URL, fullEpisode:Bool = false) {
        self.url = url
        self.fullEpisode = fullEpisode
    }

    func cancel() {
        let task = stopLock.withLock {
            cancelled = true
            return currentTask
        }
        task?.cancel()
    }

    func read(from time:Double) async throws -> (samples:[Float],offset:Double) {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                Self.worker.async { [self] in
                    do { continuation.resume(returning:try decode(from:time)) }
                    catch { continuation.resume(throwing:error) }
                }
            }
        } onCancel: { self.cancel() }
    }

    func check() throws {
        if stopLock.withLock({cancelled}) { throw CancellationError() }
        if !fullEpisode && ContinuousClock.now >= deadline { throw URLError(.timedOut) }
        if let problem { throw problem }
    }

    private func page(_ start:Int) throws -> Data {
        try check()
        if let data = pages[start] { return data }
        guard fullEpisode || downloaded + pageSize <= maxBytes else {
            throw PodError.invalid("The publisher’s file needs a larger download to find this passage. Try an earlier point.")
        }
        let transfer = RangePage(limit:pageSize)
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 12
        config.timeoutIntervalForResource = 18
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCache = nil
        let client = URLSession(configuration:config,delegate:transfer,delegateQueue:nil)
        defer { client.finishTasksAndInvalidate() }
        var request = URLRequest(url:url)
        request.setValue("bytes=\(start)-\(start+pageSize-1)",forHTTPHeaderField:"Range")
        request.setValue("identity",forHTTPHeaderField:"Accept-Encoding")
        request.setValue("CutlinePods/0.2 (iOS; podcast reader)",forHTTPHeaderField:"User-Agent")
        let task = client.dataTask(with:request)
        let shouldStart = stopLock.withLock { currentTask = task; return !cancelled }
        defer { stopLock.withLock { currentTask = nil } }
        guard shouldStart else { task.cancel(); throw CancellationError() }
        task.resume()
        if transfer.finished.wait(timeout:.now()+20) == .timedOut { task.cancel(); throw URLError(.timedOut) }
        try check()
        if let error = transfer.error { throw error }
        guard let response = task.response as? HTTPURLResponse, let finalURL = response.url else { throw URLError(.badServerResponse) }
        let data = transfer.bytes
        let noSeek = PodError.invalid("This server doesn’t support filtered streaming. To listen without filtering, set Language filter to Off.")
        if response.statusCode == 206 {
            let range = (response.value(forHTTPHeaderField:"Content-Range") ?? "").lowercased()
            let fields = range.split { " -/".contains($0) }
            guard fields.count == 4, fields[0] == "bytes", let total = Int(fields[3]), total > start,
                  total <= 16_000_000_000, Int(fields[1]) == start, Int(fields[2]) == start+data.count-1,
                  data.count == min(pageSize,total-start), size == 0 || size == total else { throw noSeek }
            size = total
        } else if response.statusCode == 200, start == 0, !data.isEmpty {
            size = data.count
        } else { throw noSeek }
        if let tag = response.value(forHTTPHeaderField:"ETag") {
            if let signature, signature != tag { throw PodError.invalid("This episode changed while loading. Please try again.") }
            signature = tag
        }
        downloaded += data.count
        url = finalURL
        // Keep the header plus a rolling set of compressed pages. Never retain the
        // entire episode in memory or impose the excerpt cap on a continuous read.
        if fullEpisode && start != 0 {
            if pageOrder.count >= 7 { pages.removeValue(forKey:pageOrder.removeFirst()) }
            pageOrder.append(start)
        }
        pages[start] = data
        return data
    }

    private func copy(at position:Int64,count:UInt32,into pointer:UnsafeMutableRawPointer,
                      actual:UnsafeMutablePointer<UInt32>) -> OSStatus {
        actual.pointee = 0
        guard position >= 0, position < Int64(endByte-origin) else { return noErr }
        var cursor = origin + Int(position)
        let end = min(endByte,cursor+Int(count))
        do {
            while cursor < end {
                let base = (cursor/pageSize)*pageSize
                let data = try page(base)
                let offset = cursor - base
                let bytes = min(end-cursor,data.count-offset)
                guard bytes > 0 else { throw URLError(.badServerResponse) }
                data.copyBytes(to:pointer.advanced(by:Int(actual.pointee)).assumingMemoryBound(to:UInt8.self),
                               from:offset..<(offset+bytes))
                cursor += bytes
                actual.pointee += UInt32(bytes)
            }
            return noErr
        } catch {
            problem = error
            return kAudioFileUnspecifiedError
        }
    }

    // ExtAudioFile seeks in raw MP3 can scan from byte zero. Ask the stream
    // parser for a packet offset and start decoding two seconds early, so the
    // decoder has enough preceding packets to fill the MP3 bit reservoir.
    private func mp3Start(_ prefix:Data, at time:Double) -> (byte:Int,seconds:Double)? {
        guard time.isFinite, time >= 0, time < 1e8 else { return nil }
        var stream: AudioFileStreamID?
        let status = AudioFileStreamOpen(Unmanaged.passUnretained(self).toOpaque(), { _,_,_,_ in },
                                         { _,_,_,_,_ in },0,&stream)
        guard status == noErr, let stream else { return nil }
        defer { AudioFileStreamClose(stream) }
        let parsed = prefix.withUnsafeBytes {
            AudioFileStreamParseBytes(stream,UInt32($0.count),$0.baseAddress!,[])
        }
        guard parsed == noErr else { return nil }
        var description = AudioStreamBasicDescription()
        var length = UInt32(MemoryLayout.size(ofValue:description))
        guard AudioFileStreamGetProperty(stream,kAudioFileStreamProperty_DataFormat,&length,&description) == noErr,
              description.mFormatID == kAudioFormatMPEGLayer3, description.mSampleRate > 0,
              description.mSampleRate < 384_000, description.mFramesPerPacket > 0 else { return nil }
        var header: Int64 = 0
        length = UInt32(MemoryLayout.size(ofValue:header))
        guard AudioFileStreamGetProperty(stream,kAudioFileStreamProperty_DataOffset,&length,&header) == noErr,
              header >= 0, header < size else { return nil }
        if time < 32 { return (0,0) }
        let perSecond = description.mSampleRate / Double(description.mFramesPerPacket)
        let packet = Int64((time-2)*perSecond)
        var offset: Int64 = 0
        var flags: AudioFileStreamSeekFlags = []
        guard AudioFileStreamSeek(stream,packet,&offset,&flags) == noErr,
              offset > 0, offset < Int64(size)-header else { return nil }
        #if STREAM_CHECK
        print("MP3 streaming seek",header,offset,flags.rawValue)
        #endif
        return (Int(header+offset),Double(packet)/perSecond)
    }

    // The owner must keep this RangedAudio alive through AudioFileClose.
    func open(from time:Double) throws -> (file:AudioFileID,base:Double) {
        guard time.isFinite, time >= 0, time < 1e8 else { throw PodError.invalid("Invalid playback position.") }
        let prefix = try page(0)
        let slice = mp3Start(prefix,at:time)
        origin = slice?.byte ?? 0
        let requested = time - (slice?.seconds ?? 0)
        // MP3 decoders may scan for a packet table. Bound that work to one excerpt,
        // even for a multi-hour file. Layer III tops out at 320 kilobits per second.
        endByte = !fullEpisode && slice != nil ? min(size,origin + Int((requested + 34) * 40_000) + (origin == 0 ? pageSize:0)) : size
        var handle: AudioFileID?
        let ptr = Unmanaged.passUnretained(self).toOpaque()
        let status = AudioFileOpenWithCallbacks(ptr, { ptr,position,count,buffer,actual in
            let input = Unmanaged<RangedAudio>.fromOpaque(ptr).takeUnretainedValue()
            return input.copy(at:position,count:count,into:buffer,actual:actual)
        }, nil, { ptr in
            let input = Unmanaged<RangedAudio>.fromOpaque(ptr).takeUnretainedValue()
            return Int64(input.endByte - input.origin)
        }, nil, origin == 0 ? 0:kAudioFileMP3Type, &handle)
        do { try check() } catch {
            if let handle { AudioFileClose(handle) }
            throw error
        }
        guard status == noErr, let file = handle else {
            throw PodError.invalid("This file format can’t be filtered. You can still play the original.")
        }
        return (file,slice?.seconds ?? 0)
    }

    #if STREAM_CHECK
    var transferStats:(bytes:Int,cachedPages:Int) { (downloaded,pages.count) }
    #endif

    private func decode(from time:Double) throws -> (samples:[Float],offset:Double) {
        let (file,base) = try open(from:time)
        defer { AudioFileClose(file) }
        let requested = time-base
        let failed = PodError.invalid("This episode format can’t be previewed. You can still play the original.")
        func require(_ status:OSStatus) throws {
            try check()
            guard status == noErr else { throw failed }
        }
        var ref: ExtAudioFileRef?
        try require(ExtAudioFileWrapAudioFileID(file,false,&ref))
        guard let reader = ref else { throw failed }
        defer { ExtAudioFileDispose(reader) }
        var format = AudioStreamBasicDescription()
        var bytes = UInt32(MemoryLayout.size(ofValue:format))
        try require(ExtAudioFileGetProperty(reader,kExtAudioFileProperty_FileDataFormat,&bytes,&format))
        guard format.mSampleRate.isFinite, format.mSampleRate > 0, format.mSampleRate <= 384000 else { throw failed }
        var total: Int64 = 0
        bytes = UInt32(MemoryLayout.size(ofValue:total))
        if base == 0 {
            try require(ExtAudioFileGetProperty(reader,kExtAudioFileProperty_FileLengthFrames,&bytes,&total))
        }
        #if STREAM_CHECK
        print("Indexed",downloaded,"bytes at",format.mSampleRate, "frames",total)
        #endif
        let length = Double(total)/format.mSampleRate
        let offset = length > 0 && requested >= length-0.25 ? max(0,length-30) : max(0,requested)
        guard offset.isFinite && offset < 1e8, let conversion = AVAudioFormat(standardFormatWithSampleRate:16_000,channels:1) else { throw failed }
        var target = conversion.streamDescription.pointee
        try require(ExtAudioFileSetProperty(reader,kExtAudioFileProperty_ClientDataFormat,
                                           UInt32(MemoryLayout.size(ofValue:target)),&target))
        if offset > 0 { try require(ExtAudioFileSeek(reader,Int64(offset*format.mSampleRate))) }
        #if STREAM_CHECK
        print("Seek to",offset,"seconds used",downloaded,"bytes")
        #endif
        let limit = 30*16_000
        var samples = [Float](repeating:0,count:limit)
        var count = 0
        try samples.withUnsafeMutableBytes { storage in
            while count < limit {
                try check()
                var frames = UInt32(min(4096,limit-count))
                let buffer = AudioBuffer(mNumberChannels:1,mDataByteSize:frames*4,mData:storage.baseAddress!.advanced(by:count*4))
                var list = AudioBufferList(mNumberBuffers:1,mBuffers:buffer)
                try require(ExtAudioFileRead(reader,&frames,&list))
                if frames == 0 { break }
                count += Int(frames)
            }
        }
        guard count > 3200 else { throw PodError.invalid("This clip is too short. Choose an earlier point in the episode.") }
        samples.removeLast(limit-count)
        return (samples,offset + base)
    }
}

private final class RangePage: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let limit: Int
    let finished = DispatchSemaphore(value:0)
    private(set) var bytes = Data()
    private(set) var error: Error?
    init(limit:Int) { self.limit = limit }

    func urlSession(_ session:URLSession,task:URLSessionTask,willPerformHTTPRedirection response:HTTPURLResponse,
                    newRequest request:URLRequest,completionHandler:@escaping(URLRequest?)->Void) {
        guard let url = request.url, url.scheme == "https", url.user == nil, url.password == nil else {
            completionHandler(nil)
            return
        }
        var redirected = request
        redirected.setValue(task.originalRequest?.value(forHTTPHeaderField:"Range"),forHTTPHeaderField:"Range")
        redirected.setValue("identity",forHTTPHeaderField:"Accept-Encoding")
        completionHandler(redirected)
    }

    func urlSession(_ session:URLSession,dataTask:URLSessionDataTask,didReceive response:URLResponse,
                    completionHandler:@escaping(URLSession.ResponseDisposition)->Void) {
        if let http = response as? HTTPURLResponse, ![200,206].contains(http.statusCode) { error = PodError.http(http.statusCode) }
        else if response.expectedContentLength > limit { error = rangeError }
        completionHandler(error == nil ? .allow:.cancel)
    }

    func urlSession(_ session:URLSession,dataTask:URLSessionDataTask,didReceive data:Data) {
        guard bytes.count + data.count <= limit else { error = rangeError; dataTask.cancel(); return }
        bytes.append(data)
    }

    func urlSession(_ session:URLSession,task:URLSessionTask,didCompleteWithError error:Error?) {
        if self.error == nil { self.error = error }
        finished.signal()
    }
    private var rangeError: PodError { .invalid("This server doesn’t accept partial downloads. To listen without filtering, set Language filter to Off.") }
}

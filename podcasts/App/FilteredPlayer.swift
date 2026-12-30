import AVFoundation
import Foundation

// Only post-filter PCM is scheduled. A settings change takes effect exactly
// at the next unscheduled sample. Already queued audio covers model startup.
@MainActor final class FilteredPlayer {
    private weak var owner: Playback?
    private let worker: EpisodeWorker
    private let audio = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let pitch = AVAudioUnitTimePitch()
    private let silent: Bool
    private let offset: Double
    private var task: Task<Void,Never>?
    private var ticker: Task<Void,Never>?
    private var rate = 0
    private var completed = 0
    private var scheduled = 0
    private var rendered = 0
    private var renderOrigin = 0
    private var scheduledEnds = [Int]()
    private var buffered:Int { scheduledEnds.count }
    private var generation = 0
    private var changes = [(at:Int,filter:EpisodeFilter)]()
    private var requested:EpisodeFilter
    private var starts = [Int]()
    private var last = false
    private var active = false
    private var stopped = false
    private(set) var edits = 0
    private(set) var applied: EpisodeFilter?
    var switching:Bool { applied != nil && (applied != requested || changes.contains { $0.filter != requested }) }
    private(set) var length: Double
    private(set) var running = false
    var position: Double { offset + Double(rendered)/Double(max(1,rate)) }
    var secondsQueued: Double { Double(max(0,scheduled-rendered))/Double(max(1,rate)) }
    var primed: Bool { rate > 0 }
    var speed: Float {
        get { pitch.rate }
        set { pitch.rate = newValue }
    }

    init(owner:Playback,url:URL,from:Double,estimate:Double,filter:EpisodeFilter,silent:Bool) {
        self.owner = owner
        offset = from
        length = estimate
        self.silent = silent
        requested = filter
        worker = EpisodeWorker(url:url,from:from,estimate:estimate)
    }

    func change(to filter:EpisodeFilter) {
        guard !stopped, filter != requested else { return }
        task?.cancel()
        task = nil
        requested = filter
        if running { updateClock() }
        // At EOF there is no unscheduled block left. While paused, the new
        // configuration should be heard on the very first sample after Play.
        if !running || (last && rendered < scheduled) { discardQueue() }
        owner?.filteredProgress(self)
        pump()
    }

    private func discardQueue() {
        generation += 1
        ticker?.cancel()
        running = false
        if primed { node.stop(); audio.pause() }
        scheduled = rendered
        renderOrigin = rendered
        completed = rendered
        scheduledEnds.removeAll()
        changes.removeAll()
        starts.removeAll()
        applied = nil
        last = false
    }

    func resume() {
        guard !stopped else { return }
        active = true
        pump()
        startWhenReady()
    }

    func pause() {
        active = false
        if running { updateClock() }
        if primed { node.pause(); audio.pause() }
        running = false
        ticker?.cancel()
        ticker = nil
        if switching {
            task?.cancel()
            task = nil
            discardQueue()
            owner?.filteredProgress(self)
        }
    }

    func stop() {
        guard !stopped else { return }
        stopped = true
        active = false
        ticker?.cancel()
        task?.cancel()
        worker.remote?.cancel()
        if primed { node.stop(); audio.stop() }
        owner = nil
    }

    private func pump() {
        let target = max(4,min(8,Int(ceil(speed*4))))
        guard active, !stopped, !last, buffered < target, task == nil else { return }
        let filter = requested, start = scheduled
        let transcriptID = filter.engine == .speech ? owner?.transcriptID:nil
        task = Task { [weak self,worker] in
            do {
                let block = try await worker.next(filter,from:start,inspectSpeech:transcriptID != nil)
                try Task.checkCancellation()
                guard let self, !self.stopped else { return }
                self.task = nil
                try self.enqueue(block,filter:filter)
                if let transcriptID {
                    self.owner?.receiveSpeech(block.speechWindows,id:transcriptID,from:self)
                }
                self.startWhenReady()
                self.pump()
            } catch {
                guard let self, !self.stopped, !Task.isCancelled else { return }
                self.task = nil
                self.owner?.filteredFailed(self,error:error)
            }
        }
    }

    private func enqueue(_ block:ClearedBlock,filter:EpisodeFilter) throws {
        let buffer = try block.pcm()
        if !primed {
            rate = block.clock.rate
            audio.attach(node)
            audio.attach(pitch)
            audio.connect(node,to:pitch,format:buffer.format)
            audio.connect(pitch,to:audio.mainMixerNode,format:buffer.format)
            if silent { audio.mainMixerNode.outputVolume = 0 }
            audio.prepare()
        }
        guard scheduled == block.firstFrame, rate == block.clock.rate else {
            throw PodError.invalid("The episode clock changed. Press play to reload.")
        }
        starts.append(contentsOf:block.editStarts)
        if (changes.last?.filter ?? applied) != filter { changes.append((block.firstFrame,filter)) }
        scheduled = block.endFrame
        scheduledEnds.append(block.endFrame)
        last = block.final
        if last { length = offset + Double(scheduled)/Double(rate) }
        else if block.duration > 0 { length = max(block.duration,offset + Double(block.readThrough)/Double(rate)) }
        let end = block.endFrame, token = generation
        node.scheduleBuffer(buffer,completionCallbackType:.dataPlayedBack) { [weak self] _ in
            Task { @MainActor in self?.consumed(through:end,generation:token) }
        }
    }

    private func startWhenReady() {
        guard active, !running, !stopped, buffered >= 2 || last else { return }
        do {
            if !audio.isRunning { try audio.start() }
            node.play()
            running = true
            updateClock()
            ticker = Task { [weak self] in
                while !Task.isCancelled {
                    do { try await Task.sleep(for:.milliseconds(200)) } catch { break }
                    guard let self, self.running, !self.stopped else { break }
                    self.updateClock()
                }
            }
        } catch { owner?.filteredFailed(self,error:error) }
    }

    private func consumed(through end:Int,generation token:Int) {
        guard !stopped, token == generation, end > completed else { return }
        completed = end
        scheduledEnds.removeAll { $0 <= end }
        if buffered == 0 {
            running = false
            ticker?.cancel()
            if last {
                rendered = end
                updateClock()
                owner?.filteredEnded(self)
                return
            }
            // A slow connection can starve the queue. Freeze the media clock
            // during rebuffering instead of emitting unchecked bytes or skipping.
            node.stop()
            renderOrigin = completed
        }
        updateClock()
        pump()
        startWhenReady()
    }

    private func updateClock() {
        if running, let now = node.lastRenderTime, let stamp = node.playerTime(forNodeTime:now), stamp.isSampleTimeValid {
            rendered = max(rendered,min(scheduled,renderOrigin + Int(stamp.sampleTime)))
        }
        rendered = max(rendered,completed)
        while let next = changes.first, next.at <= rendered {
            applied = next.filter
            changes.removeFirst()
        }
        while let first = starts.first, first <= rendered {
            edits += 1
            starts.removeFirst()
        }
        owner?.filteredProgress(self)
    }
}

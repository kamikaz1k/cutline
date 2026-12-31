import Foundation
import Observation

@MainActor
@Observable final class Library {
    private struct Shelf: Codable {
        var follows = [Podcast]()
        var saved = [QueueItem]()
        var links = [SourceLink]()
        var progress = [Receipt]()
    }

    // Persist one snapshot, but observe each collection independently.
    private(set) var following = [Podcast]()
    private(set) var saved = [QueueItem]()
    private(set) var links = [SourceLink]()
    private(set) var recent = [Receipt]()
    private(set) var chart: [Podcast] = []
    private(set) var trending = false
    private(set) var popular = false
    private(set) var refreshError: String?
    private(set) var latest: [QueueItem] = []
    private(set) var checkingFeeds = false
    var saveError: String?
    @ObservationIgnored private var lastRefresh: Date?
    @ObservationIgnored private var feeds = [String:(Date,Feed)]()
    @ObservationIgnored private var pending = [String:Task<Feed,Error>]()
    @ObservationIgnored private var updates = [String:[QueueItem]]()
    @ObservationIgnored private var available = true
    private let url: URL

    init(file: URL? = nil) {
        let root = FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0]
        url = file ?? root.appendingPathComponent("CutlineShelf-v1.json")
        do {
            if let data = try? Data(contentsOf:root.appendingPathComponent("Charts-v1.json")),
               let cache = try? JSONDecoder().decode([Podcast].self, from:data) { chart = cache; popular = !chart.isEmpty }
            if FileManager.default.fileExists(atPath:url.path) {
                let shelf = try JSONDecoder().decode(Shelf.self,from:Data(contentsOf:url))
                following = shelf.follows
                saved = shelf.saved
                links = shelf.links
                recent = shelf.progress
            }
        } catch {
            available = false
            saveError = "Couldn’t read your library. It won’t be overwritten. Unlock the phone and reopen Cutline Pods."
        }
    }

    func receipt(_ item: QueueItem) -> Receipt? { recent.first { $0.id == item.id } }
    func follows(_ show: Podcast) -> Bool { following.contains { $0.sameShow(as:show) } }
    func saved(_ item: QueueItem) -> Bool { saved.contains { $0.id == item.id } }
    func saved(_ link: SourceLink) -> Bool { links.contains { $0.id == link.id } }

    @discardableResult private func persist() -> Bool {
        guard available else { return false }
        do {
            try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true)
            let shelf = Shelf(follows:following,saved:saved,links:links,progress:recent)
            try JSONEncoder().encode(shelf).write(to:url,options:[.atomic,.completeFileProtectionUntilFirstUserAuthentication])
            return true
        } catch {
            saveError = "Changes are only in memory. Check available storage and try again."
            return false
        }
    }

    func toggle(_ show: Podcast) {
        if follows(show) {
            for item in following where item.sameShow(as: show) { updates[item.id] = nil }
            following.removeAll { $0.sameShow(as:show) }
        } else {
            following.insert(show,at:0)
            if let current = feeds[show.id]?.1 { rememberLatest(current, for:show) }
        }
        assembleLatest()
        lastRefresh = nil
        persist()
    }

    func toggle(_ item:QueueItem) {
        if saved(item) { saved.removeAll { $0.id == item.id } }
        else { saved.insert(item,at:0) }
        persist()
    }

    func toggle(_ link:SourceLink) {
        if saved(link) { links.removeAll { $0.id == link.id } }
        else { links.insert(link,at:0) }
        persist()
    }

    // Acknowledge shared items only after the shelf is safely on disk.
    func importLinks(_ incoming:[SourceLink]) -> Bool {
        guard available else { return false }
        var merged = links
        for link in incoming {
            if let i = merged.firstIndex(where:{ $0.id == link.id }) {
                let existing = merged.remove(at:i)
                merged.insert(existing,at:0)
            } else { merged.insert(link,at:0) }
        }
        if merged != links { links = merged }
        return persist()
    }

    func enrich(_ link:SourceLink) async {
        guard links.contains(where:{ $0.id == link.id && $0.title.isEmpty }) else { return }
        let result = await Directory.shared.metadata(link)
        guard !result.title.isEmpty,
              let i = links.firstIndex(where:{ $0.id == link.id && $0.title.isEmpty }) else { return }
        links[i] = result
        persist()
    }

    func record(_ item:QueueItem, at seconds:Double, duration:Double, finished:Bool = false) {
        guard seconds.isFinite, seconds >= 0, !item.isExample else { return }
        let length = duration.isFinite && duration > 0 ? duration : item.episode.duration ?? 0
        let value = Receipt(item:item,seconds:seconds,duration:length,date:Date(),finished:finished)
        if let last = recent.first, last.item == item, last.seconds == seconds,
           last.duration == length, last.finished == finished { return }
        recent = [value] + recent.lazy.filter { $0.id != item.id }.prefix(99)
        persist()
    }

    func clearHistory() { recent.removeAll(); persist() }

    func loadCharts(force:Bool = false) async {
        guard !trending else { return }
        if !force && !chart.isEmpty && chartLoaded { return }
        trending = true
        defer { trending = false }
        do {
            let items = try await Directory.shared.charts()
            if chart != items { chart = items }
            popular = true
            chartLoaded = true
            let path = url.deletingLastPathComponent()
            try? FileManager.default.createDirectory(at:path,withIntermediateDirectories:true)
            try? JSONEncoder().encode(items).write(to:path.appendingPathComponent("Charts-v1.json"),options:.atomic)
        } catch {
            if chart.isEmpty { chart = Podcast.starter; popular = false }
        }
    }
    @ObservationIgnored private var chartLoaded = false

    func cached(_ show:Podcast) -> Feed? { feeds[show.id]?.1 }

    func load(_ show:Podcast, force: Bool = false) async throws -> Feed {
        if !force, let (when,feed) = feeds[show.id], Date().timeIntervalSince(when) < 900 { return feed }
        if let task = pending[show.id] { return try await task.value }
        let task = Task { try await Directory.shared.read(show) }
        pending[show.id] = task
        defer { pending[show.id] = nil }
        let feed = try await task.value
        if feeds.count >= 30, let oldest = feeds.min(by:{ $0.value.0 < $1.value.0 }) { feeds[oldest.key] = nil }
        feeds[show.id] = (Date(), feed)
        feeds[feed.show.id] = (Date(),feed)
        if let followed = following.first(where:{ $0.sameShow(as:feed.show) }) {
            rememberLatest(feed,for:followed)
            if !checkingFeeds || latest.isEmpty { assembleLatest() }
        }
        return feed
    }

    func refresh(force: Bool = false) async {
        guard !checkingFeeds, !following.isEmpty else { return }
        if !force, let lastRefresh, Date().timeIntervalSince(lastRefresh) < 900 { return }
        checkingFeeds = true
        refreshError = nil
        defer { assembleLatest(); checkingFeeds = false }
        var failed = 0
        for item in following {
            if Task.isCancelled { return }
            do { _ = try await load(item,force:force) }
            catch { failed += 1 }
        }
        if failed > 0 { refreshError = "Couldn’t refresh \(failed) of your shows. Pull to retry." }
        else { lastRefresh = Date() }
    }

    private func rememberLatest(_ feed:Feed, for show: Podcast) {
        updates[show.id] = feed.episodes.prefix(4).map { QueueItem(show:feed.show,episode:$0) }
    }
    private func assembleLatest() {
        let items = Array(updates.values.flatMap { $0 }.sorted { a,b in
            let left = a.episode.date ?? .distantPast
            let right = b.episode.date ?? .distantPast
            return left == right ? a.id < b.id : left > right
        }.prefix(32))
        if items != latest { latest = items }
    }
}

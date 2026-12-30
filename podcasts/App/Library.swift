import Foundation
import Combine

@MainActor
final class Library: ObservableObject {
    private struct Shelf: Codable {
        var follows = [Podcast]()
        var saved = [QueueItem]()
        var links = [SourceLink]()
        var progress = [Receipt]()
    }

    @Published private var shelf = Shelf()
    @Published private(set) var chart: [Podcast] = []
    @Published private(set) var trending = false
    @Published private(set) var popular = false
    @Published private(set) var refreshError: String?
    @Published private(set) var latest: [QueueItem] = []
    @Published private(set) var checkingFeeds = false
    @Published var saveError: String?
    private var lastRefresh: Date?
    private var feeds = [String:(Date,Feed)]()
    private var pending = [String:Task<Feed,Error>]()
    private var updates = [String:[QueueItem]]()
    private var available = true
    private let url: URL

    init(file: URL? = nil) {
        let root = FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0]
        url = file ?? root.appendingPathComponent("CutlineShelf-v1.json")
        do {
            if let data = try? Data(contentsOf:root.appendingPathComponent("Charts-v1.json")),
               let cache = try? JSONDecoder().decode([Podcast].self, from:data) { chart = cache; popular = !chart.isEmpty }
            if FileManager.default.fileExists(atPath:url.path) {
                shelf = try JSONDecoder().decode(Shelf.self,from:Data(contentsOf:url))
            }
        } catch {
            available = false
            saveError = "Couldn’t read your library. It won’t be overwritten. Unlock the phone and reopen Cutline Pods."
        }
    }

    var following:[Podcast] { shelf.follows }
    var saved:[QueueItem] { shelf.saved }
    var links:[SourceLink] { shelf.links }
    var recent:[Receipt] { shelf.progress }
    func receipt(_ item: QueueItem) -> Receipt? { shelf.progress.first { $0.id == item.id } }
    func follows(_ show: Podcast) -> Bool { following.contains { $0.sameShow(as:show) } }
    func saved(_ item: QueueItem) -> Bool { saved.contains { $0.id == item.id } }
    func saved(_ link: SourceLink) -> Bool { links.contains { $0.id == link.id } }

    private func persist() {
        guard available else { return }
        do {
            try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true)
            try JSONEncoder().encode(shelf).write(to:url,options:[.atomic,.completeFileProtectionUntilFirstUserAuthentication])
        } catch { saveError = "Changes are only in memory. Check available storage and try again." }
    }

    func toggle(_ show: Podcast) {
        if follows(show) {
            for item in following where item.sameShow(as: show) { updates[item.id] = nil }
            shelf.follows.removeAll { $0.sameShow(as:show) }
        } else {
            shelf.follows.insert(show,at:0)
            if let current = feeds[show.id]?.1 { rememberLatest(current, for:show) }
        }
        assembleLatest()
        lastRefresh = nil
        persist()
    }

    func toggle(_ item:QueueItem) {
        if saved(item) { shelf.saved.removeAll { $0.id == item.id } }
        else { shelf.saved.insert(item,at:0) }
        persist()
    }

    func toggle(_ link:SourceLink) {
        if saved(link) { shelf.links.removeAll { $0.id == link.id } }
        else { shelf.links.insert(link,at:0) }
        persist()
    }

    func record(_ item:QueueItem, at seconds:Double, duration:Double, finished:Bool = false) {
        guard seconds.isFinite, seconds >= 0, !item.isExample else { return }
        let length = duration.isFinite && duration > 0 ? duration : item.episode.duration ?? 0
        let value = Receipt(item:item,seconds:seconds,duration:length,date:Date(),finished:finished)
        shelf.progress.removeAll { $0.id == item.id }
        shelf.progress.insert(value,at:0)
        if shelf.progress.count > 100 { shelf.progress.removeLast(shelf.progress.count - 100) }
        persist()
    }

    func clearHistory() { shelf.progress.removeAll(); persist() }

    func loadCharts(force:Bool = false) async {
        guard !trending else { return }
        if !force && !chart.isEmpty && chartLoaded { return }
        trending = true
        defer { trending = false }
        do {
            let items = try await Directory.shared.charts()
            chart = items
            popular = true
            chartLoaded = true
            let path = url.deletingLastPathComponent()
            try? FileManager.default.createDirectory(at:path,withIntermediateDirectories:true)
            try? JSONEncoder().encode(items).write(to:path.appendingPathComponent("Charts-v1.json"),options:.atomic)
        } catch {
            if chart.isEmpty { chart = Podcast.starter; popular = false }
        }
    }
    private var chartLoaded = false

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
            assembleLatest()
        }
        return feed
    }

    func refresh(force: Bool = false) async {
        guard !checkingFeeds, !following.isEmpty else { return }
        if !force, let lastRefresh, Date().timeIntervalSince(lastRefresh) < 900 { return }
        checkingFeeds = true
        refreshError = nil
        defer { checkingFeeds = false }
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
        latest = Array(updates.values.flatMap { $0 }.sorted { a,b in
            (a.episode.date ?? .distantPast) > (b.episode.date ?? .distantPast)
        }.prefix(32))
    }
}

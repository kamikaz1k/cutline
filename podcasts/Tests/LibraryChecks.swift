import Foundation

@main struct LibraryChecks {
    @MainActor static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString,isDirectory:true)
        defer { try? FileManager.default.removeItem(at:root) }
        let file = root.appendingPathComponent("shelf.json")
        let first = Library(file:file)
        let show = Podcast.starter[0]
        var alias = show
        alias.feed = URL(string:"https://feeds.npr.org/510289/podcast.xml/")
        let link = SourceLink(kind:.video,code:"UF8uR6Z6KLc",title:"Talk",author:"Stanford")
        let episode = Episode(id:"123",title:"Spoken word",audio:URL(string:"https://example.net/test.mp3")!,duration:5000)
        let item = QueueItem(show:show,episode:episode)
        first.toggle(show)
        first.toggle(link)
        first.toggle(item)
        first.record(item,at:211.4,duration:5000)
        first.record(item,at:404.25,duration:5000)
        first.record(.example,at:4,duration:23)
        precondition(first.saveError == nil)
        let second = Library(file:file)
        precondition(second.following.count == 1 && second.follows(alias))
        precondition(second.saved(link) && second.saved(item) && second.recent.count == 1)
        precondition(second.receipt(item)?.seconds == 404.25 && second.receipt(item)?.finished == false)
        second.record(item,at:5000,duration:5000,finished:true)
        let third = Library(file:file)
        precondition(third.receipt(item)?.finished == true)
        third.clearHistory()
        let fourth = Library(file:file)
        precondition(fourth.recent.isEmpty && fourth.follows(show) && fourth.saved(item) && fourth.saved(link))
        fourth.toggle(alias)
        fourth.toggle(item)
        fourth.toggle(link)
        let empty = Library(file:file)
        precondition(empty.following.isEmpty && empty.saved.isEmpty && empty.links.isEmpty)
        let broken = Data("malformed library".utf8)
        try broken.write(to:file)
        let unreadable = Library(file:file)
        precondition(unreadable.saveError != nil)
        unreadable.toggle(show)
        let unchanged = try Data(contentsOf:file)
        precondition(unchanged == broken)
        print("PASS • Offline follows, duplicate aliases, saved episodes, provider links, resume, history clearing and recovery")
    }
}

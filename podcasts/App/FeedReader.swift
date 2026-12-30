import Foundation
#if canImport(FoundationXML)
import FoundationXML
#endif

// One parser per request. Parse RSS and Atom without retaining every episode's source markup.
final class FeedReader: NSObject, XMLParserDelegate {
    private struct Item {
        var id = "", title = "", summary = ""
        var duration: Double?
        var date: Date?
        var explicit = false
        var audio: URL?
        var cover: URL?
    }

    private let address: URL
    private var show: Podcast
    private var root = ""
    private var fields: [(tag: String, text: String)] = []
    private var item: Item?
    private var seen = Set<String>()
    private var streams = Set<URL>()
    private var episodes: [Episode] = []
    private var reachedLimit = false
    private var invalid = false
    private lazy var dates: [DateFormatter] = [
        "EEE, d MMM yyyy HH:mm:ss Z", "EEE, d MMM yyyy HH:mm Z", "d MMM yyyy HH:mm:ss Z",
        "yyyy-MM-dd'T'HH:mm:ssXXXXX", "yyyy-MM-dd'T'HH:mm:ss.SSSXXXXX", "yyyy-MM-dd"
    ].map { format in
        let f = DateFormatter()
        f.locale = Locale(identifier:"en_US_POSIX")
        f.timeZone = TimeZone(secondsFromGMT:0)
        f.dateFormat = format
        return f
    }

    init(address: URL, original: Podcast?) {
        self.address = address
        self.show = original ?? Podcast(title:"", author:"", feed:address)
        self.show.feed = original?.feed ?? address
    }

    func parse(_ data: Data) throws -> Feed {
        guard data.count <= 20 * 1024 * 1024 else { throw PodError.tooLarge }
        let parser = XMLParser(data:data)
        parser.shouldResolveExternalEntities = false
        parser.externalEntityResolvingPolicy = .never
        parser.delegate = self
        let parsed = parser.parse()
        try Task.checkCancellation()
        guard (parsed || reachedLimit), !invalid, ["rss", "feed", "rdf:rdf"].contains(root) else {
            throw PodError.invalid("This address didn’t return a podcast feed. Paste the RSS link from the show’s website.")
        }
        guard !episodes.isEmpty else { throw PodError.noEpisodes }
        if show.title.isEmpty { show.title = address.host ?? "Podcast" }
        if show.author.isEmpty { show.author = address.host ?? "" }
        if show.cover == nil { show.cover = episodes.first?.cover }
        if episodes.allSatisfy({$0.date != nil}) {
            episodes.sort { ($0.date ?? .distantPast) > ($1.date ?? .distantPast) }
        }
        return Feed(show:show,episodes:episodes)
    }

    static func seconds(_ value: String) -> Double? {
        let parts = value.split(separator:":", omittingEmptySubsequences:false)
        guard (1...3).contains(parts.count) else { return nil }
        var seconds = 0.0
        for p in parts {
            guard let n = Double(p), n.isFinite, n >= 0 else { return nil }
            seconds = seconds * 60 + n
        }
        return seconds > 0 && seconds < 864000 ? seconds : nil
    }

    func parser(_ parser: XMLParser, didStartElement elementName: String, namespaceURI: String?,
                qualifiedName qName: String?, attributes attrs: [String:String] = [:]) {
        let tag = elementName.lowercased()
        if fields.isEmpty { root = tag }
        guard fields.count < 60, !Task.isCancelled else { invalid = true; parser.abortParsing(); return }
        let parent = fields.last?.tag
        fields.append((tag,""))
        if ["item","entry"].contains(tag) && ["channel","feed","rdf:rdf"].contains(parent ?? "") {
            item = Item()
        }
        if tag == "itunes:image" || tag == "media:thumbnail" {
            let url = URL.web(attrs["href"] ?? attrs["url"],relativeTo:address)
            if item != nil { if let url { item?.cover = url } }
            else if parent == "channel" || parent == "feed" { show.cover = url ?? show.cover }
        }
        if tag == "itunes:category" && item == nil && show.genre == nil { show.genre = attrs["text"] }
        if item != nil && (tag == "enclosure" || tag == "media:content" ||
                           (tag == "link" && attrs["rel"] == "enclosure")) {
            let mime = attrs["type"]?.lowercased() ?? ""
            guard let url = URL.web(attrs["url"] ?? attrs["href"],relativeTo:address) else { return }
            let audio = mime.hasPrefix("audio/") || attrs["medium"] == "audio" ||
                ["m4a","mp3","aac","wav","m4b","aif","flac","ogg","opus","mp4","m3u8"].contains(url.pathExtension.lowercased())
            if item?.audio == nil && (audio || (tag != "media:content" && (mime.isEmpty || mime == "application/octet-stream"))) {
                item?.audio = url
            }
        }
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) {
        guard let field = fields.indices.last, fields[field].text.utf8.count < 16384 else { return }
        fields[field].text += string.utf8.count > 16384 ? String(decoding:string.utf8.prefix(16384), as:UTF8.self) : string
    }

    func parser(_ parser: XMLParser, foundCDATA CDATABlock: Data) {
        self.parser(parser, foundCharacters: String(decoding: CDATABlock.prefix(16_384), as: UTF8.self))
    }

    func parser(_ parser: XMLParser, didEndElement elementName: String, namespaceURI: String?, qualifiedName qName: String?) {
        guard let field = fields.popLast() else { return }
        let value = field.text.trimmed, tag = field.tag
        let parent = fields.last?.tag ?? ""
        if tag == "item" || tag == "entry" {
            if let entry = item, let audio = entry.audio,
               seen.insert(entry.id.nonempty ?? audio.absoluteString).inserted, streams.insert(audio).inserted {
                let id = entry.id.nonempty ?? audio.absoluteString
                episodes.append(Episode(id:id, title:entry.title.nonempty ?? "Episode \(episodes.count + 1)",
                                        detail:entry.summary, cover:entry.cover, audio:audio, date:entry.date,
                                        duration:entry.duration, explicit:entry.explicit))
            }
            item = nil
            if episodes.count >= 200 { reachedLimit = true; parser.abortParsing() }
            return
        }
        guard !value.isEmpty else { return }
        if item != nil, ["item","entry"].contains(parent) {
            switch tag {
            case "title": item?.title = String(value.readable.prefix(350))
            case "itunes:title" where item?.title.isEmpty == true: item?.title = String(value.readable.prefix(350))
            case "id","guid": item?.id = String(value.prefix(1024))
            case "description","summary","itunes:summary","content","content:encoded":
                if item?.summary.isEmpty == true { item?.summary = String(value.readable.prefix(1400)) }
            case "itunes:duration","duration": item?.duration = Self.seconds(value)
            case "itunes:explicit": item?.explicit = ["yes","true","explicit","1"].contains(value.lowercased())
            case "pubdate","published","updated","dc:date":
                if item?.date == nil { item?.date = dates.lazy.compactMap { $0.date(from:value) }.first }
            default: break
            }
        } else if item == nil {
            if parent == "image" && tag == "url" && show.cover == nil { show.cover = URL.web(value,relativeTo:address) }
            if parent == "author" && tag == "name" && show.author.isEmpty { show.author = value.readable }
            if ["channel","feed"].contains(parent) {
                switch tag {
                case "title": show.title = String(value.readable.prefix(250))
                case "itunes:author","dc:creator": show.author = String(value.readable.prefix(250))
                case "logo","icon": show.cover = URL.web(value,relativeTo:address) ?? show.cover
                case "description","itunes:summary","subtitle":
                    if show.summary.isEmpty { show.summary = String(value.readable.prefix(900)) }
                default: break
                }
            }
        }
        if let i = fields.indices.last, ["description","summary","content","content:encoded","title"].contains(parent),
           fields[i].text.utf8.count < 16384 {
            fields[i].text += " " + value + " "
        }
    }
}

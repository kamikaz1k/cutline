import Foundation

enum PodError: LocalizedError {
    case invalid(String)
    case http(Int)
    case noEpisodes
    case tooLarge

    var errorDescription: String? {
        switch self {
        case .invalid(let message): return message
        case .http(429): return "Too many requests. Wait a minute and try again."
        case .http(401), .http(403): return "Access was denied. Check the link or your connection settings."
        case .http(let code): return "The provider returned HTTP \(code). Try again later."
        case .noEpisodes: return "This feed has no playable audio episodes. Check the feed address."
        case .tooLarge: return "This feed is too large to open. Try another podcast link."
        }
    }
}

extension String {
    var trimmed: String { trimmingCharacters(in: .whitespacesAndNewlines) }
    var nonempty: String? { trimmed.isEmpty ? nil : trimmed }
    // Descriptions are plain text throughout. No HTML from a feed is executed in a web view.
    var readable: String {
        var value = self
        for (entity, replacement) in [("&nbsp;"," "), ("&amp;","&"), ("&#39;","’"), ("&apos;","’"),
                                      ("&#x27;","’"), ("&quot;","\""), ("&lt;","<"), ("&gt;",">")] {
            value = value.replacingOccurrences(of: entity, with: replacement)
        }
        return value.replacingOccurrences(of: "<[^>]{0,2048}>", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression).trimmed
    }
    func pathSegment() -> String {
        addingPercentEncoding(withAllowedCharacters: .alphanumerics.union(CharacterSet(charactersIn: "-._~"))) ?? ""
    }
}

extension URL {
    static func web(_ address: String?, relativeTo base: URL? = nil) -> URL? {
        guard let input = address?.nonempty,
              let resolved = URL(string: input, relativeTo: base)?.absoluteURL,
              var c = URLComponents(url: resolved, resolvingAgainstBaseURL: false),
              let scheme = c.scheme?.lowercased(), ["https","http"].contains(scheme),
              c.host?.nonempty != nil, c.user == nil, c.password == nil else { return nil }
        c.scheme = "https"
        if c.port == 80 { c.port = nil }
        c.fragment = nil
        return c.url
    }

    static func endpoint(_ base: String, _ query: [(String,String)]) -> URL {
        var c = URLComponents(string: base)!
        c.queryItems = query.map(URLQueryItem.init)
        c.percentEncodedQuery = c.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        return c.url!
    }

    // Preserve the original signed query when requesting a feed, and deduplicate trailing slash aliases.
    var feedKey: String {
        var c = URLComponents(url: self, resolvingAgainstBaseURL: false)
        c?.fragment = nil
        let host = c?.host?.lowercased()
        c?.host = host
        if c?.port == 443 { c?.port = nil }
        if var path = c?.percentEncodedPath, path.hasSuffix("/") {
            path.removeLast()
            c?.percentEncodedPath = path
        }
        return c?.string ?? absoluteString
    }
}

struct Podcast: Codable, Hashable, Identifiable {
    var title: String
    var author: String
    var cover: URL?
    var feed: URL?
    var appleID: String?
    var genre: String?
    var summary = ""
    var id: String { feed?.feedKey ?? "apple:" + (appleID ?? title) }

    func sameShow(as other: Podcast) -> Bool {
        id == other.id || (appleID != nil && appleID == other.appleID)
    }

    static let starter = [
        Podcast(title:"Planet Money", author:"NPR", feed: URL(string:"https://feeds.npr.org/510289/podcast.xml"), appleID:"290783428", genre:"Business"),
        Podcast(title:"99% Invisible", author:"Roman Mars", feed: URL(string:"https://feeds.simplecast.com/BqbsxVfO"), appleID:"394775318", genre:"Design"),
        Podcast(title:"The Indicator from Planet Money", author:"NPR", feed: URL(string:"https://feeds.npr.org/510325/podcast.xml"), appleID:"1320118593", genre:"Business"),
        Podcast(title:"Short Wave", author:"NPR", feed: URL(string:"https://feeds.npr.org/510351/podcast.xml"), appleID:"1482575855", genre:"Science"),
    ]
}

struct Episode: Codable, Hashable, Identifiable {
    let id: String
    let title: String
    var detail = ""
    var cover: URL?
    let audio: URL
    var date: Date?
    var duration: Double?
    var explicit = false

    static let example = Episode(id: "cutline-sample", title:"Filter sound check",
                                 detail:"A short synthetic recording with explicit language.",
                                 audio: URL(string: "cutlinepods://example")!, duration: 23.555, explicit:true)
}

struct QueueItem: Codable, Hashable, Identifiable {
    var show: Podcast
    var episode: Episode
    var id: String { show.id + "\u{1f}" + episode.id }
    var cover: URL? { episode.cover ?? show.cover }
    var isExample: Bool { episode.audio.scheme == "cutlinepods" }
    var isPodcastMix:Bool { isExample && episode.audio.host == "podcast-mix" }
    static var hasPodcastMix:Bool {
        podcastMix.mediaURL.isFileURL && Bundle.main.url(forResource:"PodcastSources",withExtension:"txt") != nil
    }
    var mediaURL: URL {
        guard isExample else { return episode.audio }
        let name = isPodcastMix ? "PodcastMix":"Example"
        return Bundle.main.url(forResource:name, withExtension:"wav") ?? episode.audio
    }
    static let example = QueueItem(show: Podcast(title:"Cutline Lab", author:"Speech preview"), episode: .example)
    static let podcastMix = QueueItem(
        show: Podcast(title:"Cutline Lab",author:"NaturalVoices"),
        episode: Episode(id:"cutline-real-mix",title:"Real podcast mix",
                         detail:"Twelve short excerpts from different shows. Eight contain explicit words and four contain similar-sounding clean words. Switch between Bleep, Mute and Off as you listen. See Settings for recording credits.",
                         audio: URL(string:"cutlinepods://podcast-mix")!,duration:50.97,explicit:true))
}

struct Feed: Codable, Sendable, Equatable {
    var show: Podcast
    var episodes: [Episode]
}

struct Receipt: Codable, Identifiable {
    var item: QueueItem
    var seconds: Double
    var duration: Double
    var date: Date
    var finished: Bool
    var id: String { item.id }
}

enum Provider: String, CaseIterable, Codable, Identifiable {
    case rss = "Podcasts", youtube = "YouTube", spotify = "Spotify"
    var id: String { rawValue }
    var symbol: String {
        switch self { case .rss: return "dot.radiowaves.left.and.right"; case .youtube: return "play.rectangle.fill"; case .spotify: return "hifispeaker.fill" }
    }
    func searchURL(_ term: String) -> URL {
        switch self {
        case .rss: return .endpoint("https://podcasts.apple.com/search", [("term",term)])
        case .youtube: return .endpoint("https://www.youtube.com/results", [("search_query",term)])
        case .spotify: return URL(string:"https://open.spotify.com/search/" + term.pathSegment() + "/podcasts")!
        }
    }
}

struct SourceLink: Codable, Hashable, Identifiable {
    enum Kind: String, Codable { case video, playlist, episode, show }
    let kind: Kind
    let code: String
    var title = ""
    var author = ""
    var cover: URL?
    var id: String { "\(kind.rawValue):\(code)" }
    var provider: Provider { kind == .video || kind == .playlist ? .youtube : .spotify }
    var name: String { title.nonempty ?? "\(provider.rawValue) \(kind.rawValue)" }
    var url: URL {
        switch kind {
        case .video: return .endpoint("https://www.youtube.com/watch", [("v",code)])
        case .playlist: return .endpoint("https://www.youtube.com/playlist", [("list",code)])
        case .episode, .show: return URL(string:"https://open.spotify.com/\(kind.rawValue)/\(code)")!
        }
    }
    var spotifyURI: String { "spotify:\(kind.rawValue):\(code)" }

    static func valid(_ kind: Kind, _ id: String) -> Bool {
        let rule: String
        switch kind {
        case .video: rule = "^[A-Za-z0-9_-]{11}$"
        case .playlist: rule = "^[A-Za-z0-9_-]{10,128}$"
        case .episode, .show: rule = "^[a-zA-Z0-9]{22}$"
        }
        return id.range(of: rule, options: .regularExpression) != nil && id == id.trimmed
    }
}

enum EntryLink: Equatable {
    case feed(URL)
    case apple(String, String?)
    case source(SourceLink)

    // Plain search text has no link result. Malformed links stay out of catalog searches.
    static func detect(_ input: String) -> Result<EntryLink,Error>? {
        let raw = input.trimmed
        let lower = raw.lowercased()
        let explicit = lower.contains("://") || lower.hasPrefix("spotify:") || lower.contains(" spotify:")
        let host = lower.prefix { $0 != "/" && $0 != "?" && $0 != "#" }
        let bare = !raw.contains(where: \.isWhitespace) && host.contains(".") &&
            (host.count < raw.count || lower.hasPrefix("www.") || lower.hasSuffix(".spotify.com") ||
             ["spotify.com","youtu.be","youtube.com","podcasts.apple.com"].contains(lower))
        guard explicit || bare else { return nil }
        return Result { try parse(raw) }
    }

    static func parse(_ input: String) throws -> EntryLink {
        let hint = PodError.invalid("Paste an RSS feed, Apple Podcasts link, YouTube video or playlist, or Spotify show or episode.")
        let spotifyHint = PodError.invalid("Paste a Spotify show or episode link. Music tracks and playlists aren’t supported.")
        var raw = input.trimmed
        guard !raw.isEmpty, raw.count < 4096 else { throw hint }
        // Share sheets sometimes include a title alongside the URL.
        if raw.contains(where: \.isWhitespace) {
            let links = raw.split(whereSeparator: \.isWhitespace).filter { part in
                let value = part.lowercased()
                return value.contains("://") || (value.hasPrefix("spotify:") && value != "spotify:")
            }
            guard links.count == 1, let link = links.first else { throw hint }
            raw = String(link)
        }
        if raw.lowercased().hasPrefix("spotify:") {
            let parts = raw.prefix { $0 != "?" && $0 != "#" }.split(separator:":",omittingEmptySubsequences:false)
            guard parts.count == 3, let kind = SourceLink.Kind(rawValue:parts[1].lowercased()),
                  kind == .episode || kind == .show, SourceLink.valid(kind,String(parts[2])) else { throw spotifyHint }
            return .source(SourceLink(kind:kind,code:String(parts[2])))
        }
        for scheme in ["feed://","podcast://","itpc://"] where raw.lowercased().hasPrefix(scheme) {
            raw = "https://" + raw.dropFirst(scheme.count)
        }
        if !raw.contains("://"), raw.contains("."), !raw.contains(" ") { raw = "https://" + raw }
        guard let url = URL.web(raw), let host = url.host?.lowercased(),
              let c = URLComponents(url: url, resolvingAgainstBaseURL: true) else { throw hint }
        let path = url.pathComponents.filter { $0 != "/" }
        let query = { (name: String) in c.queryItems?.first(where: { $0.name == name })?.value }
        func source(_ kind: SourceLink.Kind, _ value: String?) throws -> EntryLink {
            guard let value, SourceLink.valid(kind,value) else {
                if kind == .show || kind == .episode { throw spotifyHint }
                throw PodError.invalid("Paste a YouTube video or playlist link.")
            }
            return .source(SourceLink(kind:kind,code:value))
        }
        switch host {
        case "podcasts.apple.com", "itunes.apple.com":
            guard let value = path.last, value.hasPrefix("id"), value.dropFirst(2).allSatisfy(\.isNumber),
                  value.count > 2, query("i").map({ !$0.isEmpty && $0.allSatisfy(\.isNumber) }) ?? true else {
                throw PodError.invalid("Paste an Apple Podcasts show or episode link.")
            }
            return .apple(String(value.dropFirst(2)), query("i"))
        case "youtu.be", "www.youtu.be":
            return try source(.video,path.first)
        case "youtube.com","www.youtube.com","m.youtube.com","music.youtube.com","www.youtube-nocookie.com":
            if path.first == "playlist" || (query("v") == nil && query("list") != nil) {
                return try source(.playlist,query("list"))
            }
            if path.count > 1 && ["embed","live","shorts","v"].contains(path[0]) {
                return try source(.video,path[1])
            }
            return try source(.video,query("v"))
        case "open.spotify.com","play.spotify.com","spotify.com","www.spotify.com":
            guard path.count >= 2, let kind = SourceLink.Kind(rawValue:path[path.count-2]),
                  kind == .episode || kind == .show else { throw spotifyHint }
            return try source(kind,path.last)
        case "spotify.link","spotify.app.link","spoti.fi":
            throw PodError.invalid("Open this short link in Spotify, then copy the full show or episode link from open.spotify.com.")
        default: return .feed(url)
        }
    }
}

enum ClockText {
    static func duration(_ seconds: Double?) -> String {
        guard let seconds, seconds.isFinite, seconds > 0, seconds < 1e8 else { return "" }
        if seconds < 60 { return "\(max(1,Int(seconds.rounded()))) sec" }
        let m = max(1, Int((seconds / 60).rounded()))
        if m < 60 { return "\(m) min" }
        return "\(m / 60) hr" + (m % 60 > 0 ? " \(m % 60) min" : "")
    }
    static func time(_ t: Double) -> String {
        let s = (t.isFinite && t > 0 && t < 1e8) ? Int(t) : 0
        return s >= 3600 ? String(format:"%d:%02d:%02d",s/3600,s/60 % 60,s%60) : String(format:"%d:%02d",s/60,s%60)
    }
}

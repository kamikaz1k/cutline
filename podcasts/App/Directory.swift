import Foundation

// Bound the download before parsing. Only metadata requests use this loader.
private final class Transfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let limit: Int
    private var bytes = Data()
    private var failure: Error?
    private var completion: CheckedContinuation<(Data,URL), Error>?
    private let lock = NSLock()
    private var pendingTask: URLSessionDataTask?

    init(limit: Int) { self.limit = limit }

    func run(_ request: URLRequest) async throws -> (Data,URL) {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 16
        config.timeoutIntervalForResource = 35
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        let session = URLSession(configuration:config, delegate:self, delegateQueue:nil)
        let task = session.dataTask(with:request)
        defer { session.finishTasksAndInvalidate() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { callback in
                lock.withLock {
                    completion = callback
                    pendingTask = task
                }
                task.resume()
                if Task.isCancelled { task.cancel() }
            }
        } onCancel: { self.lock.withLock { self.pendingTask }?.cancel() }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        guard request.url?.scheme == "https", request.url?.user == nil,
              request.url?.password == nil else { completionHandler(nil); return }
        if request.url?.host != task.originalRequest?.url?.host,
           ["Authorization","X-Goog-Api-Key"].contains(where:{ task.originalRequest?.value(forHTTPHeaderField:$0) != nil }) {
            completionHandler(nil)
            return
        }
        completionHandler(request)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        if let response = response as? HTTPURLResponse, !(200...299).contains(response.statusCode) {
            failure = PodError.http(response.statusCode)
        } else if response.expectedContentLength > limit {
            failure = PodError.tooLarge
        }
        completionHandler(failure == nil ? .allow : .cancel)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard bytes.count + data.count <= limit else {
            failure = PodError.tooLarge
            dataTask.cancel()
            return
        }
        bytes.append(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let result = lock.withLock {
            defer { completion = nil; pendingTask = nil }
            return completion
        }
        if let issue = failure ?? error { result?.resume(throwing: issue) }
        else if let url = task.response?.url { result?.resume(returning:(bytes,url)) }
        else { result?.resume(throwing:URLError(.badServerResponse)) }
    }
}

actor Directory {
    static let shared = Directory()
    static let market = Locale.current.region?.identifier.lowercased() ?? "ca"
    private var results: [String:[Podcast]] = [:]

    func artwork(_ url: URL) async throws -> Data {
        try await data(url, max: 6 * 1024 * 1024).0
    }

    private func data(_ url:URL, headers:[String:String] = [:], max:Int = 3 * 1024 * 1024) async throws -> (Data, URL) {
        var req = URLRequest(url:url)
        req.setValue("CutlinePods/0.1 (iOS; podcast reader)",forHTTPHeaderField:"User-Agent")
        for (k,v) in headers { req.setValue(v,forHTTPHeaderField:k) }
        try Task.checkCancellation()
        let result = try await Transfer(limit:max).run(req)
        try Task.checkCancellation()
        return result
    }

    private func json(_ url: URL, headers:[String:String] = [:]) async throws -> [String:Any] {
        let (bytes,_) = try await data(url,headers:headers)
        guard let result = try JSONSerialization.jsonObject(with:bytes) as? [String:Any] else {
            throw PodError.invalid("This directory is unavailable. Try again later.")
        }
        return result
    }

    static func appleShows(_ items: [[String:Any]]) -> [Podcast] {
        var seen = Set<String>()
        return items.compactMap { d in
            guard let name = d["collectionName"] as? String,
                  let address = URL.web(d["feedUrl"] as? String), seen.insert(address.feedKey).inserted else { return nil }
            let id = (d["collectionId"] as? NSNumber)?.stringValue
            let cover = URL.web((d["artworkUrl600"] ?? d["artworkUrl100"]) as? String)
            return Podcast(title:name, author:d["artistName"] as? String ?? "", cover:cover, feed:address,
                           appleID:id,genre:d["primaryGenreName"] as? String)
        }
    }

    func lookup(_ ids:[String]) async throws -> [Podcast] {
        guard !ids.isEmpty else { return [] }
        let url = URL.endpoint("https://itunes.apple.com/lookup",
                               [("id",ids.joined(separator:",")), ("entity","podcast"), ("country", Self.market)])
        let items = try await json(url)["results"] as? [[String:Any]] ?? []
        return Self.appleShows(items)
    }

    func charts() async throws -> [Podcast] {
        let url = URL(string:"https://rss.marketingtools.apple.com/api/v2/\(Self.market)/podcasts/top/25/podcasts.json")!
        let page = try await json(url)
        let rows = (page["feed"] as? [String:Any])?["results"] as? [[String:Any]] ?? []
        let shows = rows.compactMap { row -> Podcast? in
            guard let id = row["id"] as? String, let title = row["name"] as? String else { return nil }
            let cover = URL.web(row["artworkUrl100"] as? String)
            let genre = (row["genres"] as? [[String:Any]])?.first?["name"] as? String
            return Podcast(title:title,author:row["artistName"] as? String ?? "",cover:cover,appleID:id,genre:genre)
        }
        guard !shows.isEmpty else { throw PodError.invalid("Charts are unavailable right now.") }
        return shows
    }

    func search(_ text:String) async throws -> [Podcast] {
        let key = text.trimmed.lowercased()
        if let cached = results[key] { return cached }
        let url = URL.endpoint("https://itunes.apple.com/search",
                               [("term",text.trimmed),("media","podcast"),("entity","podcast"),("limit","24"),("country",Self.market)])
        let payload = try await json(url)
        let shows = Self.appleShows(payload["results"] as? [[String:Any]] ?? [])
        if results.count > 50 { results.removeAll() }
        results[key] = shows
        return shows
    }

    func read(_ show:Podcast) async throws -> Feed {
        var resolved = show
        if show.feed == nil, let id = show.appleID {
            guard let first = try await lookup([id]).first(where: { $0.appleID == id }) else {
                throw PodError.invalid("Apple doesn’t list a public RSS feed for this show.")
            }
            resolved = first
        }
        guard let url = resolved.feed, url.scheme == "https" else { throw PodError.invalid("No secure feed was found.") }
        let (bytes, location) = try await data(url, headers:["Accept":"application/rss+xml, application/atom+xml, application/xml, text/xml, */*"],max:20*1024*1024)
        return try FeedReader(address:location, original:resolved).parse(bytes)
    }

    func appleEpisode(_ id:String, feed: Feed) async throws -> Episode? {
        guard id.allSatisfy(\.isNumber) else { return nil }
        let url = URL.endpoint("https://itunes.apple.com/lookup", [("id",id),("entity","podcastEpisode"),("country",Self.market)])
        let items = try await json(url)["results"] as? [[String:Any]] ?? []
        guard let item = items.first(where:{ ($0["trackId"] as? NSNumber)?.stringValue == id }) else { return nil }
        return feed.episodes.first { $0.id == item["episodeGuid"] as? String ||
            $0.audio.absoluteString == item["episodeUrl"] as? String || $0.title == item["trackName"] as? String }
    }

    func metadata(_ link: SourceLink) async -> SourceLink {
        guard link.title.isEmpty else { return link }
        let provider = link.provider == .spotify ? "https://open.spotify.com/oembed" : "https://www.youtube.com/oembed"
        let url = URL.endpoint(provider, [("url",link.url.absoluteString),("format","json")])
        guard let info = try? await json(url) else { return link }
        var result = link
        result.title = (info["title"] as? String)?.readable ?? ""
        result.author = (info["author_name"] as? String)?.readable ?? ""
        result.cover = URL.web(info["thumbnail_url"] as? String)
        return result
    }

    func youtube(_ text: String, key: String, bundleID: String) async throws -> [SourceLink] {
        let url = URL.endpoint("https://www.googleapis.com/youtube/v3/search",
            [("part","snippet"),("q",text),("type","video"),("maxResults","18"),("videoEmbeddable","true")])
        let result = try await json(url, headers:["X-Goog-Api-Key":key,"X-Ios-Bundle-Identifier":bundleID])
        return (result["items"] as? [[String:Any]] ?? []).compactMap { row in
            guard let id = (row["id"] as? [String:String])?["videoId"], SourceLink.valid(.video,id),
                  let info = row["snippet"] as? [String:Any] else { return nil }
            let images = info["thumbnails"] as? [String:[String:Any]]
            return SourceLink(kind:.video,code:id,title:(info["title"] as? String)?.readable ?? "",
                              author:info["channelTitle"] as? String ?? "",cover:.web(images?["medium"]?["url"] as? String))
        }
    }

    func spotify(_ text:String, token:String) async throws -> [SourceLink] {
        let url = URL.endpoint("https://api.spotify.com/v1/search", [("type","show,episode"),("q",text),
                                                                    ("market",Self.market.uppercased()), ("limit","10")])
        let result = try await json(url,headers:["Authorization":"Bearer " + token])
        return [SourceLink.Kind.show,.episode].flatMap { kind -> [SourceLink] in
            let items = (result[kind.rawValue + "s"] as? [String:Any])?["items"] as? [Any] ?? []
            return items.compactMap { raw in
                guard let item = raw as? [String:Any], let id = item["id"] as? String, SourceLink.valid(kind,id),
                      let name = item["name"] as? String else { return nil }
                let images = item["images"] as? [[String:Any]]
                return SourceLink(kind:kind,code:id,title:name,author:item["publisher"] as? String ?? "",
                                  cover:URL.web(images?.first?["url"] as? String))
            }
        }
    }
}

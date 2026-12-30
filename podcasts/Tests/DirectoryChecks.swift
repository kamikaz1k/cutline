import Foundation

@main struct DirectoryChecks {
    static func main() async throws {
        let host = URL(string:"https://pod.example/series/main.xml")!
        let xml = """
        <rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel>
         <title>Stories &amp; More</title><itunes:author>北 Café</itunes:author>
         <itunes:image href="/img/cover.jpg"/><description><![CDATA[<b>Welcome</b> to our show.]]></description>
         <item><guid>one</guid><title><![CDATA[Le marché 🍋]]></title><itunes:explicit>yes</itunes:explicit>
           <enclosure url="e1.mp3" type="audio/mpeg"/><pubDate>Sun, 6 Dec 2026 10:00:00 +0000</pubDate>
           <itunes:duration>01:25:20</itunes:duration><itunes:image href="art.jpg"/></item>
         <item><guid>one</guid><enclosure url="another.mp3"/></item>
         <item><guid>fake</guid><enclosure url="file:///x.mp3"/></item>
         <item><title>Talk</title><enclosure type="image/png" url="x.png"/><enclosure url="two.mp3"/></item>
        </channel></rss>
        """
        let feed = try FeedReader(address:host,original:nil).parse(Data(xml.utf8))
        precondition(feed.show.author == "北 Café" && feed.show.title == "Stories & More")
        precondition(feed.show.summary == "Welcome to our show." && feed.show.cover?.path == "/img/cover.jpg")
        precondition(feed.episodes.count == 2)
        let first = feed.episodes[0]
        precondition(first.title == "Le marché 🍋" && first.duration == 5120 && first.audio.path == "/series/e1.mp3")
        precondition(first.cover?.path == "/series/art.jpg" && first.date != nil && first.explicit)
        let atom = """
        <feed xmlns="http://www.w3.org/2005/Atom"><title>Space</title><author><name>A</name></author>
        <entry><title>One</title><link href="https://ex.com/1.mp3" rel="enclosure"/><published>2026-12-25T09:33:25Z</published></entry>
        </feed>
        """
        let a = try FeedReader(address:host,original:nil).parse(Data(atom.utf8))
        precondition(a.show.author == "A" && a.episodes.count == 1 && a.episodes[0].date != nil)
        for bad in ["<rss>", "<html><body>not a feed</body></html>", "<feed></feed>"] {
            precondition((try? FeedReader(address:host,original:nil).parse(Data(bad.utf8))) == nil)
        }
        precondition(FeedReader.seconds("00:14") == 14 && FeedReader.seconds("2:34") == 154)
        precondition(FeedReader.seconds("inf") == nil && FeedReader.seconds("1:-1") == nil)
        let entries: [(String,EntryLink)] = [
            ("itpc://pod.example/series/main.xml",.feed(host)),
            ("https://podcasts.apple.com/ca/podcast/title/id1234?i=98765", .apple("1234","98765")),
            ("https://youtu.be/u1zgFlCw8Aw?t=1", .source(SourceLink(kind:.video,code:"u1zgFlCw8Aw"))),
            ("https://www.youtube.com/watch?v=u1zgFlCw8Aw&list=foo", .source(SourceLink(kind:.video,code:"u1zgFlCw8Aw"))),
            ("https://www.youtube.com/playlist?list=PL01234567890", .source(SourceLink(kind:.playlist,code:"PL01234567890"))),
            ("spotify:episode:7makk4oTQel546B0PZlDM5", .source(SourceLink(kind:.episode,code:"7makk4oTQel546B0PZlDM5"))),
            ("https://open.spotify.com/intl-ca/show/7makk4oTQel546B0PZlDM5?si=abc", .source(SourceLink(kind:.show,code:"7makk4oTQel546B0PZlDM5")))
        ]
        for (text,expected) in entries {
            let parsed = try EntryLink.parse(text)
            precondition(parsed == expected)
        }
        for bad in ["javascript:alert(1)","file:///tmp/podcast.xml","https://open.spotify.com/track/abc","https://youtu.be/xyz","ftp://ftp.example.org",""] {
            precondition((try? EntryLink.parse(bad)) == nil)
        }
        print("PASS • RSS, Atom, relative URLs, entity decoding, dates, duplicate handling, rejected input and source links")
        guard CommandLine.arguments.contains("--live") else { return }
        let api = Directory.shared
        let charts = try await api.charts()
        print("Chart",Directory.market,charts.count,charts[0].title)
        let matches = try await api.search("Planet Money")
        guard let show = matches.first(where:{$0.title == "Planet Money"}) else { throw PodError.invalid("Missing show") }
        let live = try await api.read(show)
        print("Search",matches.count,"episodes",live.episodes.count,live.episodes[0].title.prefix(70))
        let redirect = try await api.read(Podcast.starter[1])
        print("Other feed",redirect.show.title,redirect.episodes.count)
        let chart = try await api.read(charts[0])
        print("Chart lookup",chart.show.title,chart.episodes.count)
        let spotify = await api.metadata(SourceLink(kind:.episode,code:"7makk4oTQel546B0PZlDM5"))
        print("Spotify metadata", spotify.name.prefix(78))
    }
}

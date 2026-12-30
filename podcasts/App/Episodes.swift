import SwiftUI

struct ShowView: View {
    let initial: Podcast
    @EnvironmentObject private var library: Library
    @State private var feed: Feed?
    @State private var failure: String?
    @State private var expanded = false
    @State private var query = ""
    @State private var busy = false

    private var show: Podcast { feed?.show ?? initial }
    private var episodes: [Episode] {
        let items = feed?.episodes ?? []
        guard let term = query.nonempty else { return items }
        return items.filter { $0.title.localizedCaseInsensitiveContains(term) }
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment:.leading,spacing:0) {
                HStack(alignment:.center,spacing:17) {
                    Cover(url:show.cover,title:show.title,size:118,radius:20)
                    VStack(alignment:.leading,spacing:6) {
                        if let genre = show.genre?.nonempty { Eyebrow(text:genre).foregroundStyle(Theme.green) }
                        Text(show.title).font(.system(.title2,design:.rounded,weight:.bold)).tracking(-0.4)
                        Text(show.author).font(.subheadline).foregroundStyle(Theme.soft).lineLimit(3)
                    }.fixedSize(horizontal:false,vertical:true)
                }.padding(.bottom,18)
                HStack(spacing:10) {
                    Button { library.toggle(show) } label: {
                        let follows = library.follows(show)
                        Label(follows ? "Following":"Follow",systemImage:follows ? "checkmark":"plus")
                    }.buttonStyle(Primary()).disabled(show.feed == nil && !library.follows(show))
                        .accessibilityIdentifier("follow")
                    if let first = feed?.episodes.first {
                        StartButton(item:QueueItem(show:show,episode:first),latest:true)
                    }
                }
                if !show.summary.isEmpty {
                    Button { expanded.toggle() } label: {
                        VStack(alignment:.leading,spacing:5) {
                            Text(show.summary).lineLimit(expanded ? nil:3).lineSpacing(3).foregroundStyle(Theme.soft)
                            if show.summary.count > 145 { Text(expanded ? "Less":"More").fontWeight(.semibold).foregroundStyle(Theme.green) }
                        }.frame(maxWidth:.infinity,alignment:.leading).multilineTextAlignment(.leading)
                    }.font(.subheadline).buttonStyle(.plain).padding(.top,18)
                }
                if let failure {
                    Notice(title:"Couldn’t refresh episodes",detail:failure,actionName:"Try again") {
                        Task { await fetch(force:true) }
                    }
                }
                if let feed {
                    SectionTitle(title:"Episodes",detail:"\(feed.episodes.count) available").padding(.top,24).padding(.bottom,12)
                    if feed.episodes.count > 5 {
                        HStack {
                            Image(systemName:"magnifyingglass").foregroundStyle(Theme.soft)
                            TextField("Find an episode",text:$query).submitLabel(.search).autocorrectionDisabled()
                            if !query.isEmpty { Button { query = "" } label: { Image(systemName:"xmark.circle.fill") }.accessibilityLabel("Clear") }
                        }.padding(12).background(Theme.tile,in:.rect(cornerRadius:14)).padding(.bottom,6)
                    }
                    ForEach(episodes) { episode in
                        EpisodeRow(item:QueueItem(show:show,episode:episode))
                    }
                    if episodes.isEmpty { Text("No matching episodes").foregroundStyle(Theme.soft).padding(.vertical,24) }
                } else if busy {
                    ProgressView("Loading episodes").frame(maxWidth:.infinity).padding(.top,42)
                }
            }.padding(.horizontal,20).padding(.vertical,15)
        }.page().scrollDismissesKeyboard(.interactively)
            .navigationTitle("Show").navigationBarTitleDisplayMode(.inline)
            .toolbar(.visible,for:.navigationBar)
            .toolbar {
                if let url = show.feed, url.query == nil {
                    ShareLink(item:url) { Image(systemName:"square.and.arrow.up") }.accessibilityLabel("Share feed")
                }
            }
            .task(id:initial.id) {
                feed = library.cached(initial)
                await fetch()
            }
            .refreshable { await fetch(force:true) }
    }

    private func fetch(force:Bool = false) async {
        guard !busy else { return }
        busy = true
        failure = nil
        defer { busy = false }
        do { feed = try await library.load(initial,force:force) }
        catch { if !Task.isCancelled { failure = error.localizedDescription } }
    }
}

struct EpisodeRow: View {
    let item: QueueItem
    var showName = false
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var library: Library

    var body: some View {
        VStack(alignment:.leading,spacing:8) {
            Button { nav.panel = .episode(item) } label: {
                HStack(alignment:.top,spacing:12) {
                    if showName { Cover(url:item.cover,title:item.show.title,size:64,radius:11) }
                    VStack(alignment:.leading,spacing:5) {
                        HStack(spacing:6) {
                            if showName { Text(item.show.title).lineLimit(1).foregroundStyle(Theme.green) }
                            else if let date = item.episode.date { Text(date,format:.dateTime.month().day().year()) }
                            if item.episode.explicit { Image(systemName:"e.square.fill").accessibilityLabel("Explicit") }
                            if library.receipt(item)?.finished == true { Label("Played",systemImage:"checkmark") }
                        }.font(.caption.weight(.semibold)).foregroundStyle(Theme.soft)
                        Text(item.episode.title).font(.headline).lineLimit(3).fixedSize(horizontal:false,vertical:true)
                        if !showName && !item.episode.detail.isEmpty {
                            Text(item.episode.detail).font(.subheadline).lineLimit(2).foregroundStyle(Theme.soft)
                        }
                    }.frame(maxWidth:.infinity,alignment:.leading)
                }.contentShape(Rectangle())
            }.buttonStyle(.plain).multilineTextAlignment(.leading).accessibilityIdentifier("episode-detail")
            HStack(spacing:10) {
                StartButton(item:item)
                if let r = library.receipt(item), !r.finished && r.seconds > 1 && r.duration > 0 {
                    ProgressView(value:min(1,r.seconds/r.duration)).frame(maxWidth:63)
                        .accessibilityLabel("Episode progress")
                }
                Spacer()
                Bookmark(item:item)
                Button { nav.panel = .episode(item) } label: {
                    Image(systemName:"ellipsis").font(.headline).frame(width:44,height:44)
                }.buttonStyle(.plain).accessibilityLabel("Episode options")
            }
        }.padding(.vertical,13).overlay(alignment:.bottom) { Divider() }
    }
}

private struct StartButton: View {
    let item: QueueItem
    var latest = false
    @EnvironmentObject private var audio: Playback
    @EnvironmentObject private var library: Library
    @EnvironmentObject private var nav: Navigation
    private var active: Bool { audio.current?.id == item.id && audio.engaged }
    private var text: String {
        if active { return "Pause" }
        if latest { return "Play latest" }
        if let receipt = library.receipt(item), !receipt.finished && receipt.seconds > 1 {
            let left = ClockText.duration(receipt.duration - receipt.seconds)
            return left.isEmpty ? "Resume" : left + " left"
        }
        return ClockText.duration(item.episode.duration).nonempty ?? "Play"
    }

    var body: some View {
        Button {
            if active { audio.pause() }
            else {
                if audio.current?.id == item.id { audio.resume() } else { audio.start(item) }
                nav.panel = .player
            }
        } label: {
            Label(text,systemImage:active ? "pause.fill":"play.fill").font(.subheadline.weight(.bold))
                .padding(.horizontal,15).frame(minHeight:latest ? 50:37)
                .foregroundStyle(Theme.green).background(Theme.wash,in:Capsule()).frame(minHeight:44)
        }.buttonStyle(.plain).accessibilityLabel(active ? "Pause" : latest ? "Play latest" : "Play episode")
            .accessibilityIdentifier(latest ? "play-latest":"play-row")
    }
}

private struct Bookmark: View {
    let item:QueueItem
    @EnvironmentObject private var library: Library
    var body:some View {
        Button { library.toggle(item) } label: {
            Image(systemName:library.saved(item) ? "bookmark.fill":"bookmark")
                .font(.body.weight(.medium)).frame(width:44,height:44)
        }.buttonStyle(.plain).accessibilityLabel(library.saved(item) ? "Remove from saved":"Save episode")
    }
}

struct EpisodeDetail: View {
    let item: QueueItem
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var audio: Playback
    @EnvironmentObject private var library: Library
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:17) {
                    HStack(spacing:12) {
                        Cover(url:item.cover,title:item.show.title,size:58,radius:12)
                        VStack(alignment:.leading,spacing:5) {
                            Text(item.show.title).font(.headline)
                            if let date = item.episode.date {
                                Text(date,format:.dateTime.month().day().year()).font(.subheadline).foregroundStyle(Theme.soft)
                            }
                        }
                    }
                    Text(item.episode.title).font(.system(.title,design:.rounded,weight:.bold))
                    HStack {
                        StartButton(item:item)
                        Spacer()
                        Bookmark(item:item)
                        if item.episode.audio.query == nil && !item.isExample {
                            ShareLink(item:item.episode.audio) { Image(systemName:"square.and.arrow.up").frame(width:44,height:44) }
                        }
                    }
                    Button {
                        let receipt = library.receipt(item)
                        let resume = receipt?.finished == true ? 0 : receipt?.seconds ?? 0
                        let whereToStart = audio.current?.id == item.id && (audio.length <= 0 || audio.position < audio.length) ? audio.position : resume
                        audio.pause(release:true)
                        nav.panel = .preview(item,whereToStart)
                    } label: { Label("Compare a clip",systemImage:"waveform") }.buttonStyle(Primary())
                    if !item.episode.detail.isEmpty {
                        Text(item.episode.detail).font(.body).lineSpacing(5).textSelection(.enabled).foregroundStyle(Theme.soft)
                    }
                }.frame(maxWidth:.infinity,alignment:.leading).padding(22)
            }.page().navigationTitle("Episode").navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("Done") { nav.panel = nil } }
        }
    }
}

struct PlayerView: View {
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var audio: Playback
    @State private var dragging: Double?
    private var position: Double { dragging ?? audio.position }

    var body: some View {
        GeometryReader { proxy in
            ScrollView {
                if let item = audio.current {
                    VStack(spacing:0) {
                        HStack {
                            Button { nav.panel = nil } label: {
                                Image(systemName:"chevron.down").frame(width:44,height:44)
                            }.accessibilityLabel("Minimize player")
                            Spacer()
                            Eyebrow(text:"Now playing")
                            Spacer()
                            Bookmark(item:item)
                        }.fontWeight(.semibold)
                        Cover(url:item.cover,title:item.show.title,
                              size:max(94,min(202,proxy.size.width - 100,proxy.size.height * 0.195)),radius:20)
                            .shadow(color:.black.opacity(0.23),radius:18,y:8).padding(.vertical,7)
                        VStack(spacing:5) {
                            Text(item.episode.title).font(.system(.title3,design:.rounded,weight:.bold)).lineLimit(2)
                            Text(item.show.title).font(.subheadline.weight(.semibold)).foregroundStyle(Theme.lime).lineLimit(2)
                        }.multilineTextAlignment(.center).fixedSize(horizontal:false,vertical:true)
                        Slider(value:Binding(get:{min(position,max(1,audio.length))},set:{ dragging = $0 }),
                               in:0...max(1,audio.length)) { editing in
                            if !editing, let target = dragging { audio.seek(target); dragging = nil }
                        }.tint(Theme.lime).padding(.top,8).disabled(audio.length <= 0)
                            .accessibilityLabel("Episode position")
                        HStack {
                            Text(ClockText.time(position)).accessibilityIdentifier("elapsed")
                            Spacer()
                            if audio.loading {
                                Text(audio.mode == .original ? "Buffering" : "Scanning ahead…")
                                    .accessibilityIdentifier("player-buffering")
                            }
                            Spacer()
                            Text(audio.length > 0 ? "−" + ClockText.time(audio.length - position) : "–:––")
                        }.font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.76))
                        if let error = audio.issue {
                            Text(error).font(.footnote).foregroundStyle(.white).multilineTextAlignment(.center).padding(.top,12)
                                .accessibilityIdentifier("playback-error")
                        }
                        HStack(spacing:0) {
                            Menu {
                                ForEach(audio.speeds,id:\.self) { value in
                                    Button { audio.changeSpeed(value) } label: {
                                        if audio.speed == value { Label(rate(value),systemImage:"checkmark") }
                                        else { Text(rate(value)) }
                                    }
                                }
                            } label: {
                                Text(rate(audio.speed)).font(.subheadline.weight(.bold)).frame(minWidth:46,minHeight:44)
                            }.accessibilityLabel("Playback speed")
                            Spacer()
                            Button { audio.jump(-15) } label: { Image(systemName:"gobackward.15").font(.title).frame(width:46,height:50) }
                                .accessibilityLabel("Back 15 seconds")
                            Spacer()
                            Button { audio.toggle() } label: {
                                Image(systemName:audio.engaged ? "pause.fill":"play.fill").font(.system(size:30))
                                    .foregroundStyle(Theme.dark).frame(width:64,height:64).background(Theme.lime,in:Circle())
                            }.accessibilityLabel(audio.engaged ? "Pause":"Play").accessibilityIdentifier("transport")
                            Spacer()
                            Button { audio.jump(30) } label: { Image(systemName:"goforward.30").font(.title).frame(width:46,height:50) }
                                .accessibilityLabel("Forward 30 seconds")
                            Spacer()
                            Menu {
                                Button("Episode details",systemImage:"text.alignleft") { nav.panel = .episode(item) }
                                Button("Start over",systemImage:"backward.end") { audio.seek(0) }
                                Button("Close player",systemImage:"xmark",role:.destructive) { audio.stop(); nav.panel = nil }
                            } label: { Image(systemName:"ellipsis").font(.title3.bold()).frame(width:46,height:46) }
                                .accessibilityLabel("More options")
                        }.padding(.vertical,9)
                        EpisodeControls()
                        if #available(iOS 26,*),NemoMetal.bundled {
                            Button {
                                audio.pause(release:true)
                                let start = audio.length > 0 && audio.position >= audio.length ? max(0,audio.length-30):audio.position
                                nav.panel = .episodeLab(item,start)
                            } label: {
                                HStack(spacing:13) {
                                    Image(systemName:"waveform.badge.magnifyingglass").font(.title2).foregroundStyle(Theme.lime)
                                    VStack(alignment:.leading,spacing:3) {
                                        Text("Compare detectors").font(.subheadline.weight(.semibold))
                                        Text("Nemotron vs Apple Speech · Next 30 sec").font(.caption).foregroundStyle(.white.opacity(0.76))
                                    }
                                    Spacer()
                                    Image(systemName:"chevron.right").font(.subheadline.weight(.semibold))
                                }.padding(.vertical,12).contentShape(Rectangle())
                            }.accessibilityIdentifier("episode-lab").padding(.top,5)
                        }
                        Button {
                            audio.pause(release:true)
                            let start = audio.length > 0 && audio.position >= audio.length ? max(0,audio.length-30) : audio.position
                            nav.panel = .preview(item,start)
                        } label: {
                            HStack(spacing:13) {
                                Image(systemName:"waveform").font(.title2).foregroundStyle(Theme.lime)
                                VStack(alignment:.leading,spacing:3) {
                                    Text("Compare a clip").font(.subheadline.weight(.semibold))
                                    Text("MatchboxNet delays · Next 30 sec").font(.caption).foregroundStyle(.white.opacity(0.76))
                                }
                                Spacer()
                                Image(systemName:"chevron.right").font(.subheadline.weight(.semibold))
                            }.padding(.vertical,12).contentShape(Rectangle())
                        }.accessibilityIdentifier("start-preview").padding(.top,5)
                        Text(audio.mode == .original ? "Original audio is unfiltered." :
                             "Some words may get through. Cuts count from the last seek.")
                            .font(.caption).foregroundStyle(.white.opacity(0.68)).multilineTextAlignment(.center)
                    }.padding(.horizontal,19).padding(.top,10).padding(.bottom,24)
                }
            }.foregroundStyle(Color.white).buttonStyle(.plain)
                .background(Theme.dark.ignoresSafeArea()).tint(.white)
        }.presentationBackground(Theme.dark)
    }

    private func rate(_ value:Float) -> String { String(format:"%g×",value) }
}


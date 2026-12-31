import SwiftUI

struct ShowView: View {
    let initial: Podcast
    @Environment(Library.self) private var library
    @State private var feed: Feed?
    @State private var failure: String?
    @State private var expanded = false
    @State private var query = ""
    @State private var busy = false

    init(initial: Podcast, cached: Feed?) {
        self.initial = initial
        _feed = State(initialValue:cached)
    }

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
                    Cover(url:show.cover,title:show.title,size:118,radius:20,fallbackURL:initial.cover)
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
            .task(id:initial.id) { await fetch() }
            .refreshable { await fetch(force:true) }
    }

    private func fetch(force:Bool = false) async {
        guard !busy else { return }
        busy = true
        failure = nil
        defer { busy = false }
        do {
            let updated = try await library.load(initial,force:force)
            guard !Task.isCancelled, updated != feed else { return }
            feed = updated
        }
        catch { if !Task.isCancelled { failure = error.localizedDescription } }
    }
}

struct EpisodeRow: View {
    let item: QueueItem
    var showName = false
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library

    var body: some View {
        VStack(alignment:.leading,spacing:8) {
            Button { nav.panel = .episode(item) } label: {
                HStack(alignment:.top,spacing:12) {
                    if showName { Cover(url:item.cover,title:item.show.title,size:64,radius:11,fallbackURL:item.show.cover) }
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
    @Environment(Library.self) private var library
    @Environment(Navigation.self) private var nav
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
    @Environment(Library.self) private var library
    var body:some View {
        Button { library.toggle(item) } label: {
            Image(systemName:library.saved(item) ? "bookmark.fill":"bookmark")
                .font(.body.weight(.medium)).frame(width:44,height:44)
        }.buttonStyle(.plain).accessibilityLabel(library.saved(item) ? "Remove from saved":"Save episode")
    }
}

struct EpisodeDetail: View {
    let item: QueueItem
    @Environment(Navigation.self) private var nav
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:17) {
                    HStack(spacing:12) {
                        Cover(url:item.cover,title:item.show.title,size:58,radius:12,fallbackURL:item.show.cover)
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
                    if item.episode.explicit {
                        Label("Explicit content",systemImage:"e.square.fill").font(.footnote).foregroundStyle(Theme.soft)
                    }
                    if !item.episode.detail.isEmpty {
                        Text(item.episode.detail).font(.body).lineSpacing(5).textSelection(.enabled).foregroundStyle(Theme.soft)
                    }
                }.frame(maxWidth:.infinity,alignment:.leading).padding(22)
            }.page().navigationTitle("Episode").navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("Done") { nav.panel = nil } }
        }
    }
}

private struct PlayerStatus: View {
    @EnvironmentObject private var audio: Playback
    private var state:String {
        if audio.issue != nil { return "Playback interrupted" }
        if audio.loading { return "Loading" }
        if audio.length > 0 && audio.position >= audio.length { return "Finished" }
        if audio.playing { return "Now playing" }
        return "Paused"
    }

    var body: some View {
        Text(state).font(Theme.label(14)).tracking(0.2).foregroundStyle(.white.opacity(0.86))
            .accessibilityIdentifier("player-state")
    }
}

private struct PlayerTimeline: View {
    @EnvironmentObject private var audio: Playback
    @Binding var dragging: Double?
    private var position:Double { dragging ?? audio.position }
    var body:some View {
        VStack(spacing:0) {
            Slider(value:Binding(get:{min(position,max(1,audio.length))},set:{dragging = $0}),
                   in:0...max(1,audio.length)) { editing in
                if !editing, let target = dragging { audio.seek(target); dragging = nil }
            }.tint(Theme.lime).environment(\.colorScheme,.dark).disabled(audio.length <= 0)
                .accessibilityLabel("Episode position").accessibilityValue(ClockText.time(position))
            HStack {
                Text(ClockText.time(position)).accessibilityIdentifier("elapsed")
                Spacer()
                if audio.loading {
                    ProgressView().tint(Theme.lime).controlSize(.small).accessibilityIdentifier("player-buffering")
                }
                Spacer()
                Text(audio.length > 0 ? "−" + ClockText.time(audio.length - position) : "–:––")
            }.font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.8))
        }
    }
}

// The open menu depends only on the item and control state. Playback
// notifications must not rebuild its actions while it is presented.
private struct PlayerOptions: View {
    let item: QueueItem
    let audio: Playback
    let nav: Navigation
    @Binding var advanced: Bool

    var body: some View {
        Menu {
            Button("Episode details",systemImage:"text.alignleft") { nav.panel = .episode(item) }
            Button("Start over",systemImage:"backward.end") { audio.seek(0) }
            Button(advanced ? "Hide advanced controls":"Advanced controls",systemImage:"slider.horizontal.3") {
                advanced.toggle()
            }
            Button("Close player",systemImage:"xmark",role:.destructive) { audio.stop(); nav.panel = nil }
        } label: {
            Image(systemName:"ellipsis").font(.title3.bold()).frame(width:50,height:46)
        }.accessibilityLabel("More options")
    }
}

struct PlayerView:View {
    @Environment(Navigation.self) private var nav
    @EnvironmentObject private var audio:Playback
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var dragging:Double?
    @State private var advanced = false
    var body:some View {
        GeometryReader { proxy in
            ScrollView {
                if let item = audio.current {
                    VStack(spacing:0) {
                        HStack {
                            Button { nav.panel = nil } label: {
                                Image(systemName:"chevron.down").frame(width:44,height:44)
                            }.accessibilityLabel("Minimize player")
                            Spacer()
                            PlayerStatus()
                            Spacer()
                            Bookmark(item:item)
                        }.fontWeight(.semibold)
                        let side = advanced ? 80:min(275,proxy.size.width*0.625,max(112,proxy.size.height*(item.isPodcastMix ? 0.25:0.33)))
                        RecordSleeve(url:item.cover,title:item.show.title,size:side,reveal:0.30,fallbackURL:item.show.cover)
                            .padding(.top,advanced ? 4:18).padding(.bottom,advanced ? 14:32)
                        VStack(spacing:7) {
                            Text(item.episode.title).font(Theme.display(advanced ? 21:26,relativeTo:.title2))
                                .tracking(-0.6).lineLimit(advanced ? 2:3).minimumScaleFactor(0.83)
                            if item.isPodcastMix {
                                Text("8 explicit clips · 4 clean clips").font(Theme.label(15)).foregroundStyle(Theme.lime)
                            } else if item.isExample {
                                Text(item.show.title).font(Theme.label(16)).foregroundStyle(Theme.lime)
                            } else {
                                Button { nav.show(item.show) } label: {
                                    HStack(spacing:5) {
                                        Text(item.show.title).lineLimit(2)
                                        Image(systemName:"chevron.right").font(.caption.bold())
                                    }.font(Theme.label(16)).foregroundStyle(Theme.lime)
                                }.accessibilityHint("View show")
                            }
                        }.multilineTextAlignment(.center).fixedSize(horizontal:false,vertical:true)
                        PlayerTimeline(dragging:$dragging).padding(.top,advanced ? 7:16)
                        if let error = audio.issue {
                            Text(error).font(.footnote).multilineTextAlignment(.center).padding(.top,12)
                                .accessibilityIdentifier("playback-error")
                        }
                        transport(item).padding(.vertical,advanced ? 9:18)
                        if advanced {
                            HStack {
                                Text("Advanced controls").font(Theme.label(16))
                                Spacer()
                                Button("Hide") { setAdvanced(false) }.font(Theme.label(15))
                                    .foregroundStyle(Theme.lime).frame(minHeight:44)
                                    .accessibilityIdentifier("hide-advanced")
                            }
                            EpisodeControls()
                            if audio.preferredEngine == .speech && audio.mode != .original {
                                ApplePlayerTranscript()
                            }
                            comparisons(item)
                            if !item.isExample && QueueItem.hasPodcastMix {
                                Button {
                                    dragging = nil
                                    advanced = false
                                    audio.demo()
                                } label: {
                                    HStack {
                                        Label("Play podcast sample",systemImage:"play.circle")
                                        Spacer()
                                        Text("51 sec · Explicit").font(.caption).foregroundStyle(.white.opacity(0.8))
                                    }.frame(maxWidth:.infinity,minHeight:48).contentShape(Rectangle())
                                }.foregroundStyle(Theme.lime).accessibilityIdentifier("try-sample")
                                    .accessibilityHint("You can return to this episode at the same position.")
                            }
                        } else {
                            VStack(spacing:9) {
                                Text(item.isPodcastMix ? "Sample filter" : "Language filter").font(Theme.label(15))
                                LanguagePicker(player:true)
                                Text(audio.switching ? "Switching after the current audio…" :
                                     item.isPodcastMix ? (audio.mode == .original ? "Explicit audio. Your episode settings haven’t changed." : "Switch to Off to hear the original explicit audio.") :
                                     audio.mode == .original ? "This episode is playing unfiltered." :
                                     "Some words may still get through.")
                                    .font(.footnote).foregroundStyle(.white.opacity(0.76))
                                    .multilineTextAlignment(.center)
                            }.padding(.top,6)
                        }
                        if item.isPodcastMix { sampleActions.padding(.top,12) }
                    }.padding(.horizontal,24).padding(.top,10).padding(.bottom,22)
                        .frame(maxWidth:580)
                }
            }.scrollIndicators(.hidden)
                .frame(maxWidth:.infinity).foregroundStyle(Color.white).buttonStyle(.plain)
                .background {
                    LinearGradient(colors:[Color(red:0.094,green:0.28,blue:0.219),Theme.dark],
                                   startPoint:.top,endPoint:.center).ignoresSafeArea()
                }.tint(.white)
        }.presentationBackground(Theme.dark)
            .onDisappear { audio.inspectSpeech(false) }
    }

    private var sampleActions:some View {
        ViewThatFits(in:.horizontal) {
            HStack(spacing:18) { sampleButtons }.fixedSize(horizontal:true,vertical:false)
            VStack(spacing:2) { sampleButtons }
        }.font(Theme.label(15)).foregroundStyle(Theme.lime)
    }

    @ViewBuilder private var sampleButtons:some View {
        Button { dragging = nil; audio.replaySample() } label: {
            Label("Replay sample",systemImage:"arrow.counterclockwise").frame(minHeight:44)
        }.accessibilityIdentifier("replay-sample")
        if audio.canReturnToEpisode {
            Button {
                dragging = nil
                advanced = false
                audio.returnToEpisode()
            } label: {
                Label("Back to episode",systemImage:"arrow.uturn.backward").frame(minHeight:44)
            }.accessibilityIdentifier("return-episode")
        }
    }

    private func transport(_ item:QueueItem) -> some View {
        HStack(spacing:0) {
            Menu {
                ForEach(audio.speeds,id:\.self) { value in
                    Button { audio.changeSpeed(value) } label: {
                        if audio.speed == value { Label(rate(value),systemImage:"checkmark") }
                        else { Text(rate(value)) }
                    }
                }
            } label: {
                Text(rate(audio.speed)).font(Theme.label(15)).lineLimit(1).minimumScaleFactor(0.7)
                    .frame(width:50,height:44)
            }.accessibilityLabel("Playback speed").accessibilityValue(rate(audio.speed))
            Spacer(minLength:1)
            Button { audio.jump(-15) } label: {
                Image(systemName:"gobackward.15").font(.system(size:29,weight:.medium)).frame(width:46,height:50)
            }.accessibilityLabel("Back 15 seconds")
            Spacer(minLength:1)
            Button { audio.toggle() } label: {
                Image(systemName:audio.engaged ? "pause.fill":"play.fill").font(.system(size:29))
                    .offset(x:audio.engaged ? 0:2)
                    .foregroundStyle(Theme.dark).frame(width:70,height:70).background(Theme.lime,in:Circle())
            }.accessibilityLabel(audio.engaged ? "Pause":"Play").accessibilityIdentifier("transport")
            Spacer(minLength:1)
            Button { audio.jump(30) } label: {
                Image(systemName:"goforward.30").font(.system(size:29,weight:.medium)).frame(width:46,height:50)
            }.accessibilityLabel("Forward 30 seconds")
            Spacer(minLength:1)
            PlayerOptions(item:item,audio:audio,nav:nav,advanced:Binding(get:{ advanced }, set:{ setAdvanced($0) }))
        }
    }

    private func setAdvanced(_ visible:Bool) {
        if !visible { audio.inspectSpeech(false) }
        withAnimation(reduceMotion ? nil:.easeInOut(duration:0.24)) { advanced = visible }
    }

    private var comparisonStart: Double {
        audio.length > 0 && audio.position >= audio.length ? max(0,audio.length-30):audio.position
    }

    @ViewBuilder private func comparisons(_ item:QueueItem) -> some View {
        if #available(iOS 26,*),NemoMetal.bundled {
            Button {
                audio.pause(release:true)
                nav.panel = .episodeLab(item,comparisonStart)
            } label: {
                Label("Compare detectors",systemImage:"waveform.badge.magnifyingglass")
                    .frame(maxWidth:.infinity,minHeight:46,alignment:.leading)
            }.accessibilityIdentifier("episode-lab")
        }
        if SpeechModels.bundled {
            Button {
                audio.pause(release:true)
                nav.panel = .preview(item,comparisonStart)
            } label: {
                Label("Compare a clip",systemImage:"waveform")
                    .frame(maxWidth:.infinity,minHeight:46,alignment:.leading)
            }.accessibilityIdentifier("start-preview")
        }
        if #available(iOS 26,*), NemoMetal.bundled || SpeechModels.bundled {
            Text("Comparisons use up to 30 seconds from here. Cuts count from the last seek.")
                .font(.caption).foregroundStyle(.white.opacity(0.74)).multilineTextAlignment(.center)
        }
    }

    private func rate(_ value:Float) -> String { String(format:"%g×",value) }
}


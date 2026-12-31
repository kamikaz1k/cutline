import SwiftUI

struct DiscoverView: View {
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    @Environment(\.dynamicTypeSize) private var type
    @ScaledMetric private var poster:CGFloat = 137

    private var unfinished:Receipt? {
        library.recent.first { !$0.finished && !$0.item.isExample && $0.seconds > 1 &&
            ($0.duration <= 0 || $0.seconds < $0.duration) }
    }

    var body:some View {
        let shows = library.chart
        let recent = unfinished
        // Keep the chart's original rankings without repeating the featured
        // show immediately below its own cover.
        let lineup = shows.enumerated().filter { rank,show in
            if let recent { return !show.sameShow(as:recent.item.show) }
            return rank > 0
        }
        let shelf = Array(lineup.prefix(8).map(\.element))
        GeometryReader { proxy in
            ScrollView {
                LazyVStack(alignment:.leading,spacing:0) {
                    if let featured = recent?.item.show ?? shows.first {
                        Spotlight(show:featured,recent:recent,width:proxy.size.width-40)
                            .id(recent?.id ?? featured.id)
                    } else {
                        SpotlightLoading()
                    }
                    if !shelf.isEmpty {
                        SectionTitle(title:library.popular ? "Popular now":"Start exploring",
                                     detail:library.popular ? "Apple Podcasts · " + Directory.market.uppercased() : "")
                            .padding(.top,26).padding(.bottom,14)
                        ScrollView(.horizontal) {
                            LazyHStack(alignment:.top,spacing:14) {
                                ForEach(shelf) { show in
                                    Poster(show:show,size:min(196,max(poster,(proxy.size.width-40)*0.37)))
                                }
                            }.scrollTargetLayout()
                        }.scrollIndicators(.hidden).scrollTargetBehavior(.viewAligned)
                            .contentMargins(.horizontal,20,for:.scrollContent).padding(.horizontal,-20)
                            .accessibilityIdentifier("popular-shows")
                    }
                    SectionTitle(title:"Browse by topic").padding(.top,24).padding(.bottom,13)
                    LazyVGrid(columns:Array(repeating:GridItem(.flexible(),spacing:11),
                                            count:type.isAccessibilitySize ? 1:2),spacing:11) {
                        ForEach(Topic.allCases,id:\.self) { topic in
                            Button { nav.find(topic.rawValue) } label: {
                                TopicLabel(topic:topic)
                            }.buttonStyle(.plain).accessibilityIdentifier("topic-"+topic.rawValue)
                        }
                    }
                    if lineup.count > shelf.count {
                        SectionTitle(title:"More on the charts").padding(.top,29).padding(.bottom,6)
                        ForEach(Array(lineup.dropFirst(shelf.count)),id:\.element.id) { rank,show in
                            PodcastRow(show:show,number:rank + 1)
                        }
                    } else if !library.popular && !library.trending {
                        Button {
                            Task { await library.loadCharts(force:true) }
                        } label: {
                            Label("Refresh podcast charts",systemImage:"arrow.clockwise")
                                .font(Theme.label(15)).frame(maxWidth:.infinity,minHeight:48)
                        }.padding(.top,14)
                    }
                }.padding(.horizontal,20).padding(.top,10).padding(.bottom,26)
            }.scrollIndicators(.hidden)
                .refreshable { await library.loadCharts(force:true) }
                .task { await library.loadCharts() }
        }
    }
}

private struct SpotlightLoading:View {
    var body:some View {
        HStack {
            ProgressView("Finding shows…").tint(Theme.lime).foregroundStyle(.white)
                .font(Theme.label(14)).frame(maxWidth:.infinity)
            RecordSleeve(url:nil,title:"Cutline",size:108)
        }.frame(maxWidth:.infinity,minHeight:204)
            .background(Theme.dark,in:.rect(cornerRadius:24))
    }
}

private struct Spotlight:View {
    let show:Podcast
    let recent:Receipt?
    let width:CGFloat
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    @EnvironmentObject private var audio:Playback
    @Environment(\.dynamicTypeSize) private var type
    @State private var request:Task<Void,Never>?
    @State private var issue:String?

    private var active:Bool {
        if let item = recent?.item { return audio.current?.id == item.id && audio.engaged }
        return false
    }
    private var headline:String { recent?.item.episode.title ?? show.title }
    private var action:String { active ? "Open player":recent == nil ? "Play latest":"Resume" }
    private var badge:String {
        if recent != nil { return active ? "Now playing":"Keep listening" }
        return library.popular ? "Top show":"Featured show"
    }

    var body:some View {
        let vertical = type >= .xxLarge || width < 310
        let size = vertical ? min(168,width*0.58):min(172,width*0.376)
        let layout = vertical ? AnyLayout(VStackLayout(alignment:.leading,spacing:22)) :
                                AnyLayout(HStackLayout(spacing:10))
        layout {
            VStack(alignment:.leading,spacing:0) {
                HStack(spacing:6) {
                    Image(systemName:recent == nil ? "chart.line.uptrend.xyaxis":"waveform")
                        .font(.caption.bold())
                    Text(badge.uppercased()).font(Theme.label(11,relativeTo:.caption)).tracking(1.12)
                        .lineLimit(2).minimumScaleFactor(0.8)
                }.foregroundStyle(Theme.lime)
                Button(action:openDetail) {
                    VStack(alignment:.leading,spacing:5) {
                        Text(headline).font(Theme.display(recent == nil ? 29:23,relativeTo:.title))
                            .tracking(-0.75).lineLimit(vertical ? nil:3).minimumScaleFactor(0.8)
                            .fixedSize(horizontal:false,vertical:true)
                        Text(recent == nil ? show.author:show.title).font(Theme.label(14))
                            .foregroundStyle(.white.opacity(0.78)).lineLimit(2)
                    }.frame(maxWidth:.infinity,alignment:.leading).contentShape(Rectangle())
                }.padding(.vertical,12).accessibilityIdentifier("hero")
                    .accessibilityHint(recent == nil ? "View show":"View episode")
                if let recent, recent.duration > 0 {
                    ProgressView(value:min(1,recent.seconds/recent.duration))
                        .tint(Theme.orange).accessibilityLabel("Episode progress")
                    Text(ClockText.duration(recent.duration - recent.seconds) + " left")
                        .font(Theme.label(12,relativeTo:.caption)).foregroundStyle(.white.opacity(0.85))
                        .padding(.top,4).padding(.bottom,12)
                }
                Button(action:play) {
                    HStack(spacing:8) {
                        if request != nil { ProgressView().controlSize(.small).tint(Theme.dark) }
                        else { Image(systemName:active ? "waveform":"play.fill").font(.footnote.bold()) }
                        Text(request == nil ? action:"Loading").font(Theme.label(15))
                            .lineLimit(1).minimumScaleFactor(0.75)
                    }.padding(.horizontal,17).frame(minHeight:44)
                        .background(Theme.lime,in:Capsule()).foregroundStyle(Theme.dark)
                }.disabled(request != nil).accessibilityIdentifier(recent == nil ? "hero-play":"hero-resume")
            }.frame(maxWidth:.infinity,alignment:.leading)
            Button(action:openDetail) {
                RecordSleeve(url:recent?.item.cover ?? show.cover,title:show.title,size:size,reveal:0.49,fallbackURL:show.cover)
                    .rotationEffect(.degrees(5))
            }.padding(.trailing,vertical ? 0:-size*0.19)
                .accessibilityHidden(true)
        }.buttonStyle(.plain).foregroundStyle(.white).multilineTextAlignment(.leading)
            .padding(.leading,20).padding(.trailing,vertical ? 20:0).padding(.vertical,22)
            .frame(maxWidth:.infinity,minHeight:211,alignment:.leading)
            .background {
                ZStack {
                    Theme.dark
                    LinearGradient(colors:[.clear,Color(red:0.12,green:0.36,blue:0.26)],
                                   startPoint:.leading,endPoint:.trailing)
                    ForEach(0..<6,id:\.self) { index in
                        Circle().stroke(.white.opacity(0.075),lineWidth:0.9)
                            .frame(width:size * (1.45+CGFloat(index)*0.19))
                            .offset(x:width*0.30,y:size*0.06)
                    }
                }
            }.clipShape(.rect(cornerRadius:25,style:.continuous))
            .onDisappear { request?.cancel(); request = nil }
            .alert("Couldn’t start the episode",isPresented:Binding(get:{issue != nil},set:{ if !$0 { issue = nil } })) {
                Button("View show") { nav.show(show) }
                Button("Cancel",role:.cancel) {}
            } message: { Text(issue ?? "") }
    }

    private func openDetail() {
        request?.cancel()
        request = nil
        if let item = recent?.item { nav.panel = .episode(item) }
        else { nav.show(show) }
    }

    private func play() {
        if let item = recent?.item { openPlayer(item); return }
        guard request == nil else { return }
        request = Task {
            defer { if !Task.isCancelled { request = nil } }
            do {
                let feed = try await library.load(show)
                try Task.checkCancellation()
                guard nav.section == .discover, nav.stack.isEmpty, nav.panel == nil else { return }
                guard let episode = feed.episodes.first else { throw PodError.noEpisodes }
                openPlayer(QueueItem(show:feed.show,episode:episode))
            } catch { if !Task.isCancelled { issue = error.localizedDescription } }
        }
    }

    private func openPlayer(_ item:QueueItem) {
        if audio.current?.id == item.id {
            if !audio.engaged { audio.resume() }
        } else { audio.start(item) }
        nav.panel = .player
    }
}

private enum Topic:String,CaseIterable {
    case comedy = "Comedy", crime = "True crime", science = "Science"
    case news = "News", history = "History", business = "Business"

    var symbol:String {
        switch self {
        case .comedy: return "theatermasks.fill"
        case .crime: return "magnifyingglass"
        case .science: return "atom"
        case .news: return "newspaper.fill"
        case .history: return "building.columns.fill"
        case .business: return "chart.line.uptrend.xyaxis"
        }
    }
    var paper:Color {
        switch self {
        case .comedy: return Theme.pair(0xFFD4AB,0x60351E)
        case .crime: return Theme.pair(0xCCD6F4,0x2F3957)
        case .science: return Theme.pair(0xC3E8DA,0x154C41)
        case .news: return Theme.pair(0xF2E7AB,0x554518)
        case .history: return Theme.pair(0xEDCFCD,0x553234)
        case .business: return Theme.pair(0xD8E7B7,0x3E522C)
        }
    }
    var ink:Color {
        switch self {
        case .comedy: return Theme.pair(0xA64615,0xFFB576)
        case .crime: return Theme.pair(0x495A96,0xBBC8FF)
        case .science: return Theme.pair(0x166D62,0x88DCC3)
        case .news: return Theme.pair(0x97701D,0xF3D987)
        case .history: return Theme.pair(0x994054,0xEEB3B1)
        case .business: return Theme.pair(0x496517,0xCCEB9A)
        }
    }
}

private struct TopicLabel:View {
    let topic:Topic
    var body:some View {
        HStack {
            Text(topic.rawValue).font(Theme.label(16,relativeTo:.body)).foregroundStyle(Theme.ink)
                .lineLimit(2).minimumScaleFactor(0.9).multilineTextAlignment(.leading)
            Spacer(minLength:4)
            Image(systemName:topic.symbol).font(.system(size:43,weight:.medium)).foregroundStyle(topic.ink)
                .rotationEffect(.degrees(-13)).offset(x:10,y:8).frame(width:37).accessibilityHidden(true)
        }.frame(maxWidth:.infinity,minHeight:68,alignment:.leading).padding(.horizontal,15)
            .background(topic.paper).clipShape(.rect(cornerRadius:16)).contentShape(.rect(cornerRadius:16))
    }
}

struct DemoButton: View {
    @Environment(Navigation.self) private var nav
    @EnvironmentObject private var audio: Playback

    var body: some View {
        Button {
            audio.demo()
            nav.panel = .player
        } label: {
            HStack(spacing:12) {
                Image(systemName:"waveform").font(.title2.bold()).foregroundStyle(Theme.lime)
                    .frame(width:46,height:46).background(Theme.dark,in:.rect(cornerRadius:13))
                VStack(alignment:.leading,spacing:4) {
                    Text("Real podcast mix").font(.headline)
                    Text("51 sec · 12 clips · Explicit").font(.subheadline).foregroundStyle(Theme.soft)
                }
                Spacer()
                Image(systemName:"play.circle.fill").font(.title).foregroundStyle(Theme.green)
            }.frame(maxWidth:.infinity).contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityIdentifier("real-mix")
            .accessibilityLabel("Play real podcast mix with filtering. 51 seconds. Explicit language.")
            .accessibilityHint("Uses \(audio.preferredEngine.rawValue) with \(audio.lookahead.title) of lookahead.")
    }
}

struct Poster: View {
    let show: Podcast
    let size:CGFloat
    @Environment(Navigation.self) private var nav
    var body:some View {
        Button { nav.show(show) } label: {
            VStack(alignment:.leading,spacing:0) {
                Cover(url:show.cover,title:show.title,size:size,radius:15)
                Text(show.title).font(Theme.label(15))
                    .lineLimit(2).multilineTextAlignment(.leading).padding(.top,10)
                if !show.author.isEmpty {
                    Text(show.author).font(.caption).foregroundStyle(Theme.soft).lineLimit(1).padding(.top,2)
                }
            }.frame(width:size,alignment:.leading).contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityIdentifier("poster-"+(show.appleID ?? show.id))
    }
}

struct PodcastRow: View {
    let show:Podcast
    var number:Int? = nil
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    var body:some View {
        Button { nav.show(show) } label: {
            HStack(spacing:12) {
                if let number { Text("\(number)").font(.footnote.weight(.bold).monospacedDigit()).foregroundStyle(Theme.soft).frame(width:21) }
                Cover(url:show.cover,title:show.title,size:63,radius:12)
                VStack(alignment:.leading,spacing:5) {
                    Text(show.title).font(.system(.body,design:.rounded,weight:.semibold)).lineLimit(2)
                    Text(show.author.nonempty ?? show.genre ?? "Podcast").font(.subheadline).foregroundStyle(Theme.soft).lineLimit(1)
                }.frame(maxWidth:.infinity,alignment:.leading)
                Image(systemName:library.follows(show) ? "checkmark.circle.fill":"chevron.right")
                    .font(.footnote.weight(.bold)).foregroundStyle(library.follows(show) ? Theme.green:Theme.soft)
            }.padding(.vertical,11).multilineTextAlignment(.leading).contentShape(Rectangle())
        }.buttonStyle(.plain).overlay(alignment:.bottom) { Divider() }
            .accessibilityIdentifier("show-\(show.appleID ?? show.id)")
    }
}

struct LinkRow: View {
    let item:SourceLink
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var shelf
    var body:some View {
        Button { nav.panel = .external(item) } label: {
            HStack(spacing:12) {
                Cover(url:item.cover,title:item.name,size:58,radius:10,wide:item.provider == .youtube)
                VStack(alignment:.leading,spacing:5) {
                    Text(item.name).font(.headline).lineLimit(2)
                    Text(item.author.nonempty ?? "\(item.provider.rawValue) \(item.kind.rawValue)")
                        .font(.caption).foregroundStyle(Theme.soft).lineLimit(1)
                }.frame(maxWidth:.infinity,alignment:.leading)
                Image(systemName:"play.circle").font(.title2).foregroundStyle(Theme.accent(item.provider))
            }.contentShape(Rectangle()).padding(.vertical,11)
        }.multilineTextAlignment(.leading).buttonStyle(.plain)
            .overlay(alignment:.bottom) { Divider() }
            .accessibilityIdentifier("source-" + item.id)
            .contextMenu {
                Button(shelf.saved(item) ? "Remove from Library":"Save to Library", systemImage:"bookmark") {
                    shelf.toggle(item)
                }
                ShareLink(item:item.url)
            }
    }
}

struct LibraryView:View {
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    var body:some View {
        @Bindable var nav = nav
        VStack(spacing:0) {
            Picker("Library",selection:$nav.libraryTab) {
                Text("Shows").tag(0)
                Text("Saved").tag(1)
                Text("History").tag(2)
            }.pickerStyle(.segmented).padding(.horizontal,20).padding(.vertical,10)
            ScrollView {
                LazyVStack(alignment:.leading,spacing:0) {
                    switch nav.libraryTab {
                    case 0:
                        if library.following.isEmpty {
                            Notice(symbol:"square.stack",title:"Follow your first podcast",detail:"Search by name or use the + button to add an RSS feed.",actionName:"Find a show") { nav.find() }.padding(.top,45)
                        } else {
                            SectionTitle(title:"Following",detail:"\(library.following.count)").padding(.top,12)
                            ScrollView(.horizontal) {
                                LazyHStack(alignment:.top,spacing:14) {
                                    ForEach(library.following) { show in
                                        Poster(show:show,size:114).contextMenu {
                                            Button("Unfollow",systemImage:"minus.circle",role:.destructive) { library.toggle(show) }
                                        }
                                    }
                                }.padding(.horizontal,20)
                            }.scrollIndicators(.hidden).padding(.horizontal,-20).padding(.top,13)
                            SectionTitle(title:"New episodes").padding(.top,26)
                            if library.checkingFeeds && library.latest.isEmpty { ProgressView().padding(10) }
                            if let message = library.refreshError { Text(message).font(.footnote).foregroundStyle(Theme.soft).padding(.top,12) }
                            ForEach(library.latest) { item in EpisodeRow(item:item,showName:true) }
                        }
                    case 1:
                        if library.links.isEmpty && library.saved.isEmpty {
                            Notice(symbol:"bookmark",title:"Listen later",detail:"Bookmark an episode or save a Spotify or YouTube link.",actionName:"Add a link") { nav.panel = .add("") }.padding(.top,45)
                        }
                        if !library.links.isEmpty {
                            SectionTitle(title:"Links").padding(.top,12)
                            ForEach(library.links) { LinkRow(item:$0) }
                        }
                        if !library.saved.isEmpty {
                            SectionTitle(title:"Episodes").padding(.top,18)
                            ForEach(library.saved) { EpisodeRow(item:$0,showName:true) }
                        }
                    default:
                        if library.recent.isEmpty {
                            Notice(symbol:"clock",title:"Your listening history",detail:"Podcasts you play here will show up with your last position.").padding(.top,45)
                        } else {
                            ForEach(library.recent) { EpisodeRow(item:$0.item,showName:true) }
                        }
                    }
                }.padding(.horizontal,20).padding(.bottom,26)
            }
            .task { await library.refresh() }
            .refreshable { await library.refresh(force:true) }
        }
    }
}

import SwiftUI

struct DiscoverView: View {
    @EnvironmentObject private var nav:Navigation
    @EnvironmentObject private var library:Library
    @ScaledMetric private var size:CGFloat = 130

    var body:some View {
        let shows = library.chart
        ScrollView {
            LazyVStack(alignment:.leading,spacing:0) {
                DetectorGuideLink().padding(.bottom,10)
                LabEntry().padding(.bottom,16)
                if let top = shows.first {
                    Hero(show:top)
                    HStack(spacing:7) {
                        ForEach(Provider.allCases) { p in
                            Button { nav.find(on:p) } label: {
                                HStack(spacing:5) {
                                    Image(systemName:p.symbol).foregroundStyle(Theme.accent(p))
                                    Text(p == .rss ? "RSS" : p.rawValue).lineLimit(1).minimumScaleFactor(0.72)
                                }.font(.system(.subheadline,design:.rounded,weight:.semibold))
                                 .frame(maxWidth:.infinity,minHeight:42)
                                 .background(Theme.tile,in:Capsule()).overlay(Capsule().stroke(Theme.line,lineWidth:0.9))
                            }.accessibilityLabel("Search " + p.rawValue)
                        }
                    }.buttonStyle(.plain).padding(.top,15)
                    DemoButton()
                        .padding(.vertical,11).padding(.horizontal,14)
                        .background(Theme.wash,in:.rect(cornerRadius:17)).padding(.top,16)
                    if let recent = library.recent.first(where: { !$0.finished && $0.seconds > 1 }) {
                        SectionTitle(title:"Continue listening").padding(.top,25)
                        EpisodeRow(item:recent.item,showName:true)
                    }
                    SectionTitle(title:library.popular ? "Popular now":"Starter shows",
                                 detail:library.popular ? Directory.market.uppercased() + "  ·  Apple Podcasts" : "")
                    .padding(.top,24).padding(.bottom,13)
                    ScrollView(.horizontal) {
                        LazyHStack(alignment:.top,spacing:14) {
                            ForEach(Array(shows.dropFirst().prefix(8))) { show in
                                Poster(show:show,size:min(170,size))
                            }
                        }.padding(.horizontal,20)
                    }.scrollIndicators(.hidden).padding(.horizontal,-20)
                    if shows.count > 9 {
                        SectionTitle(title:"More to explore").padding(.top,24).padding(.bottom,6)
                        ForEach(Array(shows.dropFirst(9).enumerated()), id:\.element.id) { offset,show in
                            PodcastRow(show:show,number:offset + 10)
                        }
                    } else if !library.popular {
                        Text("Live charts are unavailable. Pull down to retry.").font(.footnote).foregroundStyle(Theme.soft).padding(.top,16)
                    }
                } else {
                    ProgressView("Loading shows…").frame(maxWidth:.infinity,minHeight:270)
                }
            }.padding(.horizontal,20).padding(.top,7).padding(.bottom,24)
        }.refreshable { await library.loadCharts(force:true) }.task { await library.loadCharts() }
    }
}

struct DemoButton: View {
    @EnvironmentObject private var nav: Navigation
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
                    Text("51 sec · 12 clips · Explicit").font(.caption).foregroundStyle(Theme.soft)
                }
                Spacer()
                Image(systemName:"play.circle.fill").font(.title).foregroundStyle(Theme.green)
            }.frame(maxWidth:.infinity).contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityIdentifier("real-mix")
            .accessibilityLabel("Play real podcast mix with filtering. 51 seconds. Explicit language.")
    }
}

private struct Hero: View {
    @EnvironmentObject private var nav:Navigation
    @EnvironmentObject private var library:Library
    @Environment(\.dynamicTypeSize) private var type
    let show: Podcast
    var body:some View {
        Button { nav.show(show) } label: {
            let vertical = type.isAccessibilitySize
            let layout = vertical ? AnyLayout(VStackLayout(alignment:.leading,spacing:14)) : AnyLayout(HStackLayout(spacing:14))
            layout {
                VStack(alignment:.leading,spacing:0) {
                    HStack(spacing:5) {
                        Image(systemName:"chart.line.uptrend.xyaxis").font(.system(size:12,weight:.bold))
                        Eyebrow(text:library.popular ? "Top show":"Featured")
                    }.foregroundStyle(Theme.lime)
                    Text(show.title).font(.system(.title,design:.rounded,weight:.bold)).tracking(-0.8).lineLimit(3)
                        .minimumScaleFactor(0.72).padding(.top,9)
                    if !show.author.isEmpty {
                        Text(show.author).font(.subheadline.weight(.medium)).foregroundStyle(Color.white.opacity(0.76)).lineLimit(2).padding(.top,3)
                    }
                    HStack(spacing:7) {
                        Text("View show")
                        Image(systemName:"arrow.right")
                    }.font(.system(.footnote,design:.rounded,weight:.bold))
                        .foregroundStyle(Theme.dark).padding(.horizontal,15).frame(minHeight:38)
                        .background(Theme.lime,in:Capsule()).padding(.top,16)
                }.frame(maxWidth:.infinity,alignment:.leading)
                Cover(url:show.cover,title:show.title,size:vertical ? 150:134,radius:16)
                    .shadow(color:.black.opacity(0.22),radius:12,y:6)
            }
            .foregroundStyle(.white).multilineTextAlignment(.leading).padding(19).frame(minHeight:194)
            .background {
                ZStack {
                    Theme.dark
                    Circle().fill(.white.opacity(0.035)).frame(width:310,height:310).offset(x:123,y:18)
                    Circle().stroke(.white.opacity(0.065),lineWidth:1).frame(width:246,height:246).offset(x:115,y:20)
                }
            }.clipShape(.rect(cornerRadius:26,style:.continuous)).contentShape(.rect(cornerRadius:26))
        }.buttonStyle(.plain).accessibilityIdentifier("hero")
    }
}

struct Poster: View {
    let show: Podcast
    let size:CGFloat
    @EnvironmentObject private var nav:Navigation
    var body:some View {
        Button { nav.show(show) } label: {
            VStack(alignment:.leading,spacing:0) {
                Cover(url:show.cover,title:show.title,size:size)
                Text(show.title).font(.system(.subheadline,design:.rounded,weight:.bold))
                    .lineLimit(2).multilineTextAlignment(.leading).padding(.top,9)
                if !show.author.isEmpty {
                    Text(show.author).font(.caption).foregroundStyle(Theme.soft).lineLimit(1).padding(.top,3)
                }
            }.frame(width:size,alignment:.leading).contentShape(Rectangle())
        }.buttonStyle(.plain)
    }
}

struct PodcastRow: View {
    let show:Podcast
    var number:Int? = nil
    @EnvironmentObject private var nav:Navigation
    @EnvironmentObject private var library:Library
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
    @EnvironmentObject private var nav:Navigation
    @EnvironmentObject private var shelf:Library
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
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var library: Library
    var body:some View {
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
                            if library.checkingFeeds { ProgressView().padding(10) }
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

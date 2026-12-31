import SwiftUI

enum Area: String, CaseIterable {
    case discover = "Discover", library = "Library", search = "Search"
    var icon:String {
        switch self { case .discover: return "safari"; case .library: return "square.stack"; case .search: return "magnifyingglass" }
    }
}

enum Panel: Identifiable {
    case phoneCheck(UUID), advanced, connections
    case episodeLab(QueueItem,Double)
    case add(String), preferences, lab, player, external(SourceLink), episode(QueueItem), preview(QueueItem,Double)
    var id: String {
        switch self {
        case .add: return "add"
        case .lab: return "lab"
        case .advanced: return "advanced"
        case .connections: return "connections"
        case .phoneCheck(let uuid): return uuid.uuidString
        case .episodeLab(let item,_): return "lab"+item.id
        case .preferences: return "preferences"
        case .player: return "player"
        case .external(let item): return item.id
        case .episode(let item): return "detail" + item.id
        case .preview(let item,_): return "preview" + item.id
        }
    }
}

@MainActor @Observable final class Navigation {
    var section:Area = .discover
    var stack: [Podcast] = []
    var panel: Panel?
    var provider: Provider = .rss
    var term = ""
    var libraryTab = 0
    func tab(_ area:Area) {
        stack = []
        section = area
    }
    func show(_ show:Podcast) { panel = nil; stack.append(show) }
    func find(_ query:String = "", on source:Provider = .rss) {
        term = query
        provider = source
        tab(.search)
    }
}

@main
struct CutlinePods: App {
    @State private var library: Library
    @StateObject private var audio: Playback
    @State private var nav = Navigation()
    @StateObject private var services = Connections()
    @Environment(\.scenePhase) private var phase

    init() {
        let file: URL? = ProcessInfo.processInfo.arguments.contains("-podUITest") ?
            FileManager.default.temporaryDirectory.appendingPathComponent("tests-\(UUID()).json") : nil
        let shelf = Library(file:file)
        #if targetEnvironment(simulator)
        if file != nil, ProcessInfo.processInfo.arguments.contains("-includeSpeechFixture"),
           let url = Bundle.main.url(forResource:"Example",withExtension:"wav") {
            let fixture = QueueItem(show:QueueItem.example.show,
                                    episode:Episode(id:"fixture",title:"Test speech",audio:url,duration:23.555,explicit:true))
            shelf.toggle(fixture)
        }
        #endif
        _library = State(initialValue:shelf)
        _audio = StateObject(wrappedValue:Playback(library:shelf))
    }

    @ViewBuilder private var startScreen:some View {
        #if DEBUG && targetEnvironment(simulator)
        let args = ProcessInfo.processInfo.arguments
        if args.contains("-podUITest") && args.contains("-testSpeechInspector") {
            SpeechInspectorFixture()
        } else if args.contains("-podUITest") && args.contains("-testSpotifyShare") {
            ShareLink("Share episode",item:URL(string:"https://open.spotify.com/episode/7makk4oTQel546B0PZlDM5?si=123")!)
        } else { Home() }
        #else
        Home()
        #endif
    }

    var body: some Scene {
        WindowGroup {
            startScreen
                .environment(nav).environment(library)
                .environmentObject(audio).environmentObject(services)
                .tint(Theme.green)
                .task {
                    let args = ProcessInfo.processInfo.arguments
                    if let i = args.firstIndex(of:"-checkDetectorPair"), i+1 < args.count,
                       let id = UUID(uuidString:args[i+1]) {
                        nav.panel = .phoneCheck(id)
                    } else if let i = args.firstIndex(of:"-checkFullPlayer"), i+1 < args.count,
                              let id = UUID(uuidString:args[i+1]) {
                        await EpisodePhoneCheck.run(id)
                    } else if let i = args.firstIndex(of:"-checkPodcastPlayer"), i+1 < args.count,
                              let id = UUID(uuidString:args[i+1]) {
                        await EpisodePhoneCheck.run(id,listener:audio)
                    } else if let i = args.firstIndex(of:"-readPodcastDefault"), i+1 < args.count,
                              let id = UUID(uuidString:args[i+1]) {
                        EpisodePhoneCheck.settings(id,listener:audio)
                    } else { await ListeningCheck.runIfRequested() }
                }
                .task(id:phase) {
                    guard phase == .active else { return }
                    var pending = await Task.detached { SharedLinks.pending() }.value
                    #if DEBUG && targetEnvironment(simulator)
                    let args = ProcessInfo.processInfo.arguments
                    if args.contains("-podUITest") {
                        guard args.contains("-testSpotifyImport") else { return }
                        pending = pending.filter { $0.code == "7makk4oTQel546B0PZlDM5" }
                    }
                    #endif
                    guard !Task.isCancelled, !pending.isEmpty, library.importLinks(pending) else { return }
                    if nav.panel == nil && nav.stack.isEmpty {
                        nav.libraryTab = 1
                        nav.tab(.library)
                    }
                    await Task.detached { [pending] in
                        for link in pending { SharedLinks.remove(link) }
                    }.value
                    for link in pending.reversed() { await library.enrich(link) }
                }
                .onOpenURL { url in
                    if url.scheme == "cutlinepods" && url.host == "spotify-callback" { services.callback(url) }
                }
                .onChange(of:phase) { _, newValue in services.scene(newValue) }
        }
    }
}

struct Home: View {
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library

    var body: some View {
        @Bindable var nav = nav
        NavigationStack(path:$nav.stack) {
            VStack(spacing:0) {
                HStack(spacing:9) {
                    if nav.section == .discover { Brand() }
                    else {
                        Text(nav.section.rawValue).font(Theme.display(31,relativeTo:.largeTitle)).tracking(-0.9)
                            .accessibilityAddTraits(.isHeader)
                    }
                    Spacer()
                    CircleControl(icon:"plus",label:"Add a link") { nav.panel = .add("") }
                    CircleControl(icon:"gearshape",label:"Settings") { nav.panel = .preferences }
                }.padding(.horizontal,20).padding(.vertical,9)
                switch nav.section {
                case .discover: DiscoverView()
                case .library: LibraryView()
                case .search: SearchView()
                }
            }
            .page()
            .toolbar(.hidden,for:.navigationBar)
            .navigationDestination(for:Podcast.self) { show in ShowView(initial:show,cached:library.cached(show)) }
        }
        .safeAreaInset(edge:.bottom,spacing:0) { Dock() }
        .sheet(item:$nav.panel) { panel in
            Group {
                switch panel {
                case .add(let seed): AddLink(seed:seed)
                case .preferences: SettingsView()
                case .advanced: SettingsView(open:.advanced)
                case .connections: SettingsView(open:.connections)
                case .lab: DetectorLab()
                case .phoneCheck(let id): DetectorLab(check:id)
                case .episodeLab(let item,let start): DetectorLab(episode:item,offset:start)
                case .player: PlayerView()
                case .external(let link): ServicePlayer(link:link)
                case .episode(let item): EpisodeDetail(item:item)
                case .preview(let item,let start): PreviewView(item:item,offset:start)
                }
            }.presentationDragIndicator(.visible).presentationBackground(Theme.paper)
        }
        .alert("Your library", isPresented:Binding(get:{library.saveError != nil},set:{ if !$0 { library.saveError = nil } })) {
            Button("OK",role:.cancel) { library.saveError = nil }
        } message: { Text(library.saveError ?? "") }
    }
}

private struct Dock: View {
    @EnvironmentObject private var audio:Playback
    @Environment(Navigation.self) private var nav

    var body:some View {
        VStack(spacing:0) {
            if let current = audio.current {
                HStack(spacing:6) {
                    Button { nav.panel = .player } label: {
                        HStack(spacing:10) {
                            Cover(url:current.cover,title:current.show.title,size:43,radius:9,fallbackURL:current.show.cover)
                            VStack(alignment:.leading,spacing:3) {
                                Text(current.episode.title).font(.subheadline.weight(.semibold)).lineLimit(1)
                                Text(audio.issue == nil ? current.show.title : "Playback interrupted · Tap to retry")
                                    .font(.caption).foregroundStyle(.white.opacity(0.72)).lineLimit(1)
                            }.frame(maxWidth:.infinity,alignment:.leading)
                        }.contentShape(Rectangle())
                    }.accessibilityLabel("Now playing, \(current.episode.title)")
                    Button { audio.toggle() } label: {
                        Image(systemName:audio.engaged ? "pause.fill":"play.fill")
                            .font(.system(size:20,weight:.semibold)).frame(width:44,height:44)
                    }.foregroundStyle(Theme.lime).accessibilityLabel(audio.engaged ? "Pause episode":"Play episode")
                    Button { audio.jump(30) } label: {
                        Image(systemName:"goforward.30").font(.system(size:21,weight:.semibold)).frame(width:44,height:44)
                    }.accessibilityLabel("Forward 30 seconds")
                }.buttonStyle(.plain).foregroundStyle(Color.white)
                    .padding(.vertical,9).padding(.horizontal,10)
                    .background(Theme.dark)
                    .overlay(alignment:.bottom) {
                        GeometryReader { proxy in
                            Rectangle().fill(Theme.lime).frame(width:proxy.size.width * max(0,min(1,audio.position/max(1,audio.length))))
                        }.frame(height:3)
                    }.clipShape(.rect(cornerRadius:18)).padding(.horizontal,12).padding(.top,4)
            }
            HStack(spacing:0) {
                ForEach(Area.allCases,id:\.self) { choice in
                    let active = nav.section == choice && nav.stack.isEmpty
                    Button { nav.tab(choice) } label: {
                        VStack(spacing:4) {
                            Image(systemName:choice.icon).symbolVariant(active ? .fill:.none).font(.system(size:22,weight:active ? .bold:.medium))
                            Text(choice.rawValue).font(Theme.label(11,relativeTo:.caption2))
                        }.frame(maxWidth:.infinity,minHeight:51).contentShape(Rectangle())
                    }.foregroundStyle(active ? Theme.green:Theme.soft)
                        .accessibilityAddTraits(active ? .isSelected:[])
                }
            }.buttonStyle(.plain).padding(.vertical,5)
        }.background(Theme.paper.ignoresSafeArea(edges:.bottom))
         .overlay(alignment:.top) { if audio.current == nil { Divider() } }
    }
}

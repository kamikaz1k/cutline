import SwiftUI

struct SearchView: View {
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    @EnvironmentObject private var services: Connections
    @Environment(\.openURL) private var openURL
    @FocusState private var editing: Bool
    @State private var results = [Podcast]()
    @State private var matches = [SourceLink]()
    @State private var failure: String?
    @State private var busy = false
    @State private var submission = 0
    @State private var submitted = ""
    @State private var completedID: String?
    private var completed: Bool { completedID == requestID }
    private var source: Provider { nav.provider }
    private var term: String { nav.term.trimmed }
    @State private var opener = LinkOpener()
    private var link: Result<EntryLink,Error>? { EntryLink.detect(term) }
    private var canSearch: Bool {
        switch source {
        case .rss: return true
        case .spotify: return services.spotifyToken != nil
        case .youtube: return !services.youtubeKey.isEmpty
        }
    }
    private var requestID: String { "\(source.rawValue)|\(canSearch)|\(submission)|\(term)" }

    var body: some View {
        @Bindable var nav = nav
        let detected = link
        VStack(spacing:0) {
            HStack(spacing:10) {
                Image(systemName:detected == nil ? "magnifyingglass":"link").fontWeight(.medium).foregroundStyle(Theme.soft)
                TextField(source == .rss ? "Search podcasts or paste a link" : "Search \(source.rawValue) or paste a link",text:$nav.term)
                    .autocorrectionDisabled().textInputAutocapitalization(.never).submitLabel(detected == nil ? .search:.go).focused($editing)
                    .onSubmit { submit() }.accessibilityIdentifier("search-text")
                if !nav.term.isEmpty {
                    Button { nav.term = ""; editing = true } label: {
                        Image(systemName:"xmark.circle.fill").foregroundStyle(Theme.soft).frame(width:35,height:42)
                    }.accessibilityLabel("Clear search")
                }
            }.padding(.horizontal,14).frame(minHeight:50)
                .background(Theme.tile,in:.rect(cornerRadius:16))
                .overlay(RoundedRectangle(cornerRadius:16).stroke(editing ? Theme.green:Theme.line,lineWidth:1.2))
                .padding(.top,9)
            if detected == nil {
                Picker("Search source",selection:$nav.provider) {
                    ForEach(Provider.allCases) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).padding(.vertical,14)
                    .onChange(of:nav.provider) { _,_ in
                        submitted = ""
                        if !canSearch && term.isEmpty { editing = false }
                    }
            }
            ScrollView {
                LazyVStack(alignment:.leading,spacing:0) {
                    if let detected {
                        LinkAction(result:detected,opener:opener) { submit() }
                            .padding(.top,18)
                    } else if source != .rss {
                        serviceSearch
                    } else if term.isEmpty {
                        quickLinks
                        SectionTitle(title:"Explore shows").padding(.top,23)
                        ForEach(library.chart.prefix(8)) { PodcastRow(show:$0) }
                    } else if term.count < 2 {
                        Text("Enter at least two characters.").font(.subheadline).foregroundStyle(Theme.soft).padding(.top,8)
                    }
                    if detected == nil && term.count >= 2 && canSearch {
                        if busy {
                            ProgressView("Searching").frame(maxWidth:.infinity).padding(.top,30)
                        } else if let failure {
                            Notice(title:"Search unavailable",detail:failure,actionName:"Try again") { submit() }
                        } else if completed {
                            if results.isEmpty && matches.isEmpty {
                                Notice(symbol:"magnifyingglass",title:"No matches",detail:"Try a different title or paste a link.",
                                       actionName:"Add a link") { nav.panel = .add("") }
                            } else {
                                SectionTitle(title:source == .rss ? "Shows" : source.rawValue,
                                             detail:"\(results.count + matches.count) results").padding(.top,10)
                                ForEach(results) { PodcastRow(show:$0) }
                                ForEach(matches) { LinkRow(item:$0) }
                            }
                        }
                    }
                }.padding(.bottom,25)
            }.scrollDismissesKeyboard(.interactively).scrollIndicators(.hidden)
        }.padding(.horizontal,20)
            .onAppear { editing = nav.term.isEmpty && canSearch }
            .task { await library.loadCharts() }
            .onChange(of:term) { _,_ in opener.cancel(keeping:link) }
            .onDisappear { opener.cancel() }
            .task(id:requestID) { await search() }
    }

    private var quickLinks: some View {
        Button { nav.panel = .add("") } label: {
            Label("Add a podcast or video by link",systemImage:"link.badge.plus")
                .font(.subheadline.weight(.semibold)).foregroundStyle(Theme.green)
                .frame(maxWidth:.infinity,minHeight:48).background(Theme.wash,in:.rect(cornerRadius:14))
        }.buttonStyle(.plain)
    }

    @ViewBuilder private var serviceSearch: some View {
        VStack(alignment:.leading,spacing:14) {
            if !canSearch {
                SourceTag(source:source)
                Text(source == .youtube ? "Add a video or playlist" : "Add a show or episode")
                    .font(.system(.title2,design:.rounded,weight:.bold))
                Text(source == .spotify
                     ? "In Spotify, tap Share and choose Cutline Pods, or paste a link above. No sign-in needed to save it."
                     : "Copy a link from YouTube and paste it above. No sign-in needed to add it.")
                    .font(.subheadline).foregroundStyle(Theme.soft).lineSpacing(3)
                Link(destination:source.searchURL(term.isEmpty ? "podcasts" : term)) {
                    Label("Search on \(source.rawValue)",systemImage:"arrow.up.right")
                }.buttonStyle(Primary())
            } else if term.count >= 2 && !completed && !busy {
                Button { submit() } label: {
                    Label("Search \(source.rawValue)",systemImage:"magnifyingglass")
                }.buttonStyle(Primary())
            }
            if !canSearch || term.isEmpty {
                Button { nav.panel = .add("") } label: {
                    Label("Paste a \(source.rawValue) link",systemImage:"link").font(.subheadline.weight(.semibold))
                        .frame(maxWidth:.infinity,minHeight:45).background(Theme.wash,in:Capsule())
                }.buttonStyle(.plain).foregroundStyle(Theme.green)
                if !canSearch {
                    if source == .spotify && !services.spotifyClientID.isEmpty {
                        Button { services.signIn() } label: {
                            serviceAction("Sign in to search here")
                        }.disabled(services.authorizing)
                    } else {
                        Button { nav.panel = .connections } label: {
                            serviceAction("Set up in-app search")
                        }
                    }
                    if source == .spotify, let message = services.message {
                        Text(message).font(.footnote).foregroundStyle(Theme.soft)
                    }
                }
            }
        }.padding(.vertical,12).frame(maxWidth:.infinity,alignment:.leading)
    }

    private func serviceAction(_ title:String) -> some View {
        Text(title).font(.subheadline.weight(.medium))
            .frame(maxWidth:.infinity,minHeight:44).contentShape(Rectangle())
    }

    private func submit() {
        editing = false
        if let link {
            if case .success(let entry) = link { opener.open(entry,library:library,nav:nav) }
            return
        }
        if source != .rss && !canSearch && !term.isEmpty {
            openURL(source.searchURL(term))
            return
        }
        submitted = term
        submission += 1
    }

    private func search() async {
        // Returning from a show restarts .task even when the query is unchanged.
        guard !Task.isCancelled, !completed else { return }
        let id = requestID
        busy = false
        failure = nil
        completedID = nil
        let value = term
        let channel = source
        guard canSearch, link == nil, value.count >= 2, channel == .rss || submitted == value else { return }
        busy = true
        defer { if !Task.isCancelled { busy = false } }
        do {
            if submitted != value { try await Task.sleep(for:.milliseconds(550)) }
            switch channel {
            case .rss:
                let shows = try await Directory.shared.search(value)
                try Task.checkCancellation()
                matches = []
                results = shows
            case .youtube:
                let hits = try await Directory.shared.youtube(value,key:services.youtubeKey,bundleID:Bundle.main.bundleIdentifier ?? "")
                try Task.checkCancellation()
                results = []
                matches = hits
            case .spotify:
                guard let token = services.spotifyToken else { return }
                let hits = try await Directory.shared.spotify(value,token:token)
                try Task.checkCancellation()
                results = []
                matches = hits
            }
            completedID = id
        } catch { if !Task.isCancelled { failure = error.localizedDescription } }
    }
}

struct AddLink: View {
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    @FocusState private var typing: Bool
    @State private var text: String
    @State private var opener = LinkOpener()

    init(seed: String) {
        _text = State(initialValue:seed)
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:20) {
                    Text("Add a link").font(.system(.largeTitle,design:.rounded,weight:.bold)).tracking(-1)
                    Text("Paste a link from Spotify, YouTube or Apple Podcasts, or enter an RSS feed.")
                        .font(.subheadline).lineSpacing(3).foregroundStyle(Theme.soft)
                    VStack(alignment:.leading,spacing:10) {
                        TextField("Paste a link",text:$text,axis:.vertical)
                            .lineLimit(2...4).font(.body).textInputAutocapitalization(.never)
                            .keyboardType(.URL).autocorrectionDisabled().focused($typing)
                            .disabled(opener.busy).accessibilityIdentifier("link-field")
                        HStack {
                            PasteButton(payloadType:String.self) { strings in text = strings.first ?? ""; typing = false }
                                .controlSize(.small).disabled(opener.busy)
                            Spacer()
                            if !text.isEmpty { Button("Clear") { text = "" }.font(.subheadline).disabled(opener.busy) }
                        }
                    }.padding(15).background(Theme.tile,in:.rect(cornerRadius:18))
                        .overlay(RoundedRectangle(cornerRadius:18).stroke(Theme.line))
                    if !text.trimmed.isEmpty {
                        let result = Result { try EntryLink.parse(text) }
                        LinkAction(result:result,opener:opener) {
                            typing = false
                            if case .success(let entry) = result { opener.open(entry,library:library,nav:nav) }
                        }
                    }
                    if text.isEmpty {
                        Button { nav.panel = nil; nav.find() } label: {
                            Label("Search for a podcast",systemImage:"magnifyingglass").font(.subheadline.weight(.semibold))
                        }
                    }
                }.padding(22)
            }.page().scrollDismissesKeyboard(.interactively)
                .toolbar { Button("Cancel") { opener.cancel(); nav.panel = nil } }
                .onAppear { typing = text.isEmpty }
                .onDisappear { opener.cancel() }
                .onChange(of:text) { _,_ in opener.cancel(keeping:EntryLink.detect(text)) }
        }
    }
}

private struct LinkAction: View {
    let result: Result<EntryLink,Error>
    let opener: LinkOpener
    let action: () -> Void

    var body: some View {
        switch result {
        case .failure(let error):
            Label(error.localizedDescription,systemImage:"exclamationmark.circle")
                .font(.subheadline).foregroundStyle(Theme.soft)
                .fixedSize(horizontal:false,vertical:true)
        case .success(let entry):
            VStack(spacing:12) {
                if case .source(let source) = entry {
                    LinkPreview(source:source,opener:opener).id(source.id)
                }
                Button(action:action) {
                    if opener.busy {
                        ProgressView().tint(Theme.paper).accessibilityLabel("Opening")
                    } else {
                        Label(entry.actionTitle,systemImage:entry.actionIcon)
                    }
                }.buttonStyle(Primary()).disabled(opener.busy).accessibilityIdentifier("add-submit")
                Text(opener.issue ?? entry.detail)
                    .font(.subheadline).foregroundStyle(opener.issue == nil ? Theme.soft : Theme.accent(.youtube))
                    .multilineTextAlignment(.center).fixedSize(horizontal:false,vertical:true)
            }
        }
    }
}

private struct LinkPreview: View {
    let source: SourceLink
    let opener: LinkOpener
    @State private var preview: SourceLink?

    var body: some View {
        let item = preview ?? source
        HStack(spacing:14) {
            if let cover = item.cover {
                Cover(url:cover,title:item.name,size:66,radius:12,wide:item.provider == .youtube)
            } else {
                Image(systemName:item.provider.symbol).font(.title2)
                    .foregroundStyle(Theme.accent(item.provider))
                    .frame(width:item.provider == .youtube ? 102:66,height:66)
                    .background(Theme.tile,in:.rect(cornerRadius:12))
            }
            VStack(alignment:.leading,spacing:5) {
                Text(item.name).font(.headline).lineLimit(2)
                    .accessibilityIdentifier("link-preview-title")
                Text(item.author.nonempty ?? item.url.host ?? item.provider.rawValue)
                    .font(.subheadline).foregroundStyle(Theme.soft).lineLimit(1)
            }.frame(maxWidth:.infinity,alignment:.leading)
        }.padding(.bottom,4)
            .task {
                // Only request public metadata for a validated provider ID.
                // Never send the pasted text, tracking parameters or private feed URLs.
                try? await Task.sleep(for:.milliseconds(300))
                guard !Task.isCancelled else { return }
                let info = await opener.metadata(source)
                if !Task.isCancelled { preview = info }
            }
    }
}

private extension EntryLink {
    var actionTitle: String {
        switch self {
        case .source(let item): return "Open \(item.kind.rawValue) from \(item.provider.rawValue)"
        case .apple(_,let episode): return episode == nil ? "Follow podcast" : "Follow show and open episode"
        case .feed: return "Follow RSS feed"
        }
    }

    var actionIcon: String {
        if case .source(let item) = self { return item.provider.symbol }
        return "plus.circle"
    }

    var detail: String {
        switch self {
        case .source(let item):
            return "Saves to your library. \(item.provider.rawValue) playback is unfiltered."
        case .apple: return "Adds this Apple Podcasts show to your Cutline library."
        case .feed(let url): return "Cutline will check \(url.host ?? "this address") for a podcast feed."
        }
    }
}

@MainActor @Observable private final class LinkOpener {
    private(set) var issue: String?
    private var request: Task<Void,Never>?
    @ObservationIgnored private var lookup: (id:String, task:Task<SourceLink,Never>)?

    // Tapping Open while the preview loads joins the same request.
    func metadata(_ source: SourceLink) async -> SourceLink {
        if let lookup, lookup.id == source.id { return await lookup.task.value }
        lookup?.task.cancel()
        let task = Task { await Directory.shared.metadata(source) }
        lookup = (source.id,task)
        return await task.value
    }

    var busy: Bool { request != nil }

    func cancel(keeping result: Result<EntryLink,Error>? = nil) {
        request?.cancel()
        request = nil
        issue = nil
        // Editing a tracking parameter doesn't change the preview.
        if case .success(.source(let source)) = result, lookup?.id == source.id { return }
        lookup?.task.cancel()
        lookup = nil
    }

    func open(_ entry: EntryLink, library: Library, nav: Navigation) {
        guard !busy else { return }
        issue = nil
        request = Task {
            defer { if !Task.isCancelled { request = nil } }
            do {
                switch entry {
                case .source(let input):
                    let link = await metadata(input)
                    try Task.checkCancellation()
                    if !library.saved(link) { library.toggle(link) }
                    nav.libraryTab = 1
                    nav.tab(.library)
                    nav.panel = .external(link)
                case .feed(let url):
                    let feed = try await library.load(Podcast(title:"",author:"",feed:url))
                    try follow(feed,nil,library:library,nav:nav)
                case .apple(let id,let episodeID):
                    let feed = try await library.load(Podcast(title:"",author:"",appleID:id))
                    var found: Episode?
                    if let episodeID {
                        found = try await Directory.shared.appleEpisode(episodeID,feed:feed)
                        guard found != nil else {
                            throw PodError.invalid("This episode isn’t in the show’s public feed. Try a different episode link.")
                        }
                    }
                    try follow(feed,found,library:library,nav:nav)
                }
            } catch {
                if !Task.isCancelled { issue = error.localizedDescription }
            }
        }
    }

    private func follow(_ feed:Feed,_ episode:Episode?,library:Library,nav:Navigation) throws {
        try Task.checkCancellation()
        if !library.follows(feed.show) { library.toggle(feed.show) }
        nav.libraryTab = 0
        nav.tab(.library)
        nav.show(feed.show)
        if let episode { nav.panel = .episode(.init(show:feed.show,episode:episode)) }
    }
}

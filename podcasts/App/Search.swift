import SwiftUI

struct SearchView: View {
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var library: Library
    @EnvironmentObject private var services: Connections
    @Environment(\.openURL) private var openURL
    @FocusState private var editing: Bool
    @State private var results = [Podcast]()
    @State private var matches = [SourceLink]()
    @State private var failure: String?
    @State private var busy = false
    @State private var submission = 0
    @State private var submitted = ""
    @State private var completed = false
    private var source: Provider { nav.provider }
    private var term: String { nav.term.trimmed }
    private var isLink: Bool {
        term.contains("://") || term.lowercased().hasPrefix("spotify:") ||
        (!term.contains(" ") && term.contains(".") && term.contains("/"))
    }
    private var canSearch: Bool {
        switch source {
        case .rss: return true
        case .spotify: return services.spotifyToken != nil
        case .youtube: return !services.youtubeKey.isEmpty
        }
    }
    private var requestID: String { "\(source.rawValue)|\(canSearch)|\(submission)|\(term)" }

    var body: some View {
        VStack(spacing:0) {
            HStack(spacing:10) {
                Image(systemName:"magnifyingglass").fontWeight(.medium).foregroundStyle(Theme.soft)
                TextField(source == .rss ? "Show, host or feed URL" : "Search \(source.rawValue) or paste a link",text:$nav.term)
                    .autocorrectionDisabled().textInputAutocapitalization(.never).submitLabel(.search).focused($editing)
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
            Picker("Search source",selection:$nav.provider) {
                ForEach(Provider.allCases) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.segmented).padding(.vertical,14)
                .onChange(of:nav.provider) { _,_ in
                    submitted = ""
                    if !canSearch && term.isEmpty { editing = false }
                }
            ScrollView {
                LazyVStack(alignment:.leading,spacing:0) {
                    if isLink {
                        Button { nav.panel = .add(term) } label: { Label("Open this link",systemImage:"link") }.buttonStyle(Primary())
                    } else if source != .rss {
                        serviceSearch
                    } else if term.isEmpty {
                        quickLinks
                        SectionTitle(title:"Explore shows").padding(.top,23)
                        ForEach(library.chart.prefix(8)) { PodcastRow(show:$0) }
                    } else if term.count < 2 {
                        Text("Enter at least two characters.").font(.subheadline).foregroundStyle(Theme.soft).padding(.top,8)
                    }
                    if !isLink && term.count >= 2 && canSearch {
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
            .task(id:requestID) { await search() }
    }

    private var quickLinks: some View {
        Button { nav.panel = .add("") } label: {
            Label("Follow by RSS or paste a link",systemImage:"link.badge.plus")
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
                Text("Search on \(source.rawValue), copy the share link, then paste it here to save it to your library.")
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
        if isLink { nav.panel = .add(term); return }
        if source != .rss && !canSearch && !term.isEmpty {
            openURL(source.searchURL(term))
            return
        }
        submitted = term
        submission += 1
    }

    private func search() async {
        busy = false
        failure = nil
        results = []
        matches = []
        completed = false
        let value = term
        let channel = source
        guard canSearch, !isLink, value.count >= 2, channel == .rss || submitted == value else { return }
        busy = true
        defer { if !Task.isCancelled { busy = false } }
        do {
            if submitted != value { try await Task.sleep(for:.milliseconds(550)) }
            switch channel {
            case .rss:
                let shows = try await Directory.shared.search(value)
                try Task.checkCancellation()
                results = shows
            case .youtube:
                let hits = try await Directory.shared.youtube(value,key:services.youtubeKey,bundleID:Bundle.main.bundleIdentifier ?? "")
                try Task.checkCancellation()
                matches = hits
            case .spotify:
                guard let token = services.spotifyToken else { return }
                let hits = try await Directory.shared.spotify(value,token:token)
                try Task.checkCancellation()
                matches = hits
            }
            completed = true
        } catch { if !Task.isCancelled { failure = error.localizedDescription } }
    }
}

struct AddLink: View {
    let seed: String
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var library: Library
    @FocusState private var typing: Bool
    @State private var text = ""
    @State private var busy = false
    @State private var issue: String?
    @State private var request: Task<Void,Never>?

    private var action: String {
        if case .source(let link) = try? EntryLink.parse(text) { return "Save & open \(link.provider.rawValue)" }
        return "Follow podcast"
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:20) {
                    Text("Add a link").font(.system(.largeTitle,design:.rounded,weight:.bold)).tracking(-1)
                    Text("Follow an RSS feed or Apple Podcasts show. Save YouTube videos, playlists and Spotify podcasts to listen later.")
                        .font(.subheadline).lineSpacing(3).foregroundStyle(Theme.soft)
                    VStack(alignment:.leading,spacing:10) {
                        TextField("Paste a link",text:$text,axis:.vertical)
                            .lineLimit(2...4).font(.body).textInputAutocapitalization(.never)
                            .keyboardType(.URL).autocorrectionDisabled().focused($typing)
                            .disabled(busy).accessibilityIdentifier("link-field")
                        HStack {
                            PasteButton(payloadType:String.self) { strings in text = strings.first ?? ""; typing = false }
                                .controlSize(.small).disabled(busy)
                            Spacer()
                            if !text.isEmpty { Button("Clear") { text = "" }.font(.subheadline).disabled(busy) }
                        }
                    }.padding(15).background(Theme.tile,in:.rect(cornerRadius:18))
                        .overlay(RoundedRectangle(cornerRadius:18).stroke(Theme.line))
                    if let issue { Text(issue).font(.subheadline).foregroundStyle(Theme.accent(.youtube)) }
                    Button { add() } label: {
                        if busy { HStack { ProgressView().tint(Theme.paper); Text("Opening link") } }
                        else { Text(action) }
                    }.buttonStyle(Primary()).disabled(text.trimmed.isEmpty || busy)
                        .opacity(text.trimmed.isEmpty ? 0.5:1).accessibilityIdentifier("add-submit")
                    if text.isEmpty {
                        Button { nav.panel = nil; nav.find() } label: {
                            Label("Search for a podcast",systemImage:"magnifyingglass").font(.subheadline.weight(.semibold))
                        }
                    }
                }.padding(22)
            }.page().scrollDismissesKeyboard(.interactively)
                .toolbar { Button("Cancel") { request?.cancel(); nav.panel = nil } }
                .onAppear { text = seed; typing = seed.isEmpty }
                .onDisappear { request?.cancel() }
                .onChange(of:text) { _,_ in issue = nil }
        }
    }

    private func add() {
        guard !busy else { return }
        busy = true
        issue = nil
        typing = false
        request = Task {
            defer { busy = false }
            do {
                switch try EntryLink.parse(text) {
                case .source(let input):
                    let link = await Directory.shared.metadata(input)
                    try Task.checkCancellation()
                    if !library.saved(link) { library.toggle(link) }
                    nav.libraryTab = 1
                    nav.tab(.library)
                    nav.panel = .external(link)
                case .feed(let url):
                    let feed = try await library.load(Podcast(title:"",author:"",feed:url))
                    try follow(feed,nil)
                case .apple(let id,let episodeID):
                    let feed = try await library.load(Podcast(title:"",author:"",appleID:id))
                    var found: Episode?
                    if let episodeID { found = try? await Directory.shared.appleEpisode(episodeID,feed:feed) }
                    try follow(feed,found)
                }
            } catch {
                if !Task.isCancelled { issue = error.localizedDescription }
            }
        }
    }

    private func follow(_ feed:Feed,_ episode:Episode?) throws {
        try Task.checkCancellation()
        if !library.follows(feed.show) { library.toggle(feed.show) }
        nav.libraryTab = 0
        nav.tab(.library)
        nav.show(feed.show)
        if let episode { nav.panel = .episode(.init(show:feed.show,episode:episode)) }
    }
}

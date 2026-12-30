import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var library: Library
    @EnvironmentObject private var nav: Navigation
    @EnvironmentObject private var audio: Playback
    @EnvironmentObject private var services: Connections
    @State private var clear = false
    @State private var speechReady: Bool?
    @State private var installing = false
    @State private var installationError: String?
    var body: some View {
        NavigationStack {
            List {
                Section {
                    DemoButton()
                    Button {
                        audio.pause(release:true)
                        nav.panel = .preview(.example,0)
                    } label: {
                        HStack(spacing:12) {
                            Image(systemName:"waveform").font(.title2).foregroundStyle(Theme.lime)
                                .frame(width:46,height:46).background(Theme.dark,in:.rect(cornerRadius:13))
                            VStack(alignment:.leading,spacing:4) {
                                Text("Synthetic sound check").font(.headline)
                                Text("24 sec · Generated voices · Explicit").font(.caption).foregroundStyle(Theme.soft)
                            }
                            Spacer()
                            Image(systemName:"chevron.right").font(.caption.weight(.bold)).foregroundStyle(Theme.soft)
                        }.padding(.vertical,5)
                    }.accessibilityIdentifier("sound-check")
                } header: { Text("Sound check") } footer: {
                    Text("Switch between Original, Bleep and Mute. Even with the filter on, you may hear explicit words.")
                }
                Section {
                    Picker("Detector",selection:Binding(get:{audio.preferredEngine},set:{ audio.choose($0) })) {
                        if NemoMetal.bundled { Text("Nemotron").tag(FilterEngine.nemotron) }
                        if NemoRapid.bundled { Text("Tuned 20 ms").tag(FilterEngine.rapid) }
                        if speechReady != false { Text("Apple Speech").tag(FilterEngine.speech) }
                        Text("MatchboxNet").tag(FilterEngine.compact)
                    }
                    Picker("Lookahead",selection:Binding(get:{audio.lookahead},set:{ audio.setLookahead($0) })) {
                        ForEach(audio.availableLookaheads,id:\.self) { choice in Text(choice.title).tag(choice) }
                    }
                    DetectorGuideLink(style:.settings)
                    if #available(iOS 26,*),speechReady == false {
                        Button(installing ? "Installing…" : "Install Apple’s English speech model") {
                            installing = true
                            installationError = nil
                            Task {
                                defer { installing = false }
                                do {
                                    try await EnglishSpeech.install()
                                    speechReady = true
                                    await audio.refreshSpeech()
                                    audio.choose(.speech)
                                } catch { installationError = error.localizedDescription }
                            }
                        }.disabled(installing)
                        if let installationError { Text(installationError).font(.footnote) }
                    }
                } header: { Text("Full episode filter") } footer: {
                    Text("For podcasts, try Nemotron at 500 ms. Tuned 20 ms checks more often and uses sound alone. You can switch during playback. When you leave the app or lock the screen, \(audio.backgroundEngine.rawValue) takes over for either Nemotron. MatchboxNet is a smaller detector and misses more words. YouTube and Spotify play unfiltered.")
                }
                Section {
                    NavigationLink {
                        ProviderSettings()
                    } label: { Label("YouTube & Spotify",systemImage:"link") }
                } header: { Text("Connections") } footer: {
                    Text("No account is needed to follow a public RSS feed. Paste a YouTube or Spotify link to use the provider’s player.")
                }
                Section {
                    Button("Clear listening history",role:.destructive) { clear = true }.disabled(library.recent.isEmpty)
                } header: { Text("Library") } footer: {
                    Text("Your follows, saved links and resume positions stay on this iPhone. Podcast searches go to Apple. Plays connect directly to the publisher.")
                }
                Section {
                    HStack { Text("Cutline Pods"); Spacer(); Text((Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "") + " · Preview").foregroundStyle(Theme.soft) }
                    NavigationLink("Research credits & licenses") { CreditsView() }
                    Link("Spotify iOS SDK",destination:URL(string:"https://github.com/spotify/ios-sdk")!)
                    Link("YouTube Terms of Service",destination:URL(string:"https://www.youtube.com/t/terms")!)
                    Link("Google Privacy Policy",destination:URL(string:"https://policies.google.com/privacy")!)
                }
            }.scrollContentBackground(.hidden).page().navigationTitle("Settings")
                .task {
                    if #available(iOS 26, *) { speechReady = await EnglishSpeech.ready() }
                }
                .toolbar { Button("Done") { nav.panel = nil } }
                .confirmationDialog("Clear listening history and resume positions?",isPresented:$clear,titleVisibility:.visible) {
                    Button("Clear history",role:.destructive) { audio.stop(); library.clearHistory() }
                    Button("Cancel",role:.cancel) {}
                } message: { Text("This also closes the current episode. Your saved episodes and follows stay in the library.") }
        }
    }
}

private struct CreditsView: View {
    var body: some View {
        ScrollView {
            VStack(alignment:.leading,spacing:14) {
                Text(verbatim:read("PodcastSources"))
                Divider()
                Text("Nemotron 3.5 ASR Streaming").font(.headline)
                Text(verbatim:read("Notice"))
                DisclosureGroup("NVIDIA Open Model License") {
                    Text(verbatim:read("NVIDIA-License")).font(.footnote)
                }
                Divider()
                Text("MatchboxNet").font(.headline)
                Text(verbatim:read("ResearchCredits"))
                Divider()
                Text("Spotify iOS SDK dependencies").font(.headline)
                Text(verbatim:read("SpotifyNotices"))
            }.font(.subheadline).lineSpacing(3).textSelection(.enabled).padding(20)
        }.page().navigationTitle("Credits").navigationBarTitleDisplayMode(.inline)
    }

    private func read(_ filename:String) -> String {
        guard let path = Bundle.main.url(forResource:filename,withExtension:"txt") else { return "" }
        return (try? String(contentsOf:path,encoding:.utf8)) ?? ""
    }
}

private struct ProviderSettings: View {
    @EnvironmentObject private var services: Connections
    @State private var youtube = ""
    @State private var spotify = ""
    @State private var note: String?

    var body: some View {
        Form {
            Section {
                SecureField("YouTube Data API key",text:$youtube).textContentType(nil)
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
                Link("YouTube Data API setup",destination:URL(string:"https://developers.google.com/youtube/v3/getting-started")!)
            } header: { Text("YouTube") } footer: {
                Text("Optional for in-app video search. Use a key restricted to YouTube Data API v3 and this iOS bundle ID. It’s stored in this phone’s keychain.")
            }
            Section {
                TextField("Public Spotify client ID",text:$spotify).autocorrectionDisabled().textInputAutocapitalization(.never)
                LabeledContent("Bundle ID") { Text(Bundle.main.bundleIdentifier ?? "").textSelection(.enabled) }
                LabeledContent("Redirect URI") { Text(Connections.callbackURL.absoluteString).textSelection(.enabled) }
                Link("Spotify developer dashboard",destination:URL(string:"https://developer.spotify.com/dashboard")!)
                if services.spotifyToken != nil {
                    Button("Disconnect Spotify",role:.destructive) { services.disconnect() }
                } else if !services.spotifyClientID.isEmpty && services.spotifyClientID == spotify.trimmed {
                    Button(services.authorizing ? "Connecting…" : "Sign in to Spotify") { services.signIn() }.disabled(services.authorizing)
                }
                if let message = services.message { Text(message).font(.footnote) }
            } header: { Text("Spotify") } footer: {
                Text("Optional for in-app search and Spotify Remote. Register the exact bundle ID and redirect URI above. Use only the public ID. Sign-in lasts for this session.")
            }
            Section {
                Button("Save connections") { save() }
                if let note { Text(note).font(.footnote) }
            }
        }.navigationTitle("YouTube & Spotify").navigationBarTitleDisplayMode(.inline)
            .onAppear { youtube = services.youtubeKey; spotify = services.spotifyClientID }
            .onChange(of:youtube) { _,_ in note = nil }
            .onChange(of:spotify) { _,_ in note = nil }
    }

    private func save() {
        do {
            try services.save(clientID:spotify,youtube:youtube)
            note = "Saved on this iPhone."
        } catch { note = error.localizedDescription }
    }
}

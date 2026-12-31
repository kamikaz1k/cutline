import SwiftUI

struct SettingsView:View {
    @Environment(Library.self) private var library
    @Environment(Navigation.self) private var nav
    @EnvironmentObject private var audio:Playback
    @State private var clear = false
    enum Page:Hashable { case advanced,connections }
    @State private var path:[Page]

    init(open page:Page? = nil) {
        _path = State(initialValue:page.map { [$0] } ?? [])
    }

    var body:some View {
        NavigationStack(path:$path) {
            List {
                Section {
                    LanguagePicker()
                        .listRowInsets(EdgeInsets(top:0,leading:0,bottom:0,trailing:0))
                        .listRowBackground(Color.clear)
                } header: {
                    Text("Language filter").textCase(nil).font(Theme.display(21)).foregroundStyle(Theme.ink)
                        .listRowInsets(EdgeInsets(top:0,leading:0,bottom:10,trailing:0))
                } footer: {
                    Text(audio.episodeMode.listenerDetail + " Changes apply to podcast episodes. Some words may get through. YouTube and Spotify play without filtering.")
                        .font(.footnote).foregroundStyle(Theme.soft)
                }

                Section {
                    NavigationLink(value:Page.advanced) {
                        Label("Advanced",systemImage:"slider.horizontal.3")
                    }.accessibilityIdentifier("advanced-settings")
                    NavigationLink { CreditsView() } label: {
                        Label("Credits & licenses",systemImage:"text.book.closed")
                    }.accessibilityIdentifier("credits")
                }

                Section {
                    Button(role:.destructive) { clear = true } label: {
                        Label("Clear listening history",systemImage:"trash")
                    }.disabled(library.recent.isEmpty)
                } header: { Text("Library") } footer: {
                    Text("Your library and listening history stay on this iPhone. Search uses Apple’s catalog. Episodes stream from the publisher.")
                }

                Section {
                    Text("Cutline Pods  " + (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? ""))
                        .font(Theme.label(13,relativeTo:.caption)).foregroundStyle(Theme.soft)
                        .frame(maxWidth:.infinity).listRowBackground(Color.clear)
                }
            }.scrollContentBackground(.hidden).page().navigationTitle("Settings")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("Done") { nav.panel = nil } }
                .navigationDestination(for:Page.self) { page in
                    switch page {
                    case .advanced: AdvancedSettings()
                    case .connections: ProviderSettings()
                    }
                }
                .confirmationDialog("Clear listening history and resume positions?",isPresented:$clear,titleVisibility:.visible) {
                    Button("Clear history",role:.destructive) { audio.stop(); library.clearHistory() }
                    Button("Cancel",role:.cancel) {}
                } message: { Text("This also closes the current episode. Your saved episodes and follows stay in the library.") }
        }
    }
}

private struct AdvancedSettings:View {
    @Environment(Navigation.self) private var nav
    @EnvironmentObject private var audio:Playback
    @State private var installing = false
    @State private var installationError:String?

    private func has(_ name:String,_ ext:String = "wav") -> Bool {
        Bundle.main.url(forResource:name,withExtension:ext) != nil
    }

    var body:some View {
        List {
            if QueueItem.hasPodcastMix {
                Section {
                    DemoButton()
                } header: { Text("Try the filter") } footer: {
                    Text("Eight clips contain explicit words. Four contain similar-sounding clean words. Listen with your current detector, then replay to compare.")
                }
            }

            Section {
                if audio.availability.engines.isEmpty {
                    Text("No detector is available. Use a phone build with Nemotron or install Apple’s English speech model on a supported device.")
                } else {
                    Picker("Detector",selection:Binding(get:{audio.preferredEngine},set:{ audio.choose($0) })) {
                        ForEach(audio.availability.engines,id:\.self) { engine in
                            Text(engine.rawValue).tag(engine)
                        }
                    }
                    Picker("Lookahead",selection:Binding(get:{audio.lookahead},set:{ audio.setLookahead($0) })) {
                        ForEach(audio.availableLookaheads,id:\.self) { choice in Text(choice.title).tag(choice) }
                    }
                    LookaheadSuggestion()
                }
                DetectorGuideLink(style:.settings)
                if #available(iOS 26,*),audio.speechReady == false {
                    Button(installing ? "Installing…" : "Install Apple’s English speech model") {
                        installing = true
                        installationError = nil
                        Task {
                            defer { installing = false }
                            do {
                                try await EnglishSpeech.install()
                                await audio.refreshSpeech()
                            } catch { installationError = error.localizedDescription }
                        }
                    }.disabled(installing)
                    if let installationError { Text(installationError).font(.footnote) }
                }
            } header: { Text("Episode filter") } footer: {
                Text("Each detector remembers its own lookahead.")
                if audio.preferredEngine.usesMetal || audio.preferredEngine == .tiny {
                    Text(audio.backgroundExplanation)
                }
                if audio.episodeMode == .original { Text("The episode filter is off. Choose Bleep or Mute to use these settings.") }
            }

            if (has("Example") && SpeechModels.bundled) || canCompare {
                Section {
                    if canCompare { LabEntry().listRowInsets(EdgeInsets()) }
                    if has("Example") && SpeechModels.bundled {
                        Button {
                            audio.pause(release:true)
                            nav.panel = .preview(.example,0)
                        } label: { Label("Synthetic sound check",systemImage:"waveform") }
                            .accessibilityIdentifier("sound-check")
                    }
                } header: { Text("Listening tests") } footer: {
                    Text("These samples contain explicit language.")
                }
            }

            Section {
                NavigationLink(value:SettingsView.Page.connections) {
                    Label("YouTube & Spotify",systemImage:"link")
                }.accessibilityIdentifier("provider-settings")
            } header: { Text("Connections") } footer: {
                Text("Optional setup for in-app search and Spotify Remote. You can paste links without an account.")
            }
        }.scrollContentBackground(.hidden).page().navigationTitle("Advanced").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { nav.panel = nil } }
            .task { await audio.refreshSpeech() }
    }

    private var canCompare:Bool {
        has("ComparisonTest") && has("ComparisonTest","json") && QueueItem.hasPodcastMix && has("ComparisonMix","json")
    }
}

private struct CreditsView: View {
    var body: some View {
        ScrollView {
            VStack(alignment:.leading,spacing:14) {
                if let credits = read("PodcastSources").nonempty {
                    Text(verbatim:credits)
                    Divider()
                }
                if FilterEngine.tinyAvailable {
                    Text("Telegram TinyASR").font(.headline)
                    Text("The en-ru-uk model runs in English on this device. Cutline uses the native decoder with Silero voice activity detection and applies its own word list and timing rules.")
                    Link("Model and credits",destination:URL(string:"https://huggingface.co/TelegramMessenger/TinyASR")!)
                    Link("Native decoder",destination:URL(string:"https://github.com/dkaraush/tinyasr")!)
                    DisclosureGroup("TinyASR · Apache 2.0") {
                        Text(verbatim:read("TinyASR-License")).font(.footnote)
                    }
                    DisclosureGroup("Silero VAD · MIT") {
                        Text(verbatim:read("Silero-License")).font(.footnote)
                    }
                    Divider()
                }
                Text("Nemotron 3.5 ASR Streaming").font(.headline)
                Text(verbatim:read("Notice"))
                DisclosureGroup("NVIDIA Open Model License") {
                    Text(verbatim:read("NVIDIA-License")).font(.footnote)
                }
                Divider()
                Text("Research credits").font(.headline)
                Text(verbatim:read("ResearchCredits"))
                Divider()
                Text("Spotify iOS SDK dependencies").font(.headline)
                Text(verbatim:read("SpotifyNotices"))
                Link("Spotify iOS SDK",destination:URL(string:"https://github.com/spotify/ios-sdk")!)
                Link("YouTube Terms of Service",destination:URL(string:"https://www.youtube.com/t/terms")!)
                Link("Google Privacy Policy",destination:URL(string:"https://policies.google.com/privacy")!)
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
    @State private var loaded = false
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
            .onAppear {
                guard !loaded else { return }
                youtube = services.youtubeKey
                spotify = services.spotifyClientID
                loaded = true
            }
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

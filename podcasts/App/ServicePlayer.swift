import SwiftUI
import WebKit

struct ServicePlayer: View {
    let link: SourceLink
    @Environment(Navigation.self) private var nav
    @Environment(Library.self) private var library
    @EnvironmentObject private var services: Connections
    @EnvironmentObject private var audio: Playback
    @Environment(\.scenePhase) private var phase
    @State private var state = EmbedState.pending
    @State private var refresh = 0
    @State private var title = ""
    @State private var native = false

    var body:some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading,spacing:17) {
                    HStack(spacing:8) {
                        SourceTag(source:link.provider)
                        Spacer()
                        Button { library.toggle(link) } label: {
                            Image(systemName:library.saved(link) ? "bookmark.fill":"bookmark").frame(width:44,height:44)
                        }.accessibilityLabel(library.saved(link) ? "Remove from saved":"Save to library")
                        ShareLink(item:link.url) { Image(systemName:"square.and.arrow.up").frame(width:44,height:44) }
                    }
                    Text(title.nonempty ?? link.name).font(.system(.title2,design:.rounded,weight:.bold)).lineLimit(4)
                    if !link.author.isEmpty { Text(link.author).font(.subheadline).foregroundStyle(Theme.soft) }
                    if !native {
                        EmbeddedPlayer(link:link,state:$state,active:phase == .active)
                            .id(refresh).frame(maxWidth:.infinity)
                            .frame(height:link.provider == .youtube ? 225:(link.kind == .show ? 352:152))
                            .accessibilityIdentifier("provider-player")
                        switch state {
                        case .pending:
                            ProgressView("Loading \(link.provider.rawValue)").font(.footnote).accessibilityIdentifier("player-pending")
                        case .failure(let note):
                            Text(note).font(.footnote).foregroundStyle(Theme.soft)
                            Button("Reload player") { state = .pending; refresh += 1 }
                        case .ready: EmptyView()
                        }
                    }
                    if link.provider == .spotify, services.canUseRemote {
                        if services.connected && services.selecting == link.id && native {
                            if !services.remoteTitle.isEmpty {
                                Text(services.remoteTitle).font(.subheadline).foregroundStyle(Theme.soft)
                            }
                            Button { services.toggle() } label: {
                                Label(services.paused ? "Resume on Spotify":"Pause on Spotify",
                                      systemImage:services.paused ? "play.fill":"pause.fill")
                            }.buttonStyle(Primary())
                        } else {
                            Button {
                                native = true
                                services.play(link)
                            } label: { Label("Play with Spotify Remote",systemImage:"play.fill") }
                                .buttonStyle(Primary()).disabled(services.authorizing)
                        }
                        if let message = services.message { Text(message).font(.footnote).foregroundStyle(Theme.soft) }
                        if native {
                            Button("Use embedded player") {
                                if services.connected && !services.paused && services.selecting == link.id { services.toggle() }
                                native = false
                                state = .pending
                            }
                        }
                    }
                    Link(destination:link.url) {
                        Label("Open in \(link.provider.rawValue)",systemImage:"arrow.up.right")
                            .font(.subheadline.weight(.semibold)).frame(maxWidth:.infinity,minHeight:49)
                            .background(Theme.wash,in:Capsule())
                    }.accessibilityIdentifier("open-provider")
                    Label("\(link.provider.rawValue) handles this audio. To use the filter, find the episode in Podcasts.",systemImage:"info.circle")
                        .font(.footnote).lineSpacing(3).foregroundStyle(Theme.soft).fixedSize(horizontal:false,vertical:true)
                }.padding(.horizontal,19).padding(.bottom,28)
            }.page().navigationTitle(link.kind.rawValue.capitalized).navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("Done") { nav.panel = nil } }
                .onAppear { audio.pause(release:true) }
                .task {
                    guard link.title.isEmpty, title.isEmpty else { return }
                    let name = await Directory.shared.metadata(link).name
                    if !Task.isCancelled { title = name }
                }
        }
    }
}

private enum EmbedState: Equatable {
    case pending, ready, failure(String)
}

// The provider owns the iframe, transport and media. Only readiness and error codes cross this bridge.
private struct EmbeddedPlayer: UIViewRepresentable {
    let link: SourceLink
    @Binding var state: EmbedState
    let active: Bool

    final class Coordinator: NSObject, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate {
        let status: Binding<EmbedState>
        var timeout: Task<Void,Never>?
        var active = true

        init(_ status:Binding<EmbedState>) { self.status = status }

        @MainActor func userContentController(_ userContentController:WKUserContentController,didReceive message:WKScriptMessage) {
            guard message.frameInfo.isMainFrame, let value = message.body as? String else { return }
            timeout?.cancel()
            switch value {
            case "ready": status.wrappedValue = .ready
            case "error:101","error:150": status.wrappedValue = .failure("The uploader disabled embedded playback. Open the video on YouTube.")
            case "error:100": status.wrappedValue = .failure("This video is private or unavailable.")
            case "error:153": status.wrappedValue = .failure("YouTube couldn’t verify this player. Open the video on YouTube.")
            default: status.wrappedValue = .failure("The embedded player couldn’t load. Try opening it in the provider’s app.")
            }
        }

        @MainActor func webView(_ webView:WKWebView,createWebViewWith configuration:WKWebViewConfiguration,
                                for navigationAction:WKNavigationAction,windowFeatures:WKWindowFeatures) -> WKWebView? {
            if navigationAction.navigationType == .linkActivated, let url = navigationAction.request.url,
               ["https","spotify","youtube"].contains(url.scheme) { UIApplication.shared.open(url) }
            return nil
        }

        @MainActor func webView(_ webView:WKWebView,decidePolicyFor navigationAction:WKNavigationAction,
                                decisionHandler:@escaping(WKNavigationActionPolicy)->Void) {
            if navigationAction.targetFrame?.isMainFrame == true, let url = navigationAction.request.url,
               url.scheme != "about", url.host != Bundle.main.bundleIdentifier?.lowercased() {
                if navigationAction.navigationType == .linkActivated && ["https","spotify","youtube"].contains(url.scheme) {
                    UIApplication.shared.open(url)
                }
                decisionHandler(.cancel)
            } else { decisionHandler(.allow) }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator($state) }

    func makeUIView(context:Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = .all
        let coordinator = context.coordinator
        config.userContentController.add(coordinator,name:"cutline")
        let view = WKWebView(frame:.zero,configuration:config)
        view.navigationDelegate = coordinator
        view.uiDelegate = coordinator
        view.scrollView.isScrollEnabled = false
        view.isOpaque = false
        view.backgroundColor = .clear
        guard SourceLink.valid(link.kind,link.code) else { return view }
        let origin = "https://" + (Bundle.main.bundleIdentifier ?? "org.example.cutlinepods").lowercased()
        view.loadHTMLString(page(origin:origin),baseURL:URL(string:origin + "/"))
        coordinator.timeout = Task { @MainActor [weak coordinator] in
            try? await Task.sleep(for:.seconds(15))
            guard !Task.isCancelled, let coordinator, coordinator.status.wrappedValue == .pending else { return }
            coordinator.status.wrappedValue = .failure("The player is taking longer than expected. You can open this link directly.")
        }
        return view
    }

    func updateUIView(_ view:WKWebView,context:Context) {
        if context.coordinator.active != active {
            context.coordinator.active = active
            if !active { view.pauseAllMediaPlayback(completionHandler:nil) }
        }
    }

    static func dismantleUIView(_ view:WKWebView,coordinator:Coordinator) {
        coordinator.timeout?.cancel()
        view.configuration.userContentController.removeScriptMessageHandler(forName:"cutline")
        view.pauseAllMediaPlayback(completionHandler:nil)
        view.stopLoading()
        view.uiDelegate = nil
        view.navigationDelegate = nil
    }

    private func page(origin:String) -> String {
        let script:String
        let setup:String
        if link.provider == .youtube {
            script = "https://www.youtube.com/iframe_api"
            let video = link.kind == .video ? "videoId:'\(link.code)'," : ""
            let list = link.kind == .playlist ? ", listType:'playlist', list:'\(link.code)'" : ""
            setup = """
            window.onYouTubeIframeAPIReady = () => {
              window.player = new YT.Player('player', {
                width:'100%', height:'100%', \(video)
                playerVars:{playsinline:1, origin:'\(origin)'\(list)},
                events:{onReady:()=>send('ready'), onError:e=>send('error:'+e.data)}
              });
            };
            """
        } else {
            script = "https://open.spotify.com/embed/iframe-api/v1"
            setup = """
            window.onSpotifyIframeApiReady = api => {
              api.createController(document.getElementById('player'),
                {uri:'\(link.spotifyURI)',width:document.documentElement.clientWidth,height:\(link.kind == .show ? 352:152)},
                controller => {
                  window.player = controller;
                  controller.addListener('ready',()=>send('ready'));
                });
            };
            """
        }
        return """
        <!doctype html><html lang="en"><head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <meta name="referrer" content="strict-origin-when-cross-origin">
        <style>html,body,iframe,#player{margin:0;border:0;width:100%;height:100%;display:block;overflow:hidden}</style>
        </head><body><div id="player"></div><script>
        const send = value => window.webkit.messageHandlers.cutline.postMessage(value);
        \(setup)
        </script><script async src="\(script)" onerror="send('error')"></script></body></html>
        """
    }
}

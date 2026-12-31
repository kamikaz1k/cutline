import SwiftUI
import Security
@preconcurrency import SpotifyiOS

private enum DeviceKey {
    static let query: [String:Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: Bundle.main.bundleIdentifier ?? "org.example.cutlinepods",
        kSecAttrAccount as String: "youtube-data-v3"
    ]
    static func read() -> String {
        var attributes = query
        attributes[kSecReturnData as String] = true
        var value: CFTypeRef?
        guard SecItemCopyMatching(attributes as CFDictionary,&value) == errSecSuccess,
              let data = value as? Data else { return "" }
        return String(decoding:data,as:UTF8.self)
    }
    static func store(_ value:String) throws {
        var status: OSStatus
        if value.isEmpty {
            status = SecItemDelete(query as CFDictionary)
            if status == errSecItemNotFound { return }
        } else {
            let data = [kSecValueData as String:Data(value.utf8)]
            status = SecItemUpdate(query as CFDictionary,data as CFDictionary)
            if status == errSecItemNotFound {
                var attributes = query
                attributes[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
                attributes[kSecValueData as String] = Data(value.utf8)
                status = SecItemAdd(attributes as CFDictionary,nil)
            }
        }
        if status != errSecSuccess { throw PodError.invalid("The keychain couldn’t be updated. Unlock your iPhone and try again.") }
    }
}

@MainActor final class Connections: NSObject, ObservableObject {
    static let callbackURL = URL(string:"cutlinepods://spotify-callback")!
    @Published private(set) var spotifyClientID = UserDefaults.standard.string(forKey:"podcast.spotify.publicID") ?? ""
    @Published private(set) var youtubeKey = DeviceKey.read()
    @Published private(set) var connected = false
    @Published private(set) var paused = false
    @Published private(set) var selecting: String?
    @Published private(set) var remoteTitle = ""
    @Published private(set) var message: String?
    @Published private(set) var authorizing = false
    @Published private var token: String?
    private var expires = Date.distantPast
    private var session: SPTSessionManager?
    private var remote: SPTAppRemote?
    private var expectingAppRemote = false
    private var active = true
    private var connecting = false
    private var pendingURI: String?
    private var timer: Task<Void,Never>?
    var spotifyToken: String? { expires > Date() ? token : nil }
    var canUseRemote: Bool { !spotifyClientID.isEmpty && UIApplication.shared.canOpenURL(URL(string:"spotify://")!) }

    func save(clientID:String, youtube:String) throws {
        let id = clientID.trimmed
        if !id.isEmpty && id.range(of:"^[0-9a-fA-F]{32}$",options:.regularExpression) == nil {
            throw PodError.invalid("Use the 32-character public Spotify client ID.")
        }
        if youtube.trimmed != youtubeKey {
            try DeviceKey.store(youtube.trimmed)
            youtubeKey = youtube.trimmed
        }
        if spotifyClientID != id {
            disconnect()
            spotifyClientID = id
            UserDefaults.standard.set(id,forKey:"podcast.spotify.publicID")
        }
    }

    private func configure() -> SPTAppRemote? {
        guard !spotifyClientID.isEmpty else { return nil }
        if let remote { return remote }
        let config = SPTConfiguration(clientID:spotifyClientID,redirectURL:Self.callbackURL)
        config.playURI = nil
        session = SPTSessionManager(configuration:config,delegate:self)
        let client = SPTAppRemote(configuration:config,logLevel:.none)
        client.delegate = self
        remote = client
        return client
    }

    func signIn() {
        guard !authorizing, configure() != nil else { return }
        beginAuthorization(remote:false)
        session?.initiateSession(with:[.appRemoteControl],options:.default,campaign:nil)
    }

    private func beginAuthorization(remote:Bool) {
        authorizing = true
        expectingAppRemote = remote
        message = nil
        timer?.cancel()
        timer = Task { [weak self] in
            try? await Task.sleep(for:.seconds(120))
            if !Task.isCancelled, self?.authorizing == true {
                self?.finishAuthorization("Spotify sign-in timed out. You can try again.")
            }
        }
    }

    private func finishAuthorization(_ explanation:String? = nil) {
        authorizing = false
        expectingAppRemote = false
        message = explanation
        timer?.cancel()
        if explanation != nil { pendingURI = nil }
    }

    func play(_ link:SourceLink) {
        guard link.provider == .spotify, SourceLink.valid(link.kind,link.code), !authorizing,
              let client = configure() else { return }
        selecting = link.id
        message = nil
        pendingURI = link.spotifyURI
        if client.isConnected { playPending(); return }
        beginAuthorization(remote:true)
        client.authorizeAndPlayURI(link.spotifyURI) { [weak self] success in
            if !success { Task { @MainActor in self?.finishAuthorization("Install Spotify or use the embedded player.") } }
        }
    }

    func callback(_ url:URL) {
        guard authorizing, url.scheme == Self.callbackURL.scheme, url.host == Self.callbackURL.host,
              url.path.isEmpty, let client = remote else { return }
        if !expectingAppRemote {
            if session?.application(UIApplication.shared,open:url,options:[:]) != true {
                finishAuthorization("Spotify couldn’t finish signing in. Check the registered callback address.")
            }
            return
        }
        guard let value = client.authorizationParameters(from:url)?[SPTAppRemoteAccessTokenKey]?.nonempty else {
            finishAuthorization("Spotify didn’t give permission. The embedded player is still available.")
            return
        }
        token = value
        expires = Date().addingTimeInterval(3300)
        client.connectionParameters.accessToken = value
        finishAuthorization()
        connect()
    }

    func scene(_ phase:ScenePhase) {
        active = phase == .active
        if active { connect() }
        else if connected || connecting {
            remote?.disconnect()
            connected = false
            connecting = false
        }
    }

    private func connect() {
        guard active, let client = remote, selecting != nil, !authorizing,
              !connecting, !client.isConnected, let key = spotifyToken else { return }
        client.connectionParameters.accessToken = key
        connecting = true
        client.connect()
    }

    func disconnect() {
        finishAuthorization()
        remote?.delegate = nil
        remote?.playerAPI?.delegate = nil
        remote?.disconnect()
        remote?.connectionParameters.accessToken = nil
        session?.session = nil
        session?.delegate = nil
        remote = nil
        session = nil
        connecting = false
        connected = false
        selecting = nil
        pendingURI = nil
        token = nil
        remoteTitle = ""
        expires = .distantPast
    }

    private func playPending() {
        guard let uri = pendingURI, let player = remote?.playerAPI else { return }
        pendingURI = nil
        player.play(uri) { [weak self] _, error in
            if error != nil { Task { @MainActor in self?.message = "Spotify couldn’t play that selection. Open it directly in Spotify." } }
        }
    }

    func toggle() {
        guard connected, let player = remote?.playerAPI else { return }
        if paused { player.resume(nil) } else { player.pause(nil) }
    }
}

extension Connections: @preconcurrency SPTSessionManagerDelegate {
    func sessionManager(manager:SPTSessionManager, didInitiate session:SPTSession) {
        guard manager === self.session, authorizing else { return }
        token = session.accessToken
        expires = session.expirationDate
        finishAuthorization()
    }

    func sessionManager(manager:SPTSessionManager, didFailWith error:Error) {
        guard manager === session else { return }
        finishAuthorization("Spotify sign-in didn’t finish. Check the app registration and account access.")
    }
}

extension Connections: @preconcurrency SPTAppRemoteDelegate, @preconcurrency SPTAppRemotePlayerStateDelegate {
    func appRemoteDidEstablishConnection(_ appRemote:SPTAppRemote) {
        guard appRemote === remote else { return }
        connecting = false
        connected = true
        message = nil
        appRemote.playerAPI?.delegate = self
        appRemote.playerAPI?.subscribe(toPlayerState:nil)
        playPending()
    }
    func appRemote(_ appRemote:SPTAppRemote, didFailConnectionAttemptWithError error:Error?) {
        guard appRemote === remote else { return }
        connected = false
        connecting = false
        pendingURI = nil
        message = "Spotify Remote is unavailable. Open Spotify on this iPhone and try again."
    }
    func appRemote(_ appRemote:SPTAppRemote, didDisconnectWithError error:Error?) {
        guard appRemote === remote else { return }
        connected = false
        connecting = false
        remoteTitle = ""
        if error != nil && active { message = "Spotify Remote disconnected." }
    }
    func playerStateDidChange(_ playerState:SPTAppRemotePlayerState) {
        if paused != playerState.isPaused { paused = playerState.isPaused }
        if remoteTitle != playerState.track.name { remoteTitle = playerState.track.name }
    }
}

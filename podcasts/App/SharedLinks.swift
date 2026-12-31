import Foundation
import Security

// The extension writes only canonical Spotify URIs, never a whole library or
// the user's original share text. Each pending item has its own key.
enum SharedLinks {
    private static var query: [String:Any] {
        [kSecClass as String:kSecClassGenericPassword,
         kSecAttrAccessGroup as String:Bundle.main.object(forInfoDictionaryKey:"SharedLinksGroup") as? String ?? "",
         kSecAttrService as String:"Cutline.PendingSpotifyLinks"]
    }

    static func save(_ link:SourceLink) throws {
        guard link.provider == .spotify, SourceLink.valid(link.kind,link.code) else {
            throw PodError.invalid("Share a Spotify show or episode.")
        }
        var item = query
        item[kSecAttrAccount as String] = link.spotifyURI
        item[kSecValueData as String] = Data(link.spotifyURI.utf8)
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        let status = SecItemAdd(item as CFDictionary,nil)
        guard status == errSecSuccess || status == errSecDuplicateItem else {
            throw PodError.invalid("Couldn’t save this link. Paste it into Search in Cutline Pods.")
        }
    }

    static func pending() -> [SourceLink] {
        var items = query
        items[kSecMatchLimit as String] = kSecMatchLimitAll
        items[kSecReturnAttributes as String] = true
        var result:CFTypeRef?
        guard SecItemCopyMatching(items as CFDictionary,&result) == errSecSuccess,
              let entries = result as? [[String:Any]] else { return [] }
        return entries.sorted {
            ($0[kSecAttrCreationDate as String] as? Date ?? .distantPast) <
            ($1[kSecAttrCreationDate as String] as? Date ?? .distantPast)
        }.compactMap { entry in
            guard let uri = entry[kSecAttrAccount as String] as? String,
                  case .source(let link) = try? EntryLink.parse(uri), link.provider == .spotify else { return nil }
            return link
        }
    }

    static func remove(_ link:SourceLink) {
        var item = query
        item[kSecAttrAccount as String] = link.spotifyURI
        SecItemDelete(item as CFDictionary)
    }
}

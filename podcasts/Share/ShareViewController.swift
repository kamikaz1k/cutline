import SwiftUI
import UniformTypeIdentifiers

final class ShareViewController: UIViewController {
    override func viewDidLoad() {
        super.viewDidLoad()
        guard let context = extensionContext else { return }
        let content = UIHostingController(rootView:ShareView(context:context))
        addChild(content)
        content.view.frame = view.bounds
        content.view.autoresizingMask = [.flexibleWidth,.flexibleHeight]
        view.addSubview(content.view)
        content.didMove(toParent:self)
        preferredContentSize = CGSize(width:390,height:300)
    }
}

private struct ShareView:View {
    let context: NSExtensionContext
    @State private var message: String?
    @State private var saved = false

    var body: some View {
        VStack(spacing:16) {
            if let message {
                Image(systemName:saved ? "checkmark.circle.fill":"link")
                    .font(.largeTitle).foregroundStyle(.green)
                Text(saved ? "Saved to Cutline" : "Can’t save this link").font(.title2.bold())
                Text(message).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Done") { context.completeRequest(returningItems:nil) }
                    .buttonStyle(.borderedProminent).controlSize(.large)
            } else { ProgressView("Checking link…") }
        }.padding(24).task {
            guard message == nil else { return }
            do {
                let link = try await readLink()
                try Task.checkCancellation()
                try SharedLinks.save(link)
                saved = true
                message = "Open Cutline Pods and go to Library → Saved to find this \(link.kind.rawValue)."
            } catch {
                if !Task.isCancelled { message = error.localizedDescription }
            }
        }
    }

    private func readLink() async throws -> SourceLink {
        let items = context.inputItems.compactMap { $0 as? NSExtensionItem }
        let providers = items.flatMap { $0.attachments ?? [] }
        var candidates = [String]()
        for type in [UTType.url, .plainText] {
            for provider in providers where provider.hasItemConformingToTypeIdentifier(type.identifier) {
                guard let item = try? await provider.loadItem(forTypeIdentifier:type.identifier,options:nil) else { continue }
                if let url = item as? URL { candidates.append(url.absoluteString) }
                else if let text = item as? String { candidates.append(text) }
                else if let data = item as? Data, let text = String(data:data,encoding:.utf8) { candidates.append(text) }
            }
        }
        candidates += items.compactMap { $0.attributedContentText?.string }
        var issue: Error?
        for value in candidates {
            do {
                if case .source(let link) = try EntryLink.parse(value), link.provider == .spotify { return link }
            } catch {
                if value.lowercased().contains("spotify") { issue = error }
            }
        }
        throw issue ?? PodError.invalid("In Spotify, share a podcast show or episode with Cutline Pods.")
    }
}

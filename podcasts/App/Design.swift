import SwiftUI
import ImageIO

enum Theme {
    static func pair(_ light: UInt, _ dark: UInt) -> Color {
        func swatch(_ n: UInt) -> UIColor {
            UIColor(red:CGFloat(n >> 16) / 255,green:CGFloat(n >> 8 & 255) / 255,blue:CGFloat(n & 255) / 255,alpha:1)
        }
        return Color(uiColor:UIColor { $0.userInterfaceStyle == .dark ? swatch(dark) : swatch(light) })
    }
    static let paper = pair(0xF7F7F1,0x101E1C)
    static let tile = pair(0xFFFFFF,0x1C302C)
    static let ink = pair(0x112D27,0xF4F8EA)
    static let soft = pair(0x5F706B,0xB5C7BF)
    static let green = pair(0x1F674E,0xCCF781)
    static let wash = pair(0xE9EDE5,0x253D35)
    static let line = pair(0xD9E0D8,0x355349)
    static let dark = Color(red:0.061,green:0.176,blue:0.147)
    static let lime = Color(red:0.804,green:0.97,blue:0.52)
    static let orange = Color(red:1,green:0.59,blue:0.39)
    static func accent(_ p:Provider) -> Color {
        switch p {
        case .rss: return green
        case .youtube: return pair(0xB22F24,0xFFAB9C)
        case .spotify: return pair(0x0B7243,0x73DF9F)
        }
    }
}

actor Covers {
    static let shared = Covers()
    private let memory = NSCache<NSURL,UIImage>()
    private var requests = [URL:Task<UIImage?,Never>]()
    init() { memory.totalCostLimit = 24 * 1024 * 1024 }

    func image(_ url: URL) async -> UIImage? {
        if let known = memory.object(forKey:url as NSURL) { return known }
        if let request = requests[url] { return await request.value }
        let request = Task<UIImage?,Never> {
            guard let data = try? await Directory.shared.artwork(url),
                  let source = CGImageSourceCreateWithData(data as CFData,nil) else { return nil }
            let options = [kCGImageSourceCreateThumbnailFromImageAlways:true,
                           kCGImageSourceCreateThumbnailWithTransform:true,
                           kCGImageSourceThumbnailMaxPixelSize:600,
                           kCGImageSourceShouldCacheImmediately:true] as CFDictionary
            guard let bitmap = CGImageSourceCreateThumbnailAtIndex(source,0,options) else { return nil }
            return UIImage(cgImage:bitmap)
        }
        requests[url] = request
        let value = await request.value
        requests[url] = nil
        if let value { memory.setObject(value,forKey:url as NSURL,cost:Int(value.size.width * value.size.height * 4)) }
        return value
    }
}

struct Cover: View {
    let url: URL?
    let title: String
    var size: CGFloat
    var radius: CGFloat = 14
    var wide: Bool = false
    @State private var picture: UIImage?

    var body: some View {
        let seed = title.utf8.reduce(0) { ($0 + Int($1)) % 4 }
        let palette = [Theme.dark,Color(red:0.24,green:0.22,blue:0.45),Color(red:0.023,green:0.34,blue:0.32),
                       Color(red:0.49,green:0.20,blue:0.14)]
        ZStack {
            palette[seed]
            if let picture {
                Image(uiImage:picture).resizable().scaledToFill()
            } else {
                LinearGradient(colors:[.white.opacity(0.11),.clear],startPoint:.topLeading,endPoint:.bottomTrailing)
                Image(systemName:"waveform").font(.system(size:size * 0.42,weight:.semibold)).foregroundStyle(Theme.lime)
            }
        }
        .frame(width:wide ? size * 1.55 : size,height:size)
        .clipShape(.rect(cornerRadius:radius,style:.continuous))
        .overlay(RoundedRectangle(cornerRadius:radius).strokeBorder(.black.opacity(0.05),lineWidth:0.7))
        .accessibilityHidden(true)
        .task(id:url) {
            picture = nil
            guard let url, let image = await Covers.shared.image(url), !Task.isCancelled else { return }
            picture = image
        }
    }
}

struct Brand: View {
    var body: some View {
        HStack(spacing:9) {
            ZStack {
                RoundedRectangle(cornerRadius:11).fill(Theme.dark)
                Image(systemName:"waveform").font(.system(size:20,weight:.bold)).foregroundStyle(Theme.lime)
                Capsule().fill(Theme.orange).frame(width:2.6,height:23).rotationEffect(.degrees(25))
            }.frame(width:34,height:34).accessibilityHidden(true)
            Text("Cutline").font(.system(size:29,weight:.heavy,design:.rounded)).tracking(-1.15)
        }.foregroundStyle(Theme.ink)
    }
}

struct CircleControl: View {
    let icon:String
    let label:String
    var action:()->Void
    var body:some View {
        Button(action:action) {
            Image(systemName:icon).font(.system(size:17,weight:.semibold)).frame(width:42,height:42)
                .background(Theme.tile,in:Circle()).overlay(Circle().stroke(Theme.line,lineWidth:0.8))
        }.buttonStyle(.plain).foregroundStyle(Theme.ink).accessibilityLabel(label).frame(minWidth:44,minHeight:44)
    }
}

struct Primary: ButtonStyle {
    var compact = false
    var light = false
    func makeBody(configuration:Configuration) -> some View {
        configuration.label
            .font(.system(.subheadline, design:.rounded, weight:.bold))
            .padding(.horizontal,compact ? 16:21)
            .frame(maxWidth:compact ? nil:.infinity,minHeight:compact ? 40:50)
            .background(light ? Theme.lime:Theme.ink,in:Capsule())
            .foregroundStyle(light ? Theme.dark:Theme.paper)
            .opacity(configuration.isPressed ? 0.75:1)
    }
}

struct Eyebrow: View {
    let text: String
    var body: some View {
        Text(text.uppercased()).font(.caption2.weight(.bold)).tracking(1.25)
    }
}

struct SectionTitle: View {
    let title:String
    var detail = ""
    var body:some View {
        HStack(alignment:.firstTextBaseline) {
            Text(title).font(.system(.title2,design:.rounded,weight:.bold)).tracking(-0.55).foregroundStyle(Theme.ink)
            Spacer()
            if !detail.isEmpty { Text(detail).font(.caption.weight(.semibold)).foregroundStyle(Theme.soft) }
        }
    }
}

struct Notice: View {
    var symbol = "exclamationmark.circle"
    let title: String
    let detail: String
    var actionName: String? = nil
    var action: (() -> Void)? = nil
    var body: some View {
        VStack(spacing:12) {
            Image(systemName:symbol).font(.system(size:28,weight:.medium))
                .frame(width:62,height:62).background(Theme.wash,in:Circle()).foregroundStyle(Theme.green)
            Text(title).font(.system(.title3,design:.rounded,weight:.bold))
            Text(detail).font(.subheadline).foregroundStyle(Theme.soft).lineSpacing(3).fixedSize(horizontal:false,vertical:true)
            if let actionName,let action { Button(actionName,action:action).buttonStyle(Primary(compact:true)).padding(.top,5) }
        }.multilineTextAlignment(.center).frame(maxWidth:.infinity).padding(20).foregroundStyle(Theme.ink)
    }
}

struct SourceTag: View {
    let source: Provider
    var body: some View {
        Label(source == .rss ? "RSS" : source.rawValue,systemImage:source.symbol)
            .labelStyle(.titleAndIcon).font(.caption.weight(.semibold)).foregroundStyle(Theme.accent(source))
    }
}

extension View {
    func page() -> some View {
        self.frame(maxWidth:.infinity,maxHeight:.infinity)
            .background(Theme.paper.ignoresSafeArea()).foregroundStyle(Theme.ink)
    }
}

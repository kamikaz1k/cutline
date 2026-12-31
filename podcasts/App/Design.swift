import SwiftUI
import ImageIO

enum Theme {
    static func pair(_ light: UInt, _ dark: UInt) -> Color {
        func swatch(_ n: UInt) -> UIColor {
            UIColor(red:CGFloat(n >> 16) / 255,green:CGFloat(n >> 8 & 255) / 255,blue:CGFloat(n & 255) / 255,alpha:1)
        }
        return Color(uiColor:UIColor { $0.userInterfaceStyle == .dark ? swatch(dark) : swatch(light) })
    }
    static let paper = pair(0xFAF8F2,0x101D19)
    static let tile = pair(0xFFFFFF,0x1C302A)
    static let ink = pair(0x102D26,0xFAF8F2)
    static let soft = pair(0x566B61,0xB7C8C0)
    static let green = pair(0x146146,0xDAFA86)
    static let wash = pair(0xE9EEE4,0x253C33)
    static let line = pair(0xDCDFD6,0x395047)
    static let dark = Color(red:0.043,green:0.165,blue:0.137)
    static let lime = Color(red:0.855,green:0.98,blue:0.515)
    static let orange = Color(red:1,green:0.475,blue:0.285)

    static func display(_ size:CGFloat,relativeTo style:Font.TextStyle = .title2) -> Font {
        .custom("Georgia-Bold",size:size,relativeTo:style)
    }
    static func label(_ size:CGFloat,relativeTo style:Font.TextStyle = .subheadline) -> Font {
        .custom("AvenirNext-DemiBold",size:size,relativeTo:style)
    }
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
    // NSCache supports concurrent reads while the actor fills it.
    private final class Memory: NSCache<NSURL,UIImage>, @unchecked Sendable {}
    private nonisolated let memory = Memory()
    nonisolated func cached(_ url:URL) -> UIImage? { memory.object(forKey:url as NSURL) }
    private var requests = [URL:Task<UIImage?,Never>]()
    init() { memory.totalCostLimit = 24 * 1024 * 1024 }

    // Apple charts often supply a 100 px thumbnail. Use a larger sleeve
    // where available and retain the original URL as the cache key.
    private func artwork(_ url:URL) async -> Data? {
        if url.host?.hasSuffix(".mzstatic.com") == true, url.query == nil,
           url.lastPathComponent.hasPrefix("100x100") {
            let filename = url.lastPathComponent.replacingOccurrences(of:"100x100",with:"600x600")
            let highRes = url.deletingLastPathComponent().appendingPathComponent(filename)
            if let bytes = try? await Directory.shared.artwork(highRes) { return bytes }
        }
        return try? await Directory.shared.artwork(url)
    }

    func image(_ url: URL) async -> UIImage? {
        if let known = cached(url) { return known }
        if let request = requests[url] { return await request.value }
        let request = Task<UIImage?,Never> {
            guard let data = await artwork(url),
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
    var fallbackURL: URL? = nil
    @State private var loaded: (url:URL, image:UIImage)?

    private func picture(for address:URL?) -> UIImage? {
        guard let address else { return nil }
        if let loaded, loaded.url == address { return loaded.image }
        return Covers.shared.cached(address)
    }

    var body: some View {
        ZStack {
            if let picture = picture(for:url) ?? picture(for:fallbackURL) {
                Image(uiImage:picture).resizable().scaledToFill()
            } else {
                SleevePlaceholder(title:title,size:size)
            }
        }
        .frame(width:wide ? size * 1.55 : size,height:size)
        .clipShape(.rect(cornerRadius:radius,style:.continuous))
        .overlay(RoundedRectangle(cornerRadius:radius).strokeBorder(.black.opacity(0.05),lineWidth:0.7))
        .accessibilityHidden(true)
        .task(id:url) {
            guard let url, loaded?.url != url else { return }
            if let cached = Covers.shared.cached(url) {
                loaded = (url,cached)
            } else if let image = await Covers.shared.image(url), !Task.isCancelled {
                loaded = (url,image)
            }
        }
    }
}

// A small, typeset sleeve also works when the publisher has no artwork.
private struct SleevePlaceholder:View {
    let title:String
    let size:CGFloat
    var body:some View {
        let index = title.utf8.reduce(0) { ($0 + Int($1)) % 4 }
        let palette = [Theme.dark,Color(red:0.18,green:0.3,blue:0.53),
                       Color(red:0.03,green:0.34,blue:0.31),Color(red:0.64,green:0.24,blue:0.14)]
        let initials = title.split(separator:" ").prefix(2).compactMap(\.first).map(String.init).joined()
        ZStack {
            palette[index]
            ForEach(0..<4,id:\.self) { i in
                Circle().stroke(.white.opacity(0.22),lineWidth:size * 0.012)
                    .frame(width:size * (0.58 + CGFloat(i)*0.17))
                    .offset(x:size * 0.34,y:size * 0.32)
            }
            if title == "Cutline Lab" || initials.isEmpty {
                Image(systemName:"waveform").font(.system(size:size * 0.38,weight:.semibold)).foregroundStyle(Theme.lime)
            } else {
                Text(initials.uppercased()).font(.custom("Georgia-Bold",fixedSize:size*0.39))
                    .tracking(-size*0.022).minimumScaleFactor(0.5).lineLimit(1).foregroundStyle(.white)
                    .frame(width:size*0.9)
            }
        }
    }
}

// The same jacket and etched record connect Discover and Now Playing.
// Animate the sleeve once. Leave the GPU free for audio analysis while playing.
struct RecordSleeve:View {
    let url:URL?
    let title:String
    let size:CGFloat
    var reveal:CGFloat = 0.36
    var fallbackURL:URL? = nil
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var opened = false

    var body:some View {
        ZStack(alignment:.leading) {
            Canvas { context, area in
                let bounds = CGRect(origin:.zero,size:area)
                let disc = Path(ellipseIn:bounds)
                context.fill(disc,with:.color(Color(red:0.035,green:0.075,blue:0.066)))
                context.stroke(disc,with:.color(.white.opacity(0.24)),lineWidth:0.8)
                for i in 1...32 {
                    let inset = area.width * CGFloat(i) / 94
                    let ring = Path(ellipseIn:bounds.insetBy(dx:inset,dy:inset))
                    context.stroke(ring,with:.color(.white.opacity(i.isMultiple(of:7) ? 0.26:0.11)),lineWidth:0.55)
                }
                context.fill(disc,with:.conicGradient(
                    Gradient(colors:[.clear,.white.opacity(0.17),.clear,.clear,.white.opacity(0.1),.clear]),
                    center:CGPoint(x:bounds.midX,y:bounds.midY),angle:.degrees(222)))
                let inset = area.width * 0.34
                context.fill(Path(ellipseIn:bounds.insetBy(dx:inset,dy:inset)),with:.color(Theme.orange))
                let hole = area.width * 0.481
                context.fill(Path(ellipseIn:bounds.insetBy(dx:hole,dy:hole)),with:.color(Theme.dark))
            }.frame(width:size*0.96,height:size*0.96)
                .offset(x:size*((opened || reduceMotion ? reveal:0)+0.02))
            Cover(url:url,title:title,size:size,radius:size*0.065,fallbackURL:fallbackURL)
                .shadow(color:.black.opacity(0.28),radius:size*0.065,x:2,y:5)
        }.frame(width:size*(1+reveal),alignment:.leading)
            .shadow(color:.black.opacity(0.17),radius:8,y:8)
            .accessibilityHidden(true)
            .onAppear {
                if !opened && !reduceMotion {
                    withAnimation(.easeOut(duration:0.52)) { opened = true }
                }
            }
    }
}

struct Brand: View {
    var body: some View {
        HStack(spacing:9) {
            HStack(spacing:2.5) {
                ForEach([12,24,30,20,11].indices,id:\.self) { index in
                    Capsule().fill(Theme.ink).frame(width:4,height:CGFloat([12,24,30,20,11][index]))
                }
            }.overlay {
                Capsule().fill(Theme.orange).frame(width:4,height:37).rotationEffect(.degrees(26))
                    .shadow(color:Theme.paper,radius:0,x:2,y:0)
            }.frame(width:33,height:38).accessibilityHidden(true)
            Text("Cutline").font(.custom("AvenirNext-Heavy",size:30,relativeTo:.title))
                .tracking(-1.35).lineLimit(1).minimumScaleFactor(0.67)
        }.foregroundStyle(Theme.ink).accessibilityAddTraits(.isHeader)
    }
}

struct CircleControl: View {
    let icon:String
    let label:String
    var action:()->Void
    var body:some View {
        Button(action:action) {
            Image(systemName:icon).font(.system(size:18,weight:.semibold)).frame(width:44,height:44)
                .background(Theme.wash,in:Circle()).contentShape(Circle())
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
    @Environment(\.dynamicTypeSize) private var type
    var body:some View {
        let stacked = type >= .xxLarge && !detail.isEmpty
        let layout = stacked ? AnyLayout(VStackLayout(alignment:.leading,spacing:4)):
                               AnyLayout(HStackLayout(alignment:.firstTextBaseline,spacing:8))
        layout {
            Text(title).font(Theme.display(23)).tracking(-0.6).foregroundStyle(Theme.ink)
                .accessibilityAddTraits(.isHeader)
            if !detail.isEmpty {
                if !stacked { Spacer(minLength:0) }
                Text(detail).font(.caption.weight(.semibold)).foregroundStyle(Theme.soft)
            }
        }.frame(maxWidth:.infinity,alignment:.leading)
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

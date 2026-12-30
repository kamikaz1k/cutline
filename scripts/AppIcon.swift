// Run at the project root with Xcode's swift for the iPhone app icon.
import CoreGraphics
import Foundation
import ImageIO

let size = 1024
let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
let context = CGContext(
  data: nil, width: size, height: size, bitsPerComponent: 8,
  bytesPerRow: size * 4, space: rgb, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
let bg = CGGradient(
  colorSpace: rgb, colorComponents: [0.115, 0.19, 0.166, 1, 0.041, 0.066, 0.064, 1],
  locations: [0, 1], count: 2)!
context.drawLinearGradient(
  bg, start: CGPoint(x: 0, y: 950), end: CGPoint(x: 720, y: 0),
  options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
context.setLineCap(.round)
context.setLineWidth(58)
let heights = [92, 226, 415, 544, 313, 180, 328, 214, 83]
for (i, height) in heights.enumerated() {
  let x = 152 + i * 90
  context.setStrokeColor(red: 0.59, green: 0.89, blue: 0.77, alpha: 1)
  context.move(to: CGPoint(x: x, y: 512 - height / 2))
  context.addLine(to: CGPoint(x: x, y: 512 + height / 2))
  context.strokePath()
}
for offset in [0, 1] {
  context.setLineWidth(offset == 0 ? 135 : 62)
  context.setStrokeColor(
    offset == 0
      ? CGColor(red: 0.082, green: 0.13, blue: 0.116, alpha: 1)
      : CGColor(red: 1, green: 0.39, blue: 0.21, alpha: 1))
  context.move(to: CGPoint(x: 384, y: 178))
  context.addLine(to: CGPoint(x: 680, y: 846))
  context.strokePath()
}
let url = URL(fileURLWithPath: "apple/Assets.xcassets/AppIcon.appiconset/Cutline.png")
let writer = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
CGImageDestinationAddImage(writer, context.makeImage()!, nil)
precondition(CGImageDestinationFinalize(writer))

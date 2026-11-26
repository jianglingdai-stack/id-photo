// 证件照抠图 + 人脸定位
// 策略：优先用「人像分割」(person segmentation)，失败再退回「前景实例分割」
// 用法: ./cutout <in> <out>
// 输出: 透明背景 PNG + stdout JSON {width,height,face,method,coverage}

import Foundation
import Vision
import CoreImage
import AppKit

let args = CommandLine.arguments

// ── 方向检测模式：./cutout --orient <image> ──
if args.count >= 3 && args[1] == "--orient" {
    let url = URL(fileURLWithPath: args[2])
    guard let src = NSImage(contentsOf: url),
          let cg = src.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        FileHandle.standardError.write("cannot load image\n".data(using:.utf8)!); exit(2)
    }
    // 四个候选方向：正立的那一个，眼睛连线应当接近水平
    let cands: [(CGImagePropertyOrientation, Int)] = [
        (.up, 0), (.right, 90), (.down, 180), (.left, 270)
    ]
    var debug: [[String: Any]] = []
    var best: (deg: Int, score: Double)? = nil
    var scores: [(Int, Double)] = []

    for (o, deg) in cands {
        let h = VNImageRequestHandler(cgImage: cg, orientation: o, options: [:])
        let req = VNDetectFaceLandmarksRequest()   // 必须用它，矩形请求不带关键点
        try? h.perform([req])
        let faces = req.results ?? []

        var bestScore = 0.0
        var eyeInfo: [Double] = []

        for f in faces {
            let bb = f.boundingBox
            let area = Double(bb.width * bb.height)

            // 眼睛水平度：正立时两眼连线接近水平
            var horizontal = 0.0
            if let lm = f.landmarks, let le = lm.leftEye?.normalizedPoints,
               let re = lm.rightEye?.normalizedPoints, !le.isEmpty, !re.isEmpty {
                func center(_ pts: [CGPoint]) -> CGPoint {
                    let x = pts.reduce(0) { $0 + $1.x } / CGFloat(pts.count)
                    let y = pts.reduce(0) { $0 + $1.y } / CGFloat(pts.count)
                    return CGPoint(x: x, y: y)
                }
                let a = center(le), b = center(re)
                let dx = Double(abs(b.x - a.x)), dy = Double(abs(b.y - a.y))
                let ndx = dx * Double(bb.width), ndy = dy * Double(bb.height)
                let total = ndx + ndy
                if total > 0 {
                    horizontal = ndx / total          // 1=水平，0=竖直
                    // 正立时眼睛在脸框偏上（Vision 坐标原点在左下，y≈0.6）
                    // 倒置时同一张脸会被"上下颠倒"地检出，眼睛跑到下半部（y≈0.4）
                    let eyeY = Double((a.y + b.y) / 2)
                    let uprightBonus = (eyeY > 0.5) ? 1.0 : 0.35
                    horizontal *= uprightBonus
                    eyeInfo.append(round(horizontal * 100) / 100)
                }
            }

            // 有眼睛数据时以水平度为主；没有则按面积×长宽比
            let score: Double
            if horizontal > 0 {
                score = area * Double(f.confidence) * pow(horizontal, 2)
            } else {
                let ratio = Double(bb.height / max(bb.width, 0.0001))
                let w = ratio < 1.10 ? 0.25 : (ratio > 2.2 ? 0.5 : 1.0)
                score = area * w * Double(f.confidence) * 0.6
            }
            if score > bestScore { bestScore = score }
        }

        debug.append(["deg": deg, "faces": faces.count,
                      "score": round(bestScore * 10000) / 10000, "eyes": eyeInfo])

        scores.append((deg, bestScore))
        if bestScore > 0, best == nil || bestScore > best!.score * 1.15 {
            best = (deg, bestScore)
        }
    }

    var method = best != nil ? "face" : "none"

    // 置信度不够突出 → 判定为"不确定"，宁可不转，也别转错
    if let b = best, method == "face" {
        let others = scores.filter { $0.0 != b.deg }.map { $0.1 }
        let second = others.max() ?? 0
        if second > 0 && b.score < second * 1.5 {
            method = "ambiguous"
            best = (0, b.score)
        }
    }

    // 没有人脸 → 文字方向兜底
    if best == nil {
        var bestText: (deg: Int, count: Int)? = nil
        for (o, deg) in cands {
            let h = VNImageRequestHandler(cgImage: cg, orientation: o, options: [:])
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .fast
            req.recognitionLanguages = ["zh-Hans", "en-US"]
            try? h.perform([req])
            let n = (req.results ?? []).count
            if n > 0 && (bestText == nil || n > bestText!.count) { bestText = (deg, n) }
        }
        if let bt = bestText, bt.count >= 3 { best = (bt.deg, 0); method = "text" }
    }

    let payload: [String: Any] = [
        "rotate": best?.deg ?? 0,
        "face_found": method == "face",
        "method": method,
        "score": best?.score ?? 0,
        "debug": debug,
    ]
    let jd = try! JSONSerialization.data(withJSONObject: payload)
    print(String(data: jd, encoding: .utf8)!)
    exit(0)
}

let inURL = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])

guard let src = NSImage(contentsOf: inURL),
      let cg = src.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(2) }
let W = cg.width, H = cg.height
let ciCtx = CIContext()
let handler = VNImageRequestHandler(cgImage: cg, options: [:])

// ── 人脸框（用于定位）──
var faceRect: [Double] = []
let faceReq = VNDetectFaceRectanglesRequest()
try? handler.perform([faceReq])
if let f = faceReq.results?.first {
    let bb = f.boundingBox
    faceRect = [bb.minX * Double(W), (1.0 - bb.maxY) * Double(H),
                bb.width * Double(W), bb.height * Double(H)]
}

// ── 抠图 ──
var alphaMask: CGImage? = nil
var method = "none"
var coverage = 0.0

// 掩膜覆盖率（抽样统计非零像素）
func maskCoverage(_ img: CGImage) -> Double {
    guard let data = img.dataProvider?.data, let ptr = CFDataGetBytePtr(data) else { return 0 }
    let len = CFDataGetLength(data)
    let bpp = max(1, img.bitsPerPixel / 8)
    var covered = 0, total = 0
    var i = 0
    while i < len {
        total += 1
        if ptr[i] > 16 { covered += 1 }
        i += 997 * bpp
    }
    return total > 0 ? Double(covered) / Double(total) : 0
}

// 1) 人像分割（低于 2% 覆盖率视为没识别到人，退回实例分割）
let personReq = VNGeneratePersonSegmentationRequest()
personReq.qualityLevel = .accurate
personReq.outputPixelFormat = kCVPixelFormatType_OneComponent8
if (try? handler.perform([personReq])) != nil, let obs = personReq.results?.first {
    let maskCI = CIImage(cvPixelBuffer: obs.pixelBuffer)
    let scaled = maskCI.transformed(by: CGAffineTransform(
        scaleX: CGFloat(W) / maskCI.extent.width,
        y: CGFloat(H) / maskCI.extent.height))
    if let m = ciCtx.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: W, height: H)) {
        let cov = maskCoverage(m)
        if cov >= 0.02 {
            alphaMask = m
            method = "person"
            coverage = cov
        }
    }
}

// 2) 兜底：前景实例分割
if alphaMask == nil {
    let req = VNGenerateForegroundInstanceMaskRequest()
    if (try? handler.perform([req])) != nil, let result = req.results?.first,
       let buf = try? result.generateMaskedImage(
            ofInstances: result.allInstances, from: handler, croppedToInstancesExtent: false) {
        let ci = CIImage(cvPixelBuffer: buf)
        let m = ciCtx.createCGImage(ci, from: ci.extent)
        alphaMask = m
        method = "instance"
        coverage = m.map(maskCoverage) ?? 0
    }
}

guard let mask = alphaMask else {
    FileHandle.standardError.write("no subject\n".data(using:.utf8)!); exit(3)
}

// 组装 RGBA 输出
let baseCI = CIImage(cgImage: cg, options: [.colorSpace: CGColorSpaceCreateDeviceRGB()])
var outCG: CGImage? = nil

if method == "person" {
    // 用 mask 作为 alpha，与原图混合
    let maskCI = CIImage(cgImage: mask)
    let transparent = CIImage(color: .clear).cropped(to: baseCI.extent)
    let blend = CIFilter(name: "CIBlendWithMask", parameters: [
        kCIInputImageKey: baseCI,
        kCIInputBackgroundImageKey: transparent,
        kCIInputMaskImageKey: maskCI,
    ])?.outputImage
    if let b = blend {
        outCG = ciCtx.createCGImage(b, from: baseCI.extent)
    }
} else {
    outCG = mask
}

guard let out = outCG else { exit(4) }


let rep = NSBitmapImageRep(cgImage: out)
if let png = rep.representation(using: .png, properties: [:]) {
    try? png.write(to: outURL)
}
let payload: [String: Any] = [
    "width": W, "height": H, "face": faceRect,
    "method": method, "coverage": coverage,
]
let jd = try! JSONSerialization.data(withJSONObject: payload)
print(String(data: jd, encoding: .utf8)!)

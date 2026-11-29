import Foundation
import Vision
import AppKit

// Minimal macOS Vision OCR CLI supporting English + Hindi mixed scripts.
// Usage: ocr_bin <image1.png> [<image2.png> ...]
for imgPath in CommandLine.arguments.dropFirst() {
    var payload: [String: Any] = ["path": imgPath, "items": []]
    if let img = NSImage(contentsOfFile: imgPath),
       let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.recognitionLanguages = ["en-US", "hi-IN"]
        req.usesLanguageCorrection = true
        let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
        try? handler.perform([req])
        var items: [[String: Any]] = []
        for obs in req.results ?? [] {
            if let top = obs.topCandidates(1).first {
                let b = obs.boundingBox
                items.append([
                    "x": b.minX,
                    "y": 1.0 - b.maxY,
                    "w": b.width,
                    "text": top.string,
                ])
            }
        }
        payload["items"] = items
    }
    if let data = try? JSONSerialization.data(withJSONObject: payload),
       let line = String(data: data, encoding: .utf8) {
        print(line)
    }
}

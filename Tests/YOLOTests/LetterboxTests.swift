// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import CoreGraphics
import CoreImage
import XCTest

@testable import UltralyticsYOLO

/// Verifies the model-input letterbox is robust across camera aspect ratios (16:9 and 4:3, portrait and landscape).
///
/// The camera capture preset determines the frame aspect (e.g. `.photo`/`.vga640x480` are 4:3, `.hd1280x720` is
/// 16:9). The letterbox scales the frame to fit the square model input and pads the short axis, so the bars land
/// left/right for tall frames and top/bottom for wide frames. `inputRect(fromModelRect:)` must invert that for any
/// aspect so detections map back onto the full camera frame regardless of where the bars fall.
final class LetterboxTests: XCTestCase {

  /// A predictor configured for a 640×640 model input and a given camera frame size.
  private func predictor(_ cameraWidth: CGFloat, _ cameraHeight: CGFloat) -> BasePredictor {
    let p = BasePredictor()
    p.modelInputSize = (width: 640, height: 640)
    p.inputSize = CGSize(width: cameraWidth, height: cameraHeight)
    return p
  }

  /// The active (non-padded) model rect for each format must map back to the full camera frame.
  ///
  /// `activeRect` is the letterboxed image region inside the 640×640 input, derived from `gain = min(640/W, 640/H)`
  /// and centered padding — tall frames pad x (left/right bars), wide frames pad y (top/bottom bars).
  func testActiveRegionMapsToFullFrame() {
    let cases: [(w: CGFloat, h: CGFloat, activeRect: CGRect, desc: String)] = [
      (720, 1280, CGRect(x: 140, y: 0, width: 360, height: 640), "16:9 portrait → left/right bars"),
      (480, 640, CGRect(x: 80, y: 0, width: 480, height: 640), "4:3 portrait → left/right bars"),
      (
        1280, 720, CGRect(x: 0, y: 140, width: 640, height: 360), "16:9 landscape → top/bottom bars"
      ),
      (640, 480, CGRect(x: 0, y: 80, width: 640, height: 480), "4:3 landscape → top/bottom bars"),
    ]
    for c in cases {
      let mapped = predictor(c.w, c.h).inputRect(fromModelRect: c.activeRect)
      XCTAssertEqual(mapped.minX, 0, accuracy: 1, "\(c.desc): minX")
      XCTAssertEqual(mapped.minY, 0, accuracy: 1, "\(c.desc): minY")
      XCTAssertEqual(mapped.width, c.w, accuracy: 1, "\(c.desc): width")
      XCTAssertEqual(mapped.height, c.h, accuracy: 1, "\(c.desc): height")
    }
  }

  /// The model-space center must map to the camera-frame center for any aspect ratio.
  func testCenterMapsToCenter() {
    for (w, h) in [(720.0, 1280.0), (480.0, 640.0), (1280.0, 720.0), (640.0, 480.0)] {
      let mapped = predictor(CGFloat(w), CGFloat(h))
        .inputRect(fromModelRect: CGRect(x: 319, y: 319, width: 2, height: 2))
      XCTAssertEqual(mapped.midX, CGFloat(w) / 2, accuracy: 2, "center X for \(w)x\(h)")
      XCTAssertEqual(mapped.midY, CGFloat(h) / 2, accuracy: 2, "center Y for \(w)x\(h)")
    }
  }

  /// The Core AI backend letterboxes without Vision, so its tensor must use the same geometry as the transform above:
  /// RGB CHW in 0-1, image rows top-down, and Ultralytics' 114-gray padding on the short axis. A frame that needs
  /// scaling renders through Core Image; a BGRA pixel buffer already at the model scale is copied row by row.
  func testCoreAIInputLetterboxesToRGBPlanes() throws {
    // Core Image is bottom-left origin: red fills the top half of the frame, blue the bottom half.
    let red = CIImage(color: CIColor(red: 1, green: 0, blue: 0))
      .cropped(to: CGRect(x: 0, y: 320, width: 1280, height: 320))
    let blue = CIImage(color: CIColor(red: 0, green: 0, blue: 1))
      .cropped(to: CGRect(x: 0, y: 0, width: 1280, height: 320))

    // The same picture as a 640x320 BGRA buffer: rows are top-down, so red comes first.
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(nil, 640, 320, kCVPixelFormatType_32BGRA, nil, &buffer)
    let frame = try XCTUnwrap(buffer)
    CVPixelBufferLockBaseAddress(frame, [])
    let half = CVPixelBufferGetBytesPerRow(frame) * 160
    var (redPixel, bluePixel): (UInt32, UInt32) = (0xFFFF_0000, 0xFF00_00FF)
    let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(frame))
    memset_pattern4(base, &redPixel, half)
    memset_pattern4(base + half, &bluePixel, half)
    CVPixelBufferUnlockBaseAddress(frame, [])

    // Both are 2:1 frames → 640×320 active region with 160-pixel top/bottom bars.
    for (p, image) in [
      (predictor(1280, 640), red.composited(over: blue)),
      (predictor(640, 320), CIImage(cvPixelBuffer: frame)),
    ] {
      // A new request per case: its buffer starts at zero, so neither case can pass on what the other left in it.
      var input: [Float] = []
      let request = try CoreAIRequest(width: 640, height: 640) {
        input = Array($0)
        return []
      }
      _ = try p.coreAIOutputs(from: image, for: request)

      func rgb(x: Int, y: Int) -> [Float] { (0..<3).map { input[$0 * 640 * 640 + y * 640 + x] } }
      XCTAssertEqual(input.count, 3 * 640 * 640)
      let gray = Float(114.0 / 255)
      let expected: [(y: Int, rgb: [Float])] = [
        (80, [gray, gray, gray]),  // top bar
        (200, [1, 0, 0]),  // upper half of the active region
        (440, [0, 0, 1]),  // lower half of the active region
        (560, [gray, gray, gray]),  // bottom bar
      ]
      for row in expected {
        for (value, reference) in zip(rgb(x: 320, y: row.y), row.rgb) {
          XCTAssertEqual(
            value, reference, accuracy: 0.01, "\(image.extent.width) wide, row \(row.y)")
        }
      }
    }
  }
}

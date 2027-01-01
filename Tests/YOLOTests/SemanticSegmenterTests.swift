// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import CoreML
import XCTest

@testable import UltralyticsYOLO

/// Tests for SemanticSegmenter logits post-processing (per-pixel class argmax).
final class SemanticSegmenterTests: XCTestCase {

  func testPostProcessSemanticArgmaxNCHW() {
    // Logits [1, C=3, H=2, W=2] in NCHW. Layout index = c*HW + y*W + x, HW = 4.
    // Pixel argmax (lowest class index wins ties):
    //   (0,0): c=[0.1, 0.9, 0.2] -> 1
    //   (0,1): c=[0.5, 0.1, 0.3] -> 0
    //   (1,0): c=[0.2, 0.2, 0.8] -> 2
    //   (1,1): c=[0.7, 0.7, 0.1] -> 0 (tie c0/c1 -> c0)
    let segmenter = SemanticSegmenter()
    segmenter.labels = ["a", "b", "c"]  // makes the NCHW axis heuristic unambiguous (shape[1] == labels.count)

    let logits = try! MLMultiArray(shape: [1, 3, 2, 2] as [NSNumber], dataType: .float32)
    let values: [Float] = [
      0.1, 0.5, 0.2, 0.7,  // class 0 plane
      0.9, 0.1, 0.2, 0.7,  // class 1 plane
      0.2, 0.3, 0.8, 0.1,  // class 2 plane
    ]
    let p = logits.dataPointer.assumingMemoryBound(to: Float.self)
    for i in 0..<values.count { p[i] = values[i] }

    guard let mask = segmenter.postProcessSemantic(logits) else {
      XCTFail("postProcessSemantic returned nil")
      return
    }

    XCTAssertEqual(mask.width, 2)
    XCTAssertEqual(mask.height, 2)
    XCTAssertEqual(mask.classMap, [1, 0, 2, 0])
  }

  func testPostProcessSemanticArgmaxSIMDRowsMatchScalar() throws {
    // Rows of 11 pixels cover one 8-wide SIMD block plus a scalar tail; quantized random logits force ties.
    let (classes, height, width) = (5, 3, 11)
    let segmenter = SemanticSegmenter()
    segmenter.labels = (0..<classes).map { "c\($0)" }
    let logits = try MLMultiArray(
      shape: [1, classes, height, width] as [NSNumber], dataType: .float32)
    let p = logits.dataPointer.assumingMemoryBound(to: Float.self)
    var generator = SystemRandomNumberGenerator()
    for i in 0..<logits.count { p[i] = Float(Int.random(in: 0..<4, using: &generator)) }

    let plane = height * width
    let expected = (0..<plane).map { i in
      Int32(
        (0..<classes).max { a, b in
          p[a * plane + i] < p[b * plane + i] || (p[a * plane + i] == p[b * plane + i] && a > b)
        }!)
    }
    XCTAssertEqual(segmenter.postProcessSemantic(logits)?.classMap, expected)
  }

  func testClassMapMaskImagePixelColors() {
    // In-graph-ArgMax export shape [1, H, W]: the vImage paint path must write RGBA byte order with
    // each pixel taking its class's palette color and full alpha.
    let segmenter = SemanticSegmenter()
    segmenter.labels = ["a", "b", "c"]

    let classMap = try! MLMultiArray(shape: [1, 2, 2] as [NSNumber], dataType: .int32)
    let ids: [Int32] = [1, 0, 2, 0]
    let p = classMap.dataPointer.assumingMemoryBound(to: Int32.self)
    for i in 0..<ids.count { p[i] = ids[i] }

    guard let mask = segmenter.postProcessSemantic(classMap), let image = mask.maskImage,
      let data = image.dataProvider?.data as Data?
    else {
      XCTFail("postProcessSemantic returned no mask image")
      return
    }
    XCTAssertEqual(mask.classMap, ids)

    let colors = (0..<3).map { ultralyticsColors[$0 % ultralyticsColors.count] }
    for (pixel, id) in ids.enumerated() {
      let expected = UIColor(cgColor: colors[Int(id)].cgColor)
      var r: CGFloat = 0
      var g: CGFloat = 0
      var b: CGFloat = 0
      expected.getRed(&r, green: &g, blue: &b, alpha: nil)
      let o = pixel * 4
      XCTAssertEqual(data[o], UInt8(r * 255), "red, pixel \(pixel)")
      XCTAssertEqual(data[o + 1], UInt8(g * 255), "green, pixel \(pixel)")
      XCTAssertEqual(data[o + 2], UInt8(b * 255), "blue, pixel \(pixel)")
      XCTAssertEqual(data[o + 3], 255, "alpha, pixel \(pixel)")
    }
  }

  func testNonContiguousClassMapUsesStrides() throws {
    let segmenter = SemanticSegmenter()
    segmenter.labels = ["a", "b", "c"]
    let pointer = UnsafeMutableRawPointer.allocate(
      byteCount: 8 * MemoryLayout<Float>.stride, alignment: MemoryLayout<Float>.alignment)
    pointer.initializeMemory(as: Float.self, repeating: 0, count: 8)
    let values = pointer.assumingMemoryBound(to: Float.self)
    values[0] = 1
    values[2] = 0
    values[4] = 2
    values[6] = 1
    let classMap = try MLMultiArray(
      dataPointer: pointer, shape: [1, 2, 2], dataType: .float32, strides: [8, 4, 2]
    ) { pointer in
      pointer.deallocate()
    }

    let mask = try XCTUnwrap(segmenter.postProcessSemantic(classMap))

    XCTAssertEqual(mask.classMap, [1, 0, 2, 1])
  }

  func testInvalidSemanticShapeReturnsNil() throws {
    let segmenter = SemanticSegmenter()
    let invalid = try MLMultiArray(shape: [2, 2], dataType: .float32)

    XCTAssertNil(segmenter.postProcessSemantic(invalid))
  }
}

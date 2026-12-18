// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO SDK, implementing oriented bounding box (OBB) detection.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  ObbDetector detects objects at arbitrary orientations, predicting center, width, height, and rotation angle for
//  each box. Supports both traditional and YOLO26 end2end OBB output formats and includes a fast NMS that caches each
//  box's polygon, area, and axis-aligned bounding box, using AABB overlap as a cheap filter before computing polygon
//  intersection via the Sutherland–Hodgman algorithm.

import Accelerate
import CoreML
import Foundation
import UIKit
import Vision

/// Specialized predictor for YOLO models that detect objects using oriented (rotated) bounding boxes.
public final class ObbDetector: BasePredictor, @unchecked Sendable {

  override func processObservations(for request: VNRequest, _ error: Error?) {
    markInferenceEnd()
    guard let prediction = featureArrays(request).first else {
      self.isUpdating = false
      return
    }
    let obbResults = buildResults(from: prediction)
    self.updateTime()
    var result = YOLOResult(
      orig_shape: inputSize, boxes: [], obb: obbResults,
      speed: self.t2, fps: 1 / self.t4, names: labels, colors: colors)
    applyTimingBreakdown(&result, smoothed: true)
    result.originalImage = currentOriginalImage
    self.currentOnResultsListener?.on(result: result)
  }

  public override func predictOnImage(image: CIImage) -> YOLOResult {
    guard let request = visionRequest else {
      return YOLOResult(orig_shape: inputSize, boxes: [], speed: 0, names: labels)
    }
    let requestHandler = makeRequestHandler(for: image)

    guard perform(request, with: requestHandler, errorMessage: "OBB detection failed"),
      let prediction = featureArrays(request).first
    else {
      return YOLOResult(
        orig_shape: inputSize, boxes: [], speed: finishTiming(notify: false), names: labels)
    }
    markInferenceEnd()
    let obbResults = buildResults(from: prediction)
    let speed = finishTiming(notify: false)  // before drawing: annotation is excluded from timings
    let annotatedImage = drawOBBsOnCIImage(
      ciImage: image, obbDetections: obbResults, colors: colors)
    var result = YOLOResult(
      orig_shape: inputSize, boxes: [], obb: obbResults,
      annotatedImage: annotatedImage,
      speed: speed, names: labels, colors: colors)
    applyTimingBreakdown(&result)
    if capturesOriginalImage {
      result.originalImage = UIImage(ciImage: image)
    }
    return result
  }

  private func buildResults(from prediction: MLMultiArray) -> [OBBResult] {
    let nmsResults = postProcessOBB(
      feature: prediction,
      confidenceThreshold: Float(self.confidenceThreshold),
      iouThreshold: Float(self.iouThreshold))
    return nmsResults.prefix(self.numItemsThreshold).map { result in
      return OBBResult(
        box: inputOBB(fromModelOBB: result.box), confidence: result.score,
        cls: labelName(for: result.cls), index: result.cls)
    }
  }

  func postProcessOBB(
    feature: MLMultiArray,
    confidenceThreshold: Float,
    iouThreshold: Float
  ) -> [(box: OBB, score: Float, cls: Int)] {
    let shape = feature.shape.map { $0.intValue }
    guard shape.count == 3 else { return [] }

    // YOLO26 end2end OBB: [1, max_det, 7] where 7 = cx,cy,w,h,conf,class_id,angle (center xywh, NOT xyxy)
    // Traditional OBB: [1, 4+nc+1, num_anchors] where shape[2] > shape[1]
    if shape[2] < shape[1] {
      return postProcessEnd2EndOBB(
        feature: feature, shape: shape, confidenceThreshold: confidenceThreshold)
    }

    let shape1 = shape[1]
    let numAnchors = shape[2]
    let numClasses = shape1 - 5  // (4 + numClasses + 1) = shape1

    let pointer = feature.dataPointer.bindMemory(to: Float.self, capacity: feature.count)
    let strides = feature.strides.map { $0.intValue }
    let channelStride = strides[1]
    let anchorStride = strides[2]
    let inputW = Float(modelInputSize.width)
    let inputH = Float(modelInputSize.height)

    // The same vectorized per-anchor maxima prefilter as `ObjectDetector`: the strided per-anchor class scan runs only
    // for anchors that pass (or whose maximum is NaN).
    var maxScores = [Float](repeating: 0, count: numAnchors)
    maxScores.withUnsafeMutableBufferPointer { maxima in
      for c in 0..<numClasses {
        vDSP_vmax(
          pointer + (4 + c) * channelStride, vDSP_Stride(anchorStride), maxima.baseAddress!, 1,
          maxima.baseAddress!, 1, vDSP_Length(numAnchors))
      }
    }

    var boxes = [OBB]()
    var scores = [Float]()
    var classes = [Int]()
    for i in 0..<numAnchors where !(maxScores[i] <= confidenceThreshold) {
      let anchorOffset = i * anchorStride
      var bestScore: Float = 0
      var bestClass = 0
      for c in 0..<numClasses {
        let score = pointer[(4 + c) * channelStride + anchorOffset]
        if score > bestScore {
          bestScore = score
          bestClass = c
        }
      }
      guard bestScore > confidenceThreshold else { continue }
      // The angle is the last channel
      boxes.append(
        OBB(
          cx: pointer[anchorOffset] / inputW, cy: pointer[channelStride + anchorOffset] / inputH,
          w: pointer[2 * channelStride + anchorOffset] / inputW,
          h: pointer[3 * channelStride + anchorOffset] / inputH,
          angle: pointer[(4 + numClasses) * channelStride + anchorOffset]))
      scores.append(bestScore)
      classes.append(bestClass)
    }

    let keep = nonMaxSuppressionOBB(boxes: boxes, scores: scores, iouThreshold: iouThreshold)
    return keep.map { (boxes[$0], scores[$0], classes[$0]) }
  }

  /// Processes YOLO26 end2end OBB output `[1, max_det, 7]` where each detection is
  /// `[cx, cy, w, h, conf, class_id, angle]` in pixel coords. OBB uses `dist2rbox()` which always outputs center-based
  /// xywh (not xyxy like detect). The one-to-one head needs no NMS.
  private func postProcessEnd2EndOBB(
    feature: MLMultiArray,
    shape: [Int],
    confidenceThreshold: Float
  ) -> [(box: OBB, score: Float, cls: Int)] {
    let numDetections = shape[1]
    let numFields = shape[2]
    let strides = feature.strides.map { $0.intValue }
    let pointer = feature.dataPointer.assumingMemoryBound(to: Float.self)
    let detStride = strides[1]
    let fieldStride = strides[2]
    let inputW = Float(modelInputSize.width)
    let inputH = Float(modelInputSize.height)

    var results: [(box: OBB, score: Float, cls: Int)] = []

    for i in 0..<numDetections {
      let base = i * detStride
      let conf = pointer[base + 4 * fieldStride]
      guard conf > confidenceThreshold else { continue }

      // OBB boxes are center-based xywh from dist2rbox (NOT xyxy like detect)
      let cx = pointer[base] / inputW
      let cy = pointer[base + fieldStride] / inputH
      let w = pointer[base + 2 * fieldStride] / inputW
      let h = pointer[base + 3 * fieldStride] / inputH
      let classId = numFields > 6 ? Int(pointer[base + 5 * fieldStride]) : 0

      // Angle is the last field — OBB26 outputs raw angle in radians (no sigmoid needed,
      // model learns to predict radians directly, used with cos/sin in dist2rbox)
      let angle = pointer[base + (numFields - 1) * fieldStride]

      let obb = OBB(cx: cx, cy: cy, w: w, h: h, angle: angle)
      results.append((box: obb, score: conf, cls: classId))
    }

    return results
  }

  /// Fast NMS for oriented bounding boxes. Caches each box's polygon, area, and axis-aligned bounding box, then uses a
  /// cheap AABB overlap check before computing polygon intersection IoU.
  public func nonMaxSuppressionOBB(
    boxes: [OBB],
    scores: [Float],
    iouThreshold: Float
  ) -> [Int] {
    // 1) Sort boxes by descending confidence
    let sortedIndices = scores.enumerated()
      .sorted { $0.element > $1.element }
      .map { $0.offset }

    // 2) Precompute geometry for each OBB to speed up IoU checks
    let precomputed: [OBBInfo] = boxes.map { OBBInfo($0) }

    var selected: [Int] = []
    selected.reserveCapacity(boxes.count)

    var active = [Bool](repeating: true, count: boxes.count)

    // 3) NMS
    for i in 0..<sortedIndices.count {
      let idx = sortedIndices[i]
      if !active[idx] {
        continue
      }
      // This box survives => keep it
      selected.append(idx)

      // Compare with lower-score boxes
      let boxA = precomputed[idx]
      for j in (i + 1)..<sortedIndices.count {
        let idxB = sortedIndices[j]
        if active[idxB] {
          // Cheap bounding-box check first
          if boxA.aabbIntersects(with: precomputed[idxB]) {
            // Then do real IoU
            let iouVal = boxA.iou(with: precomputed[idxB])
            if iouVal > iouThreshold {
              active[idxB] = false
            }
          }
        }
      }
    }

    return selected
  }

}

/// Cached geometry of an OBB for NMS: its Gaussian (center and covariance `[[a, c], [c, b]]`) and axis-aligned bounds.
public struct OBBInfo {
  let cx: Double
  let cy: Double
  let a: Double
  let b: Double
  let c: Double
  let aabb: CGRect  // Axis-aligned bounding box for quick overlap check

  init(_ obb: OBB) {
    let (w2, h2) = (Double(obb.w * obb.w) / 12, Double(obb.h * obb.h) / 12)
    let (cos, sin) = (Foundation.cos(Double(obb.angle)), Foundation.sin(Double(obb.angle)))
    self.cx = Double(obb.cx)
    self.cy = Double(obb.cy)
    self.a = w2 * cos * cos + h2 * sin * sin
    self.b = w2 * sin * sin + h2 * cos * cos
    self.c = (w2 - h2) * cos * sin
    self.aabb = obb.toAABB()
  }

  /// Returns true if the axis-aligned bounding boxes overlap. If false, the IoU is at most ~0.12 (two equal boxes side
  /// by side), below any NMS threshold, so it can be skipped.
  func aabbIntersects(with other: OBBInfo) -> Bool {
    return aabb.intersects(other.aabb)
  }

  /// Probabilistic IoU of the two boxes' Gaussians (1 - Hellinger distance), as `batch_probiou` in Ultralytics Python.
  func iou(with other: OBBInfo) -> Float {
    let eps = 1e-7
    let (a, b, c) = (self.a + other.a, self.b + other.b, self.c + other.c)
    let det = a * b - c * c
    let (dx, dy) = (other.cx - cx, cy - other.cy)
    let t1 = (a * dy * dy + b * dx * dx) / (det + eps) * 0.25
    let t2 = c * dx * dy / (det + eps) * 0.5
    let spread =
      max(self.a * self.b - self.c * self.c, 0) * max(other.a * other.b - other.c * other.c, 0)
    let t3 = 0.5 * log(det / (4 * spread.squareRoot() + eps) + eps)
    let distance = min(max(t1 + t2 + t3, eps), 80)
    return Float(1 - (1 - exp(-distance) + eps).squareRoot())
  }
}

extension OBB {
  /// Returns the axis-aligned bounding box enclosing this rotated box.
  func toAABB() -> CGRect {
    let poly = toPolygon()
    var minX = CGFloat.infinity
    var maxX = -CGFloat.infinity
    var minY = CGFloat.infinity
    var maxY = -CGFloat.infinity
    for p in poly {
      if p.x < minX { minX = p.x }
      if p.x > maxX { maxX = p.x }
      if p.y < minY { minY = p.y }
      if p.y > maxY { maxY = p.y }
    }
    return CGRect(
      x: minX, y: minY,
      width: maxX - minX,
      height: maxY - minY)
  }
}

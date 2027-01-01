// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO Package, implementing semantic segmentation functionality.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  SemanticSegmenter extends BasePredictor to produce a dense class map for the full scene without separating
//  individual object instances. It supports both [1, C, H, W] and [1, H, W, C] tensor layouts, removes letterbox
//  padding via the input mask crop rect, and renders a color overlay for visualization.

import Accelerate
import CoreML
import Foundation
import UIKit
import Vision

/// Specialized predictor for YOLO semantic segmentation models that produce dense class maps.
public final class SemanticSegmenter: BasePredictor, @unchecked Sendable {
  private var colorCache: (classCount: Int, colors: [UInt32])?

  override func processObservations(for request: VNRequest, _ error: Error?) {
    markInferenceEnd()
    let semanticMask = featureArrays(request).first.flatMap { postProcessSemantic($0) }
    self.updateTime()
    var result = YOLOResult(
      orig_shape: inputSize, boxes: [], semanticMask: semanticMask, speed: self.t2,
      fps: 1 / self.t4, names: labels, colors: colors)
    applyTimingBreakdown(&result, smoothed: true)
    result.originalImage = currentOriginalImage
    self.currentOnResultsListener?.on(result: result)
  }

  public override func predictOnImage(image: CIImage) -> YOLOResult {
    guard let request = visionRequest else {
      return YOLOResult(orig_shape: inputSize, boxes: [], speed: 0, names: labels)
    }

    var semanticMask: SemanticMask?
    let requestHandler = makeRequestHandler(for: image)
    if perform(request, with: requestHandler, errorMessage: "Semantic segmentation failed") {
      markInferenceEnd()
      semanticMask = featureArrays(request).first.flatMap { postProcessSemantic($0) }
    }

    var result = YOLOResult(
      orig_shape: inputSize, boxes: [], semanticMask: semanticMask,
      speed: 0, names: labels, colors: colors)
    result.speed = finishTiming(notify: false)  // before drawing: annotation is excluded from timings
    applyTimingBreakdown(&result)
    result.annotatedImage =
      drawsAnnotations
      ? drawYOLOSemanticSegmentation(ciImage: image, semanticMask: semanticMask?.maskImage) : nil
    if capturesOriginalImage {
      result.originalImage = UIImage(ciImage: image)
    }
    return result
  }

  func postProcessSemantic(_ logits: MLMultiArray) -> SemanticMask? {
    let shape = logits.shape.map { $0.intValue }
    let strides = logits.strides.map { $0.intValue }
    // In-graph-ArgMax exports emit a [1, H, W] class map directly; legacy exports emit 4D float logits
    let isClassMap = shape.count == 3 && shape[0] == 1
    guard isClassMap || (shape.count == 4 && shape[0] == 1) else {
      YOLOLog.error(
        "Invalid semantic output shape: expected class map [1, H, W] or logits [1, C, H, W] / [1, H, W, C], got \(logits.shape)"
      )
      return nil
    }

    let isNCHW = isClassMap || shape[1] <= shape[3] || shape[1] == labels.count
    let classCount = isClassMap ? max(labels.count, 2) : (isNCHW ? shape[1] : shape[3])
    let maskHeight = isClassMap ? shape[1] : (isNCHW ? shape[2] : shape[1])
    let maskWidth = isClassMap ? shape[2] : (isNCHW ? shape[3] : shape[2])
    guard classCount > 0, maskWidth > 0, maskHeight > 0 else { return nil }
    if labels.isEmpty {
      YOLOLog.warning("Semantic output axis inferred without labels from shape: \(logits.shape)")
    }

    let crop = inputMaskCropRect(
      maskWidth: maskWidth, maskHeight: maskHeight, inputSize: inputSize,
      modelInputSize: modelInputSize)
    let bounds = CGRect(x: 0, y: 0, width: maskWidth, height: maskHeight)
    let outputRect = (crop ?? bounds).intersection(bounds).integral
    let outputX = Int(outputRect.minX)
    let outputY = Int(outputRect.minY)
    let outputWidth = Int(outputRect.width)
    let outputHeight = Int(outputRect.height)
    guard outputWidth > 0, outputHeight > 0 else { return nil }

    let outCount = outputWidth * outputHeight
    var classMap = [Int32](repeating: 0, count: outCount)
    var pixels = Data(count: outCount * 4)
    let colors = semanticColors(classCount: classCount == 1 ? 2 : classCount)
    let classStride = isClassMap ? 0 : (isNCHW ? strides[1] : strides[3])
    let rowStride = isClassMap ? strides[1] : (isNCHW ? strides[2] : strides[1])
    let colStride = isClassMap ? strides[2] : (isNCHW ? strides[3] : strides[2])

    if isClassMap, colStride == 1, classCount <= 256 {
      // The NPU already did the argmax - gather, clamp, and paint the per-pixel class indices entirely through
      // vDSP/vImage. Full-resolution maps are ~1M pixels per frame, and Accelerate runs vectorized C, so this
      // stays fast even in -Onone debug builds where a scalar Swift sweep costs ~100 ms.
      var staged = [Float](repeating: 0, count: outCount)
      staged.withUnsafeMutableBufferPointer { dst in
        switch logits.dataType {
        case .int32:
          let p = logits.dataPointer.assumingMemoryBound(to: Int32.self)
          for y in 0..<outputHeight {
            vDSP_vflt32(
              p + (y + outputY) * rowStride + outputX, 1,
              dst.baseAddress! + y * outputWidth, 1, vDSP_Length(outputWidth))
          }
        default:
          let p = logits.dataPointer.assumingMemoryBound(to: Float.self)
          for y in 0..<outputHeight {
            (dst.baseAddress! + y * outputWidth)
              .update(from: p + (y + outputY) * rowStride + outputX, count: outputWidth)
          }
        }
        var low: Float = 0
        var high = Float(classCount - 1)
        vDSP_vclip(dst.baseAddress!, 1, &low, &high, dst.baseAddress!, 1, vDSP_Length(outCount))
        classMap.withUnsafeMutableBufferPointer { cm in
          vDSP_vfix32(dst.baseAddress!, 1, cm.baseAddress!, 1, vDSP_Length(outCount))
        }
        paintPixels(
          fromClampedIndices: dst.baseAddress!, colors: colors,
          outputWidth: outputWidth, outputHeight: outputHeight, pixels: &pixels)
      }
      return SemanticMask(
        classMap: classMap, width: outputWidth, height: outputHeight,
        maskImage: makeImage(fromRGBA: pixels, width: outputWidth, height: outputHeight))
    }
    if isClassMap {
      // Non-contiguous class-map rows (not produced by Core ML in practice): scalar fallback
      classMap.withUnsafeMutableBufferPointer { cm in
        switch logits.dataType {
        case .int32:
          let p = logits.dataPointer.assumingMemoryBound(to: Int32.self)
          for y in 0..<outputHeight {
            let srcRow = (y + outputY) * rowStride + outputX * colStride
            let outRow = y * outputWidth
            for x in 0..<outputWidth {
              cm[outRow + x] = Int32(min(max(Int(p[srcRow + x * colStride]), 0), classCount - 1))
            }
          }
        default:
          let p = logits.dataPointer.assumingMemoryBound(to: Float.self)
          for y in 0..<outputHeight {
            let srcRow = (y + outputY) * rowStride + outputX * colStride
            let outRow = y * outputWidth
            for x in 0..<outputWidth {
              cm[outRow + x] = Int32(min(max(Int(p[srcRow + x * colStride]), 0), classCount - 1))
            }
          }
        }
      }
      return finishSemanticMask(
        classMap: classMap, pixels: &pixels, colors: colors,
        outputWidth: outputWidth, outputHeight: outputHeight)
    }

    let pointer = logits.dataPointer.assumingMemoryBound(to: Float.self)
    let binaryThreshold = classCount == 1 ? singleChannelThreshold(pointer, count: logits.count) : 0

    // Phase 1 — argmax over classes into `classMap`, iterating class-major: for each class plane sweep the output
    // pixels, keeping a running best score/index. For NCHW (the YOLO export layout) each plane is contiguous, so
    // reads stay sequential — far cheaper than a per-pixel inner loop over classes, which reads H*W apart. Ties
    // keep the lowest class index (argmax semantics). Strides keep it correct for an NHWC layout too. Contiguous rows
    // update 8 pixels per step with SIMD: a scalar compare per pixel costs ~2.5 ms per 640x640 frame of 19 classes.
    // Row bands run on all cores, each sweeping every class over rows that fit its cache: 0.6-0.9 ms against 1.3-1.6.
    if classCount == 1 {
      for y in 0..<outputHeight {
        let srcRow = (y + outputY) * rowStride + outputX * colStride
        let outRow = y * outputWidth
        for x in 0..<outputWidth {
          classMap[outRow + x] = pointer[srcRow + x * colStride] > binaryThreshold ? 1 : 0 as Int32
        }
      }
    } else {
      var best = [Float](repeating: -.greatestFiniteMagnitude, count: outCount)
      let bands = min(outputHeight, 16)
      classMap.withUnsafeMutableBufferPointer { cm in
        best.withUnsafeMutableBufferPointer { bb in
          nonisolated(unsafe) let (cm, bb) = (cm, bb)
          DispatchQueue.concurrentPerform(iterations: bands) { band in
            let rows = (band * outputHeight / bands)..<((band + 1) * outputHeight / bands)
            for c in 0..<classCount {
              let classBase = c * classStride
              let classIndex = Int32(c)
              for y in rows {
                let src = pointer + classBase + (y + outputY) * rowStride + outputX * colStride
                let outRow = y * outputWidth
                var x = 0
                if colStride == 1 {
                  let best = UnsafeMutableRawPointer(bb.baseAddress! + outRow)
                  let index = UnsafeMutableRawPointer(cm.baseAddress! + outRow)
                  let lane = SIMD8<Int32>(repeating: classIndex)
                  while x + 8 <= outputWidth {
                    let offset = x * MemoryLayout<Float>.stride  // Float and Int32 are both 4 bytes
                    let score = UnsafeRawPointer(src + x).loadUnaligned(as: SIMD8<Float>.self)
                    let current = best.loadUnaligned(fromByteOffset: offset, as: SIMD8<Float>.self)
                    let better = score .> current
                    best.storeBytes(
                      of: current.replacing(with: score, where: better), toByteOffset: offset,
                      as: SIMD8<Float>.self)
                    index.storeBytes(
                      of: index.loadUnaligned(fromByteOffset: offset, as: SIMD8<Int32>.self)
                        .replacing(with: lane, where: better), toByteOffset: offset,
                      as: SIMD8<Int32>.self)
                    x += 8
                  }
                }
                for x in x..<outputWidth {
                  let score = src[x * colStride]
                  let oi = outRow + x
                  if score > bb[oi] {
                    bb[oi] = score
                    cm[oi] = classIndex
                  }
                }
              }
            }
          }
        }
      }
    }

    return finishSemanticMask(
      classMap: classMap, pixels: &pixels, colors: colors,
      outputWidth: outputWidth, outputHeight: outputHeight)
  }

  /// Paints the RGBA buffer from a resolved class map and packages the result.
  private func finishSemanticMask(
    classMap: [Int32], pixels: inout Data, colors: [UInt32],
    outputWidth: Int, outputHeight: Int
  ) -> SemanticMask {
    if colors.count <= 256 {
      var staged = [Float](repeating: 0, count: classMap.count)
      staged.withUnsafeMutableBufferPointer { dst in
        classMap.withUnsafeBufferPointer { cm in
          vDSP_vflt32(cm.baseAddress!, 1, dst.baseAddress!, 1, vDSP_Length(cm.count))
        }
        paintPixels(
          fromClampedIndices: dst.baseAddress!, colors: colors,
          outputWidth: outputWidth, outputHeight: outputHeight, pixels: &pixels)
      }
    } else {
      // vImage lookup tables are 8-bit; beyond 256 classes paint scalar so class indices keep their own colors
      pixels.withUnsafeMutableBytes { rawBuffer in
        let pixelBuffer = rawBuffer.bindMemory(to: UInt32.self)
        classMap.withUnsafeBufferPointer { cm in
          colors.withUnsafeBufferPointer { colorWords in
            for i in 0..<cm.count {
              pixelBuffer[i] = colorWords[Int(cm[i])]
            }
          }
        }
      }
    }

    return SemanticMask(
      classMap: classMap,
      width: outputWidth,
      height: outputHeight,
      maskImage: makeImage(fromRGBA: pixels, width: outputWidth, height: outputHeight))
  }

  private func singleChannelThreshold(_ pointer: UnsafeMutablePointer<Float>, count: Int) -> Float {
    var minValue = Float.greatestFiniteMagnitude
    var maxValue = -Float.greatestFiniteMagnitude
    for index in 0..<count {
      let value = pointer[index]
      minValue = min(minValue, value)
      maxValue = max(maxValue, value)
    }
    return minValue >= 0 && maxValue <= 1 ? 0.5 : 0
  }

  /// Opaque RGBA pixels per class, built once per model.
  private func semanticColors(classCount: Int) -> [UInt32] {
    if let colorCache, colorCache.classCount == classCount {
      return colorCache.colors
    }

    let classColors = (0..<classCount).map { classColor($0, colors: colors).rgba }
    colorCache = (classCount, classColors)
    return classColors
  }

  /// Maps clamped float class indices to RGBA through vImage lookup tables - vectorized C, so debug builds
  /// pay no Swift -Onone penalty on the ~1M-pixel sweep.
  private func paintPixels(
    fromClampedIndices indices: UnsafeMutablePointer<Float>,
    colors: [UInt32],
    outputWidth: Int, outputHeight: Int, pixels: inout Data
  ) {
    var rTable = [UInt8](repeating: 0, count: 256)
    var gTable = [UInt8](repeating: 0, count: 256)
    var bTable = [UInt8](repeating: 0, count: 256)
    for i in 0..<256 {
      let color = colors[i % colors.count]
      rTable[i] = UInt8(truncatingIfNeeded: color)
      gTable[i] = UInt8(truncatingIfNeeded: color >> 8)
      bTable[i] = UInt8(truncatingIfNeeded: color >> 16)
    }

    let count = outputWidth * outputHeight
    let height = vImagePixelCount(outputHeight)
    let width = vImagePixelCount(outputWidth)
    let planes = UnsafeMutablePointer<UInt8>.allocate(capacity: count * 4)
    defer { planes.deallocate() }

    var srcF = vImage_Buffer(
      data: indices, height: height, width: width,
      rowBytes: outputWidth * MemoryLayout<Float>.stride)
    var index8 = vImage_Buffer(data: planes, height: height, width: width, rowBytes: outputWidth)
    vImageConvert_PlanarFtoPlanar8(&srcF, &index8, 255, 0, vImage_Flags(kvImageNoFlags))

    var red = vImage_Buffer(
      data: planes + count, height: height, width: width, rowBytes: outputWidth)
    var green = vImage_Buffer(
      data: planes + count * 2, height: height, width: width, rowBytes: outputWidth)
    var blue = vImage_Buffer(
      data: planes + count * 3, height: height, width: width, rowBytes: outputWidth)
    vImageTableLookUp_Planar8(&index8, &red, &rTable, vImage_Flags(kvImageNoFlags))
    vImageTableLookUp_Planar8(&index8, &green, &gTable, vImage_Flags(kvImageNoFlags))
    vImageTableLookUp_Planar8(&index8, &blue, &bTable, vImage_Flags(kvImageNoFlags))
    // Reuse the index plane as the alpha plane: every pixel fully opaque
    memset(planes, 0xFF, count)

    pixels.withUnsafeMutableBytes { rawBuffer in
      var rgba = vImage_Buffer(
        data: rawBuffer.baseAddress, height: height, width: width, rowBytes: outputWidth * 4)
      // The four source planes land in bytes 0-3 in argument order (the A,R,G,B parameter names are nominal),
      // so (red, green, blue, alpha) produces the RGBA byte order makeImage expects. Verified by
      // testClassMapMaskImagePixelColors.
      vImageConvert_Planar8toARGB8888(
        &red, &green, &blue, &index8, &rgba, vImage_Flags(kvImageNoFlags))
    }
  }

  private func makeImage(fromRGBA pixels: Data, width: Int, height: Int) -> CGImage? {
    makeRGBAImage(from: pixels, width: width, height: height)
  }
}

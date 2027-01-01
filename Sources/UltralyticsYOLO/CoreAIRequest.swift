// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO SDK, providing the Apple Core AI (`.aimodel`) inference backend.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  Core ML remains the default. Core AI is an opt-in for iOS 27 and later devices, selected by passing an `.aimodel`
//  path or an `.aimodel.zip` URL; it is not available on earlier iOS versions or in the iOS Simulator. A Core AI model
//  has no Vision integration, so this backend letterboxes the image itself and hands the raw output tensors to the same
//  task decoders the Core ML path uses.

import Accelerate
import CoreImage
import CoreML
import QuartzCore
import Vision

#if canImport(CoreAI) && arch(arm64)
  import CoreAI
#endif

/// Vision-shaped carrier for a Core AI model, so every task predictor drives both backends through one `VNRequest`
/// and reads the outputs through `BasePredictor.featureArrays`.
final class CoreAIRequest: VNRequest, @unchecked Sendable {
  /// Output tensors of the last inference as Float32 copies, in the model's declared output order.
  var outputs: [MLMultiArray] = []

  /// Runs the model on an RGB CHW tensor normalized to 0-1.
  let infer: (UnsafeBufferPointer<Float>) throws -> [MLMultiArray]

  /// BGRA model input and its R, G, B, A float planes, reused across frames: allocating the planes per frame costs up
  /// to 0.4 ms in page faults at 640x640.
  let pixelBuffer: CVPixelBuffer
  var floats: [Float]

  init(
    width: Int, height: Int, infer: @escaping (UnsafeBufferPointer<Float>) throws -> [MLMultiArray]
  ) throws {
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(
      nil, width, height, kCVPixelFormatType_32BGRA,
      [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
    guard let buffer else {
      throw PredictorError.invalidCoreAIModel("cannot allocate the input buffer")
    }
    self.pixelBuffer = buffer
    self.floats = [Float](repeating: 0, count: width * height * 4)
    self.infer = infer
    super.init(completionHandler: nil)
  }
}

extension BasePredictor {
  /// Whether this build and OS can run Core AI (`.aimodel`) models: iOS 27 or visionOS 27 and later on a device.
  public static var isCoreAIAvailable: Bool {
    #if canImport(CoreAI) && arch(arm64)
      if #available(iOS 27.0, visionOS 27.0, *) { return true }
    #endif
    return false
  }

  /// Reads the Ultralytics export metadata of an `.aimodel`. It is plain JSON holding the same keys and string values
  /// as a Core ML model's creator-defined metadata, so no Core AI import is needed.
  static func coreAIMetadata(at url: URL) throws -> [String: String] {
    let data = try Data(contentsOf: url.appendingPathComponent("metadata.json"))
    let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
    return json?["creatorDefinedMetadata"] as? [String: String] ?? [:]
  }

  /// Loads a Core AI model and installs it as this predictor's request.
  func loadCoreAIModel(at url: URL, useGpu: Bool, functionName: String?) throws {
    #if canImport(CoreAI) && arch(arm64)
      if #available(iOS 27.0, visionOS 27.0, *) {
        let metadata = try Self.coreAIMetadata(at: url)
        labels = Self.parseLabels(from: metadata)
        colors = Self.parseColors(from: metadata)
        let request = try CoreAIRequest.load(
          url: url, useGpu: useGpu, functionName: functionName ?? "main")
        modelInputSize = (
          CVPixelBufferGetWidth(request.pixelBuffer), CVPixelBufferGetHeight(request.pixelBuffer)
        )
        visionRequest = request
        return
      }
    #endif
    throw PredictorError.coreAIUnavailable
  }

  /// Letterboxes (or center-crops for classification, stretches for depth) the image into the model input and
  /// runs the model on it as RGB CHW 0-1, with the same geometry as Vision's matching crop-and-scale option.
  func coreAIOutputs(from image: CIImage, for request: CoreAIRequest) throws -> [MLMultiArray] {
    let width = modelInputSize.width
    let height = modelInputSize.height
    let extent = image.extent
    guard
      var (gain, padX, padY) = letterboxTransform(
        inputSize: extent.size, modelInputSize: modelInputSize)
    else { throw PredictorError.invalidCoreAIModel("empty image") }
    if imageCropAndScaleOption == .centerCrop {
      gain = max(CGFloat(height) / extent.height, CGFloat(width) / extent.width)
      padX = (CGFloat(width) - extent.width * gain) / 2
      padY = (CGFloat(height) - extent.height * gain) / 2
    }
    var gainY = gain
    if imageCropAndScaleOption == .scaleFill {
      (gain, gainY, padX, padY) = (
        CGFloat(width) / extent.width, CGFloat(height) / extent.height, 0, 0
      )
    }

    let bounds = CGRect(x: 0, y: 0, width: width, height: height)
    // The camera delivers BGRA frames already scaled to the model input, so letterboxing or cropping one is a row
    // copy that skips Core Image's GPU round trip. Camera frames are opaque, so the copy ignores alpha.
    let frame = image.pixelBuffer.flatMap {
      gain == 1 && gainY == 1 && CVPixelBufferGetPixelFormatType($0) == kCVPixelFormatType_32BGRA
        ? $0 : nil
    }
    if frame == nil {
      // Core Image is bottom-left origin while `padY` is measured from the top row of the model input.
      let scaled = image.transformed(
        by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY)
          .concatenating(CGAffineTransform(scaleX: gain, y: gainY))
          .concatenating(
            CGAffineTransform(
              translationX: padX, y: CGFloat(height) - padY - extent.height * gainY)))
      // Ultralytics LetterBox padding
      let gray = CIColor(red: 114.0 / 255, green: 114.0 / 255, blue: 114.0 / 255)
      Self.ciContext.render(
        scaled.composited(over: CIImage(color: gray)), to: request.pixelBuffer, bounds: bounds,
        colorSpace: CGColorSpaceCreateDeviceRGB())
    }

    CVPixelBufferLockBaseAddress(request.pixelBuffer, [])
    defer { CVPixelBufferUnlockBaseAddress(request.pixelBuffer, []) }
    let rowBytes = CVPixelBufferGetBytesPerRow(request.pixelBuffer)
    let base = CVPixelBufferGetBaseAddress(request.pixelBuffer)!
    if let frame {
      let placed = extent.offsetBy(dx: padX - extent.minX, dy: padY - extent.minY)
      let target = placed.intersection(bounds).integral
      if target != bounds { memset(base, 114, rowBytes * height) }  // Ultralytics LetterBox padding
      CVPixelBufferLockBaseAddress(frame, .readOnly)
      defer { CVPixelBufferUnlockBaseAddress(frame, .readOnly) }
      let frameRowBytes = CVPixelBufferGetBytesPerRow(frame)
      var src = vImage_Buffer(
        data: CVPixelBufferGetBaseAddress(frame)!
          + Int(target.minY - placed.minY) * frameRowBytes + Int(target.minX - placed.minX) * 4,
        height: vImagePixelCount(target.height), width: vImagePixelCount(target.width),
        rowBytes: frameRowBytes)
      var dst = vImage_Buffer(
        data: base + Int(target.minY) * rowBytes + Int(target.minX) * 4,
        height: vImagePixelCount(target.height), width: vImagePixelCount(target.width),
        rowBytes: rowBytes)
      vImageCopyBuffer(&src, &dst, 4, vImage_Flags(kvImageNoFlags))
    }

    var source = vImage_Buffer(
      data: base, height: vImagePixelCount(height), width: vImagePixelCount(width),
      rowBytes: rowBytes)
    let count = width * height
    return try request.floats.withUnsafeMutableBufferPointer { floats in
      func plane(_ index: Int) -> vImage_Buffer {
        vImage_Buffer(
          data: floats.baseAddress! + index * count, height: vImagePixelCount(height),
          width: vImagePixelCount(width), rowBytes: width * MemoryLayout<Float>.stride)
      }
      // The interleaved order in memory is B, G, R, A, written to planes 2, 1, 0 and 3 for an RGB CHW tensor.
      var (blue, green, red, alpha) = (plane(2), plane(1), plane(0), plane(3))
      var maxFloat: [Float] = [1, 1, 1, 1]
      var minFloat: [Float] = [0, 0, 0, 0]
      vImageConvert_ARGB8888toPlanarF(
        &source, &blue, &green, &red, &alpha, &maxFloat, &minFloat, vImage_Flags(kvImageNoFlags))
      tPreEnd = CACurrentMediaTime()
      return try request.infer(UnsafeBufferPointer(rebasing: floats[..<(count * 3)]))
    }
  }
}

#if canImport(CoreAI) && arch(arm64)
  @available(iOS 27.0, visionOS 27.0, *)
  extension CoreAIRequest {
    /// Loads and specializes an `.aimodel`. `useGpu` keeps its SDK meaning of hardware acceleration: when true Core AI
    /// prefers the Neural Engine, with the GPU and CPU still allowed, and when false inference is pinned to the CPU.
    /// The default options leave the choice to Core AI, which picks the GPU on a Mac at 2-4x the inference time.
    static func load(url: URL, useGpu: Bool, functionName: String) throws -> CoreAIRequest {
      let options =
        useGpu ? SpecializationOptions(preferredComputeUnitKind: .neuralEngine) : .cpuOnly
      let function = try blocking {
        do {
          return try await AIModel(contentsOf: url, options: options).loadFunction(
            named: functionName)
        } catch {
          // On iOS 27.0 a stale specialization cache entry (the asset was replaced under the same path, or the app was
          // reinstalled) fails the load with `nilError` instead of being rebuilt, so evict it and specialize again.
          try? AIModelCache.default.deleteEntries(for: url)
          return try await AIModel(contentsOf: url, options: options).loadFunction(
            named: functionName)
        }
      }
      guard let function, let inputName = function.descriptor.inputNames.first,
        case .ndArray(let input)? = function.descriptor.inputDescriptor(of: inputName),
        input.shape.count == 4
      else {
        throw PredictorError.invalidCoreAIModel(
          "expected one BCHW tensor input in function '\(functionName)'")
      }
      let shape = input.shape
      let isHalf = input.scalarType == .float16
      let outputNames = function.descriptor.outputNames
      // Allocated once and refilled in bulk: `NDArray(scalars:)` copies element by element, which costs far more than
      // the model itself at 640x640.
      let tensor = InputTensor(NDArray(shape: shape, scalarType: input.scalarType))

      return try CoreAIRequest(width: shape[3], height: shape[2]) { floats in
        tensor.fill(from: floats, isHalf: isHalf)
        let array = tensor.array
        return try blocking {
          var outputs = try await function.run(inputs: [inputName: array])
          return try outputNames.map { name in
            guard let array = outputs.remove(name)?.ndArray else {
              throw PredictorError.invalidCoreAIModel("missing output '\(name)'")
            }
            return try multiArray(from: array)
          }
        }
      }
    }

    /// The reused model input. Predictors run one inference at a time, so the tensor is never written concurrently.
    private final class InputTensor: @unchecked Sendable {
      var array: NDArray
      init(_ array: NDArray) { self.array = array }

      func fill(from floats: UnsafeBufferPointer<Float>, isHalf: Bool) {
        let count = floats.count
        if isHalf {
          Self.write(Float16.self, to: &array) { destination in
            var src = vImage_Buffer(
              data: UnsafeMutableRawPointer(mutating: floats.baseAddress!), height: 1,
              width: vImagePixelCount(count), rowBytes: count * MemoryLayout<Float>.stride)
            var dst = vImage_Buffer(
              data: destination, height: 1, width: vImagePixelCount(count),
              rowBytes: count * MemoryLayout<Float16>.stride)
            vImageConvert_PlanarFtoPlanar16F(&src, &dst, vImage_Flags(kvImageNoFlags))
          }
        } else {
          Self.write(Float.self, to: &array) { $0.update(from: floats.baseAddress!, count: count) }
        }
      }

      /// The tensor's mutable view is lifetime-bound, so it is reached through an `inout` tensor.
      private static func write<T: BitwiseCopyable>(
        _ type: T.Type, to array: inout NDArray, _ body: (UnsafeMutablePointer<T>) -> Void
      ) {
        array.mutableView(as: type).withUnsafeMutablePointer { pointer, _, _ in body(pointer) }
      }
    }

    /// Copies a Core AI output into the Float32 `MLMultiArray` layout the task decoders read.
    private static func multiArray(from array: NDArray) throws -> MLMultiArray {
      let result = try MLMultiArray(
        shape: array.shape.map { NSNumber(value: $0) }, dataType: .float32)
      let count = result.count
      let destination = result.dataPointer.bindMemory(to: Float.self, capacity: count)
      func copy<T: BitwiseCopyable>(_ type: T.Type, _ body: (UnsafeBufferPointer<T>) -> Void) throws
      {
        guard let elements = array.view(as: type).contiguousElements, elements.count == count else {
          throw PredictorError.invalidCoreAIModel("non-contiguous output")
        }
        elements.withUnsafeBufferPointer(body)
      }
      switch array.scalarType {
      case .float32:
        try copy(Float.self) { destination.update(from: $0.baseAddress!, count: count) }
      case .float16:
        try copy(Float16.self) { source in
          var src = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: source.baseAddress!), height: 1,
            width: vImagePixelCount(count), rowBytes: count * MemoryLayout<Float16>.stride)
          var dst = vImage_Buffer(
            data: destination, height: 1, width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride)
          vImageConvert_Planar16FtoPlanarF(&src, &dst, vImage_Flags(kvImageNoFlags))
        }
      default:
        throw PredictorError.invalidCoreAIModel("unsupported output type \(array.scalarType)")
      }
      return result
    }

    /// Runs an async Core AI call to completion. Predictors are synchronous and run off the main actor.
    private static func blocking<T>(_ operation: @escaping () async throws -> T) throws -> T {
      let result = ResultBox<T>()
      let semaphore = DispatchSemaphore(value: 0)
      Task.detached(priority: .userInitiated) {
        do { result.value = .success(try await operation()) } catch {
          result.value = .failure(error)
        }
        semaphore.signal()
      }
      semaphore.wait()
      return try result.value!.get()
    }

    private final class ResultBox<T>: @unchecked Sendable {
      var value: Result<T, Error>?
    }
  }
#endif

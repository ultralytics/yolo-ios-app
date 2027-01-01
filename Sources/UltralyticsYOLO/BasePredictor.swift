// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO SDK, providing the base infrastructure for model prediction.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  BasePredictor is the foundation for all task-specific predictors. It loads Core ML and Core AI (`.aimodel`, iOS 27+)
//  models asynchronously on a background thread, extracts class labels, measures inference timing, and exposes
//  confidence and IoU thresholds.
//  Task-specific subclasses (detection, segmentation, semantic segmentation, classification, pose, OBB) override the
//  prediction methods to handle their own output formats.

import CoreImage
import Foundation
import UIKit
import Vision

/// Default NMS IoU threshold, matching Ultralytics predict.
let defaultIouThreshold = 0.5

/// Base class for all YOLO model predictors, handling common model loading and inference logic.
///
/// Manages Core ML model loading, initialization, and shared inference operations. Specialized subclasses (detection,
/// segmentation, classification, pose, OBB) override the prediction methods to handle task-specific processing.
///
/// - Note: Marked `@unchecked Sendable` to support concurrent use across threads.
/// - Important: Subclasses must override `processObservations` and `predictOnImage`.
public class BasePredictor: Predictor, @unchecked Sendable {
  /// Flag indicating if the model has been successfully loaded and is ready for inference.
  private(set) var isModelLoaded: Bool = false

  /// The Vision Core ML model used for inference operations.
  var detector: VNCoreMLModel?

  /// The request that runs the model: a `VNCoreMLRequest` for Core ML, a `CoreAIRequest` for Core AI.
  var visionRequest: VNRequest?

  /// The image of the current Core AI prediction, which is preprocessed without Vision. Released once consumed so a
  /// camera frame's pixel buffer returns to the capture pool.
  private var currentImage: CIImage?

  /// Vision preprocessing mode for this predictor. Localization tasks use Ultralytics LetterBox-style aspect-fit
  /// preprocessing; classification overrides this to center crop.
  var imageCropAndScaleOption: VNImageCropAndScaleOption { .scaleFit }

  /// The class labels used by the model for categorizing detections.
  public var labels = [String]()

  /// Class colors from the model's optional `colors` metadata, resolved at load (empty when absent).
  var colors = [ClassColor]()

  /// Whether camera predictions should include a copy of the original input image in `YOLOResult`.
  public var capturesOriginalImage = false

  /// Whether realtime (camera) segmentation predictions should materialize per-instance masks
  /// (`YOLOResult.masks.masks`) in addition to the combined display mask. Off by default to avoid the per-frame cost
  /// when only the on-screen overlay is needed; consumers (e.g. the Flutter plugin) enable it when a live stream
  /// explicitly requests individual masks.
  public var capturesInstanceMasks = false

  /// The original camera image captured for the current prediction when `capturesOriginalImage` is enabled.
  var currentOriginalImage: UIImage?

  /// Whether the model requires NMS post-processing (false for YOLO26 nms-free models).
  public private(set) var requiresNMS: Bool = true

  /// The current listener to receive prediction results.
  weak var currentOnResultsListener: ResultsListener?

  /// The current listener to receive inference timing information.
  weak var currentOnInferenceTimeListener: InferenceTimeListener?

  /// The size of the input image or camera frame.
  var inputSize: CGSize = CGSize(width: 640, height: 640)

  /// The required input dimensions for the model (width and height in pixels).
  var modelInputSize: (width: Int, height: Int) = (0, 0)

  /// Timestamp for the start of inference (used for performance measurement).
  var t0 = 0.0  // inference start

  /// Duration of a single inference operation.
  var t1 = 0.0  // inference dt
  var tPreEnd = 0.0  // timestamp when Core AI preprocessing finished
  var tInferEnd = 0.0  // timestamp when the request returned (postprocessing starts)

  /// Smoothed inference duration (averaged over recent operations).
  var t2 = 0.0  // inference dt smoothed
  var t2Infer = 0.0  // inference-stage dt smoothed (camera path)
  var t2Post = 0.0  // postprocess-stage dt smoothed (camera path)

  /// Timestamp for FPS calculation start (used for performance measurement).
  var t3 = CACurrentMediaTime()  // FPS start

  /// Smoothed frames per second measurement (averaged over recent frames).
  var t4 = 1.0  // FPS dt smoothed (non-zero to avoid infinity on first frame)

  /// EMA weight for new samples in smoothed inference/FPS measurements.
  private static let emaAlpha = 0.05

  /// Maximum plausible per-frame delta (seconds); outliers above this are ignored.
  private static let maxValidDt = 10.0

  /// Flag indicating whether the predictor is currently processing an update.
  public var isUpdating: Bool = false

  /// Required initializer for the factory pattern used by `create`. Subclasses may override to add initialization.
  required init() {
    // Intentionally left empty
  }

  /// Releases the Vision request on deinit so its completion handler can no longer retain `self`.
  deinit {
    visionRequest = nil
  }

  /// Returns a non-empty label for a class index, falling back to `"class <index>"` when metadata is missing/sparse.
  public func labelName(for index: Int) -> String {
    guard index >= 0, index < labels.count else { return "class \(index)" }
    let label = labels[index].trimmingCharacters(in: .whitespacesAndNewlines)
    return label.isEmpty ? "class \(index)" : label
  }

  /// Parses class labels from Core ML creator-defined metadata.
  ///
  /// Supports comma-separated `classes` metadata and dictionary/list-style `names` metadata. Sparse keyed `names`
  /// preserve their numeric indexes by filling missing slots with empty strings so `labelName(for:)` can fall back
  /// deterministically.
  public static func parseLabels(from userDefined: [String: String]) -> [String] {
    if let labelsData = userDefined["classes"] {
      return
        labelsData
        .components(separatedBy: ",")
        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
    }

    if let labelsData = userDefined["names"] {
      let cleanedInput =
        labelsData
        .replacingOccurrences(of: "{", with: "")
        .replacingOccurrences(of: "}", with: "")
        .replacingOccurrences(of: "[", with: "")
        .replacingOccurrences(of: "]", with: "")

      let parsedPairs = cleanedInput.components(separatedBy: ",").compactMap {
        pair -> (Int?, String)? in
        let components = pair.split(
          separator: ":",
          maxSplits: 1,
          omittingEmptySubsequences: false)
        if components.count >= 2 {
          let keyText = String(components[0])
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "'", with: "")
            .replacingOccurrences(of: "\"", with: "")
          let value = String(components[1])
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "'", with: "")
            .replacingOccurrences(of: "\"", with: "")
          return (Int(keyText), value)
        }

        let value = String(pair)
          .trimmingCharacters(in: .whitespacesAndNewlines)
          .replacingOccurrences(of: "'", with: "")
          .replacingOccurrences(of: "\"", with: "")
        return value.isEmpty ? nil : (nil, value)
      }

      let keyedLabels = parsedPairs.compactMap { key, value -> (Int, String)? in
        guard let key else { return nil }
        return (key, value)
      }
      if !keyedLabels.isEmpty {
        let maxKey = keyedLabels.map(\.0).max() ?? -1
        var labels = Array(repeating: "", count: maxKey + 1)
        for (key, value) in keyedLabels where key >= 0 {
          labels[key] = value
        }
        return labels
      }

      return parsedPairs.map { $0.1 }
    }

    return []
  }

  /// Parses optional `colors` metadata (a Python list repr like `"['#042aff', '#ff0000']"`), indexed by class id. Any
  /// malformed entry voids the whole list, so colors never shift or apply partially.
  static func parseColors(from userDefined: [String: String]) -> [ClassColor] {
    guard let list = userDefined["colors"] else { return [] }
    var colors = [ClassColor]()
    for entry in list.split(separator: ",") {
      let hex = entry.trimmingCharacters(in: CharacterSet(charactersIn: "[]'\" "))
      guard hex.count == 7, hex.first == "#", hex.dropFirst().allSatisfy(\.isHexDigit),
        let rgb = Int(hex.dropFirst(), radix: 16)
      else { return [] }
      colors.append(ClassColor(UIColor(rgb: rgb)))
    }
    return colors
  }

  /// Dispatches `create` to the concrete predictor type for the given task, centralizing the task → predictor mapping.
  public static func create(
    for task: YOLOTask,
    modelURL: URL,
    isRealTime: Bool = false,
    useGpu: Bool = true,
    numItemsThreshold: Int = 30,
    functionName: String? = nil,
    completion: @escaping @Sendable (Result<BasePredictor, Error>) -> Void
  ) {
    switch task {
    case .classify:
      Classifier.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    case .segment:
      Segmenter.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    case .semantic:
      SemanticSegmenter.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    case .depth:
      DepthEstimator.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    case .pose:
      PoseEstimator.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    case .obb:
      ObbDetector.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    case .detect:
      ObjectDetector.create(
        unwrappedModelURL: modelURL, isRealTime: isRealTime, useGpu: useGpu,
        numItemsThreshold: numItemsThreshold, functionName: functionName, completion: completion)
    }
  }

  /// Asynchronously creates and initializes a predictor with the specified model.
  ///
  /// Loads the Core ML or Core AI (`.aimodel`, iOS 27+) model on a background thread, then invokes the completion
  /// handler on the main thread with the initialized predictor or an error.
  ///
  /// - Parameters:
  ///   - unwrappedModelURL: The URL of the model to load.
  ///   - isRealTime: Pass `true` when the predictor will be driven by a camera feed.
  ///   - functionName: Function of a multifunction model to load. `nil` loads the default function (`main` for Core
  ///     AI). Core ML models need iOS 18+ to select one.
  ///   - completion: Callback that receives the initialized predictor or an error.
  public static func create(
    unwrappedModelURL: URL,
    isRealTime: Bool = false,
    useGpu: Bool = true,
    numItemsThreshold: Int = 30,
    functionName: String? = nil,
    completion: @escaping @Sendable (Result<BasePredictor, Error>) -> Void
  ) {
    // Create an instance (synchronously, cheap)
    let predictor = Self.init()
    predictor.numItemsThreshold = numItemsThreshold

    // Kick off the expensive loading on a background thread
    DispatchQueue.global(qos: .userInitiated).async {
      do {
        let ext = unwrappedModelURL.pathExtension.lowercased()
        if ext == "aimodel" {
          try predictor.loadCoreAIModel(
            at: unwrappedModelURL, useGpu: useGpu, functionName: functionName)
          predictor.isModelLoaded = true
          DispatchQueue.main.async { completion(.success(predictor)) }
          return
        }

        // (1) Load the MLModel
        let isCompiled = (ext == "mlmodelc")
        let config = MLModelConfiguration()
        // `useGpu` selects hardware-accelerated inference, NOT the GPU specifically. When true (default), Core ML runs
        // on the Apple Neural Engine + CPU on iOS 16+ and the GPU is deliberately excluded: in a real-time camera app
        // the GPU is busy compositing the preview/overlays, so scheduling conv/decode there (`.all`) risks contention
        // and frame-time jitter. On iOS 13-15, which lack `.cpuAndNeuralEngine`, it falls back to `.all`. When false,
        // inference is pinned to CPU only (most compatible; no ANE/GPU). This mirrors the Flutter plugin's public
        // `useGpu` option, so the name is kept for cross-API consistency.
        if useGpu {
          if #available(iOS 16.0, *) {
            config.computeUnits = .cpuAndNeuralEngine
          } else {
            config.computeUnits = .all
          }
        } else {
          config.computeUnits = .cpuOnly
        }
        if let functionName {
          guard #available(iOS 18.0, visionOS 2.0, *) else {
            throw PredictorError.functionNameUnavailable
          }
          config.functionName = functionName
        }

        let mlModel: MLModel
        if isCompiled {
          mlModel = try MLModel(contentsOf: unwrappedModelURL, configuration: config)
        } else {
          let compiledUrl = try MLModel.compileModel(at: unwrappedModelURL)
          mlModel = try MLModel(contentsOf: compiledUrl, configuration: config)
        }

        let userDefined =
          mlModel.modelDescription
          .metadata[MLModelMetadataKey.creatorDefinedKey] as? [String: String]

        // (2) Extract class labels and colors
        predictor.labels = userDefined.map(Self.parseLabels(from:)) ?? []
        predictor.colors = userDefined.map(Self.parseColors(from:)) ?? []

        // Detect NMS-free models (YOLO26 support)
        if let nmsValue = userDefined?["nms"] {
          predictor.requiresNMS = (nmsValue.lowercased() != "false")
        } else if Self.hasNMSFreeDetectionOutput(in: mlModel) {
          predictor.requiresNMS = false
        }

        // (3) Store model input size
        predictor.modelInputSize = predictor.getModelInputSize(for: mlModel)

        // (4) Create VNCoreMLModel, VNCoreMLRequest, etc.
        let coreMLModel = try VNCoreMLModel(for: mlModel)
        let iou = predictor.requiresNMS ? predictor.iouThreshold : 1.0
        coreMLModel.featureProvider = ThresholdProvider(
          iouThreshold: iou, confidenceThreshold: predictor.confidenceThreshold)
        predictor.detector = coreMLModel
        predictor.visionRequest = {
          let request = VNCoreMLRequest(model: coreMLModel)
          request.imageCropAndScaleOption = predictor.imageCropAndScaleOption
          return request
        }()

        // Once done, mark it loaded
        predictor.isModelLoaded = true

        // Finally, call the completion on the main thread
        DispatchQueue.main.async {
          completion(.success(predictor))
        }
      } catch {
        // If anything goes wrong, call completion with the error
        DispatchQueue.main.async {
          completion(.failure(error))
        }
      }
    }
  }

  /// Runs inference on a camera frame buffer and delivers results via callbacks.
  ///
  /// Called repeatedly with frames from a camera feed; runs the Vision request and notifies listeners with the
  /// detection results and performance metrics.
  ///
  /// - Parameters:
  ///   - sampleBuffer: The camera frame buffer to process.
  ///   - onResultsListener: Optional listener to receive prediction results.
  ///   - onInferenceTime: Optional listener to receive performance metrics.
  public func predict(
    sampleBuffer: CMSampleBuffer, onResultsListener: ResultsListener?,
    onInferenceTime: InferenceTimeListener?
  ) {
    guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    predict(
      pixelBuffer: pixelBuffer, onResultsListener: onResultsListener,
      onInferenceTime: onInferenceTime)
  }

  /// Runs real-time inference on a pixel buffer without 2D annotation rendering and delivers results via callbacks.
  public func predict(
    pixelBuffer: CVPixelBuffer, onResultsListener: ResultsListener?,
    onInferenceTime: InferenceTimeListener?
  ) {
    currentOnResultsListener = onResultsListener
    currentOnInferenceTimeListener = onInferenceTime
    currentOriginalImage = capturesOriginalImage ? makeUIImage(from: pixelBuffer) : nil
    guard let request = visionRequest else {
      isUpdating = false
      return
    }
    let handler = makeRequestHandler(for: pixelBuffer)
    guard perform(request, with: handler, errorMessage: "Vision request failed") else {
      isUpdating = false
      return
    }
    processObservations(for: request, nil)
  }

  /// Shared rendering context. `CIContext` is expensive to build (it compiles Metal pipelines and allocates GPU
  /// resources), so it must never be created per frame — original-image capture runs on every camera frame.
  static let ciContext = CIContext()

  private func makeUIImage(from pixelBuffer: CVPixelBuffer) -> UIImage? {
    let image = CIImage(cvPixelBuffer: pixelBuffer)
    guard let cgImage = Self.ciContext.createCGImage(image, from: image.extent) else { return nil }
    return UIImage(cgImage: cgImage)
  }

  func makeRequestHandler(for image: CIImage) -> VNImageRequestHandler {
    if visionRequest is CoreAIRequest { currentImage = image }
    inputSize = image.extent.size
    t0 = CACurrentMediaTime()
    return VNImageRequestHandler(ciImage: image, options: [:])
  }

  func makeRequestHandler(for pixelBuffer: CVPixelBuffer) -> VNImageRequestHandler {
    if visionRequest is CoreAIRequest { currentImage = CIImage(cvPixelBuffer: pixelBuffer) }
    inputSize = CGSize(
      width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
    t0 = CACurrentMediaTime()
    return VNImageRequestHandler(
      cvPixelBuffer: pixelBuffer, orientation: cameraFrameOrientation, options: [:])
  }

  /// The camera output is already configured into the app's inference orientation.
  var cameraFrameOrientation: CGImagePropertyOrientation { .up }

  func perform(_ request: VNRequest, with handler: VNImageRequestHandler, errorMessage: String)
    -> Bool
  {
    do {
      if let request = request as? CoreAIRequest, let image = currentImage {
        currentImage = nil
        request.outputs = try coreAIOutputs(from: image, for: request)
      } else {
        try handler.perform([request])
      }
      return true
    } catch {
      YOLOLog.error("\(errorMessage): \(error)")
      return false
    }
  }

  /// The raw output tensors of a completed request, in declared order, for either backend.
  func featureArrays(_ request: VNRequest) -> [MLMultiArray] {
    if let request = request as? CoreAIRequest { return request.outputs }
    return (request.results as? [VNCoreMLFeatureValueObservation])?
      .compactMap { $0.featureValue.multiArrayValue } ?? []
  }

  @discardableResult
  func finishTiming(notify: Bool = true) -> Double {
    updateTime(notify: notify)
    return self.t1
  }

  /// Marks the end of inference (start of postprocessing). Call immediately when the Vision request completes.
  func markInferenceEnd() {
    tInferEnd = CACurrentMediaTime()
  }

  /// Per-stage timing in milliseconds: (pre, inference, post). Vision fuses input scaling into the Core ML request,
  /// so there `pre` is folded into `inference` and reported as zero. Core AI preprocessing is reported separately by
  /// `predictOnImage`; the smoothed camera path folds it into `inference` as well. Call after
  /// `finishTiming`/`updateTime`.
  func timingBreakdownMs() -> (pre: Double, inference: Double, post: Double) {
    guard tInferEnd > t0 else { return (0, t1 * 1000, 0) }
    let inferStart = max(t0, tPreEnd)
    return ((inferStart - t0) * 1000, (tInferEnd - inferStart) * 1000, (t0 + t1 - tInferEnd) * 1000)
  }

  /// Applies the current timing breakdown to a result. Pass `smoothed: true` on the camera path so the
  /// per-stage values use the same EMA as the result's `speed` (raw per-frame values for single-image predicts).
  func applyTimingBreakdown(_ result: inout YOLOResult, smoothed: Bool = false) {
    if smoothed, t2Infer > 0 {
      result.preMs = 0
      result.inferenceMs = t2Infer * 1000
      result.postMs = t2Post * 1000
      return
    }
    let timing = timingBreakdownMs()
    result.preMs = timing.pre
    result.inferenceMs = timing.inference
    result.postMs = timing.post
  }

  /// The confidence threshold for filtering detection results (default: 0.25).
  ///
  /// Only detections with confidence scores above this threshold will be included in results.
  public internal(set) var confidenceThreshold = 0.25

  /// Sets the confidence threshold for filtering results.
  ///
  /// - Parameter confidence: The new confidence threshold value (0.0 to 1.0).
  public func setConfidenceThreshold(confidence: Double) {
    confidenceThreshold = confidence
    let iou = requiresNMS ? iouThreshold : 1.0
    detector?.featureProvider = ThresholdProvider(
      iouThreshold: iou, confidenceThreshold: confidenceThreshold)
  }

  /// The IoU (Intersection over Union) threshold for non-maximum suppression (default: 0.5).
  public internal(set) var iouThreshold = defaultIouThreshold

  /// Sets the IoU threshold for non-maximum suppression.
  ///
  /// - Parameter iou: The new IoU threshold value (0.0 to 1.0).
  public func setIouThreshold(iou: Double) {
    iouThreshold = iou
    let effectiveIou = requiresNMS ? iouThreshold : 1.0
    detector?.featureProvider = ThresholdProvider(
      iouThreshold: effectiveIou, confidenceThreshold: confidenceThreshold)
  }

  /// The maximum number of detections to return in results (default: 30).
  public internal(set) var numItemsThreshold = 30

  /// Sets the maximum number of detection items to include in results.
  ///
  /// - Parameter numItems: The maximum number of items to include.
  public func setNumItemsThreshold(numItems: Int) {
    numItemsThreshold = numItems
  }

  /// Processes Vision framework observations from model inference.
  ///
  /// Invoked when Vision completes a request with the model's outputs. Subclasses must override to parse task-specific
  /// outputs (detection boxes, segmentation masks, etc.).
  ///
  /// - Parameters:
  ///   - request: The completed Vision request containing model outputs.
  ///   - error: Any error that occurred during the Vision request.
  func processObservations(for request: VNRequest, _ error: Error?) {
    // Base implementation is empty - must be overridden by subclasses
  }

  /// Runs synchronous inference on a static image. Subclasses must override to implement task-specific processing.
  ///
  /// - Parameter image: The CIImage to process.
  /// - Returns: A YOLOResult containing the prediction outputs.
  public func predictOnImage(image: CIImage) -> YOLOResult {
    // Base implementation returns an empty result - must be overridden by subclasses
    return .empty
  }

  /// Extracts the required input dimensions from the model description, used to properly size images before inference.
  ///
  /// - Parameter model: The Core ML model to analyze.
  /// - Returns: A tuple containing the width and height in pixels required by the model.
  func getModelInputSize(for model: MLModel) -> (width: Int, height: Int) {
    let inputDescriptions = model.modelDescription.inputDescriptionsByName.values
    if let imageConstraint = inputDescriptions.compactMap(\.imageConstraint).first {
      let width = Int(imageConstraint.pixelsWide)
      let height = Int(imageConstraint.pixelsHigh)
      return (width: width, height: height)
    }

    for multiArrayConstraint in inputDescriptions.compactMap(\.multiArrayConstraint) {
      let shape = multiArrayConstraint.shape
      if shape.count >= 2 {
        let height = shape[shape.count - 2].intValue
        let width = shape[shape.count - 1].intValue
        return (width: width, height: height)
      }
    }

    YOLOLog.warning("Could not determine model input size")
    return (0, 0)
  }

  private static func hasNMSFreeDetectionOutput(in model: MLModel) -> Bool {
    model.modelDescription.outputDescriptionsByName.values.contains { output in
      guard let shape = output.multiArrayConstraint?.shape.map(\.intValue), shape.count == 3 else {
        return false
      }
      // YOLO26 detect end2end exports use [1, max_det, 6] = xyxy, confidence, class id.
      return shape[2] == 6 && shape[1] > 0 && shape[1] <= 1000
    }
  }

  func letterboxTransform(
    inputSize: CGSize,
    modelInputSize: (width: Int, height: Int)
  ) -> (gain: CGFloat, padX: CGFloat, padY: CGFloat)? {
    let modelWidth = CGFloat(modelInputSize.width)
    let modelHeight = CGFloat(modelInputSize.height)
    let inputWidth = inputSize.width
    let inputHeight = inputSize.height
    guard modelWidth > 0, modelHeight > 0, inputWidth > 0, inputHeight > 0 else { return nil }

    let gain = min(modelHeight / inputHeight, modelWidth / inputWidth)
    guard gain > 0 else { return nil }
    let resizedWidth = (inputWidth * gain).rounded()
    let resizedHeight = (inputHeight * gain).rounded()
    let padX = ((modelWidth - resizedWidth) / 2 - 0.1).rounded()
    let padY = ((modelHeight - resizedHeight) / 2 - 0.1).rounded()
    return (gain, padX, padY)
  }

  private func letterboxTransform() -> (gain: CGFloat, padX: CGFloat, padY: CGFloat)? {
    letterboxTransform(inputSize: inputSize, modelInputSize: modelInputSize)
  }

  func inputRect(fromModelRect rect: CGRect) -> CGRect {
    guard let transform = letterboxTransform() else { return .zero }
    let x1 = (rect.minX - transform.padX) / transform.gain
    let y1 = (rect.minY - transform.padY) / transform.gain
    let x2 = (rect.maxX - transform.padX) / transform.gain
    let y2 = (rect.maxY - transform.padY) / transform.gain

    let minX = min(max(min(x1, x2), 0), inputSize.width)
    let minY = min(max(min(y1, y2), 0), inputSize.height)
    let maxX = min(max(max(x1, x2), 0), inputSize.width)
    let maxY = min(max(max(y1, y2), 0), inputSize.height)
    return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
  }

  func normalizedRect(fromInputRect rect: CGRect) -> CGRect {
    guard inputSize.width > 0, inputSize.height > 0 else { return .zero }
    return CGRect(
      x: rect.minX / inputSize.width,
      y: rect.minY / inputSize.height,
      width: rect.width / inputSize.width,
      height: rect.height / inputSize.height)
  }

  func inputPoint(fromModelPoint point: CGPoint) -> CGPoint {
    guard let transform = letterboxTransform() else { return .zero }
    let x = (point.x - transform.padX) / transform.gain
    let y = (point.y - transform.padY) / transform.gain
    return CGPoint(
      x: min(max(x, 0), inputSize.width),
      y: min(max(y, 0), inputSize.height))
  }

  func normalizedPoint(fromInputPoint point: CGPoint) -> CGPoint {
    guard inputSize.width > 0, inputSize.height > 0 else { return .zero }
    return CGPoint(x: point.x / inputSize.width, y: point.y / inputSize.height)
  }

  func inputOBB(fromModelOBB box: OBB) -> OBB {
    guard let transform = letterboxTransform(), inputSize.width > 0, inputSize.height > 0 else {
      return OBB(cx: 0, cy: 0, w: 0, h: 0, angle: 0)
    }
    let modelWidth = CGFloat(modelInputSize.width)
    let modelHeight = CGFloat(modelInputSize.height)
    let centerX = (CGFloat(box.cx) * modelWidth - transform.padX) / transform.gain
    let centerY = (CGFloat(box.cy) * modelHeight - transform.padY) / transform.gain
    let width = CGFloat(box.w) * modelWidth / transform.gain
    let height = CGFloat(box.h) * modelHeight / transform.gain
    return OBB(
      cx: Float(centerX / inputSize.width),
      cy: Float(centerY / inputSize.height),
      w: Float(width / inputSize.width),
      h: Float(height / inputSize.height),
      angle: box.angle)
  }

  func inputMaskCropRect(
    maskWidth: Int,
    maskHeight: Int,
    inputSize: CGSize,
    modelInputSize: (width: Int, height: Int)
  ) -> CGRect? {
    guard
      let transform = letterboxTransform(inputSize: inputSize, modelInputSize: modelInputSize)
    else { return nil }

    let maskWidth = CGFloat(maskWidth)
    let maskHeight = CGFloat(maskHeight)
    let modelWidth = CGFloat(modelInputSize.width)
    let modelHeight = CGFloat(modelInputSize.height)
    let padWidth = modelWidth - (inputSize.width * transform.gain).rounded()
    let padHeight = modelHeight - (inputSize.height * transform.gain).rounded()
    let left = ((padWidth / 2 - 0.1).rounded() / modelWidth * maskWidth).rounded()
    let top = ((padHeight / 2 - 0.1).rounded() / modelHeight * maskHeight).rounded()
    let right =
      maskWidth - ((padWidth / 2 + 0.1).rounded() / modelWidth * maskWidth).rounded()
    let bottom =
      maskHeight - ((padHeight / 2 + 0.1).rounded() / modelHeight * maskHeight).rounded()
    let cropRect = CGRect(x: left, y: top, width: right - left, height: bottom - top)
      .intersection(CGRect(x: 0, y: 0, width: maskWidth, height: maskHeight))
    guard cropRect.width > 0, cropRect.height > 0 else { return nil }
    if cropRect == CGRect(x: 0, y: 0, width: maskWidth, height: maskHeight) { return nil }
    return cropRect
  }

  /// Updates the smoothed inference time and FPS, then notifies the timing listener.
  ///
  /// Call this once per processed frame after `t0` is set. Uses an EMA with `emaAlpha` weight on new samples and skips
  /// obvious outliers above `maxValidDt`.
  func updateTime(notify: Bool = true) {
    let alpha = Self.emaAlpha
    let now = CACurrentMediaTime()
    self.t1 = now - self.t0
    guard notify else { return }
    if self.t1 < Self.maxValidDt {  // valid dt
      self.t2 = self.t1 * alpha + self.t2 * (1 - alpha)  // smoothed inference time
      if self.tInferEnd > self.t0 {  // smoothed per-stage split, same EMA as t2
        self.t2Infer = (self.tInferEnd - self.t0) * alpha + self.t2Infer * (1 - alpha)
        self.t2Post = (now - self.tInferEnd) * alpha + self.t2Post * (1 - alpha)
      }
    }
    self.t4 = (now - self.t3) * alpha + self.t4 * (1 - alpha)  // smoothed FPS dt
    self.t3 = now

    self.currentOnInferenceTimeListener?.on(inferenceTime: self.t2 * 1000, fpsRate: 1 / self.t4)
  }
}

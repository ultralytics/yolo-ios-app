// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import AVFoundation
import CoreImage
import CoreML
import SwiftUI
import UIKit
import XCTest

@testable import UltralyticsYOLO

/// Minimal tests for YOLO main class functionality
class YOLOMainTests: XCTestCase {

  @MainActor
  func testFailedViewModelSwitchPreservesRunningIdentity() {
    let view = YOLOView(frame: .zero)
    view.stop()
    view.task = .segment
    view.modelName = "installed-custom"
    let done = expectation(description: "Missing replacement fails")
    view.setModel(modelPathOrName: "/missing/imported-model.mlpackage", task: .detect) { result in
      if case .success = result { XCTFail("Missing model must fail") }
      done.fulfill()
    }
    wait(for: [done], timeout: 1)
    XCTAssertEqual(view.task, .segment)
    XCTAssertEqual(view.modelName, "installed-custom")
  }

  func testYOLOInitializationWithInvalidPath() {
    let expectation = XCTestExpectation(description: "Invalid model path")

    let _ = YOLO("invalid_model_path", task: .detect) { result in
      switch result {
      case .success(_):
        XCTFail("Should not succeed with invalid path")
      case .failure(let error):
        XCTAssertNotNil(error)
        if case PredictorError.modelFileNotFound = error {
          // Expected error type
        } else {
          XCTFail("Unexpected error type: \(error)")
        }
        expectation.fulfill()
      }
    }

    wait(for: [expectation], timeout: 5.0)
  }

  func testYOLOCallAsFunctionWithUIImage() {
    let yolo = YOLO("invalid_model_path", task: .detect)
    let predictor = MockPredictor()
    yolo.predictor = predictor

    let image = makeTestImage(size: CGSize(width: 12, height: 8), color: .red)

    let result = yolo(image)

    XCTAssertEqual(result.orig_shape, CGSize(width: 12, height: 8))
    XCTAssertEqual(predictor.callCount, 1)
  }

  func testYOLOCallAsFunctionRoutesCIAndCGImages() {
    let yolo = YOLO("invalid_model_path", task: .detect)
    let predictor = MockPredictor()
    yolo.predictor = predictor

    let ciImage = CIImage(color: .blue).cropped(to: CGRect(x: 0, y: 0, width: 20, height: 10))
    XCTAssertEqual(yolo(ciImage).orig_shape, CGSize(width: 20, height: 10))

    let cgImage = makeTestImage(size: CGSize(width: 7, height: 5), color: .green).cgImage!
    XCTAssertEqual(yolo(cgImage).orig_shape, CGSize(width: 7, height: 5))
    XCTAssertEqual(predictor.callCount, 2)
  }

  func testYOLOCallAsFunctionHandlesMissingImageSources() {
    let yolo = YOLO("invalid_model_path", task: .detect)

    XCTAssertEqual(yolo("missing-resource", withExtension: "png").orig_shape, .zero)
    XCTAssertEqual(yolo("/tmp/definitely-missing-yolo-image.png").orig_shape, .zero)
  }

  func testYOLOCallAsFunctionLoadsLocalImagePath() throws {
    let yolo = YOLO("invalid_model_path", task: .detect)
    let predictor = MockPredictor()
    yolo.predictor = predictor

    let image = makeTestImage(size: CGSize(width: 11, height: 9), color: .white)
    let imagePath = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString)
      .appendingPathExtension("png")
    try image.pngData()?.write(to: imagePath)
    defer { try? FileManager.default.removeItem(at: imagePath) }

    XCTAssertEqual(yolo(imagePath.path).orig_shape, CGSize(width: 11, height: 9))
  }

  func testYOLOAllTaskTypes() {
    let tasks: [YOLOTask] = [.detect, .segment, .semantic, .depth, .classify, .pose, .obb]

    for task in tasks {
      let expectation = XCTestExpectation(description: "Task \(task)")

      let _ = YOLO("invalid_path", task: task) { result in
        switch result {
        case .success(_):
          XCTFail("Should not succeed with invalid path for task \(task)")
        case .failure(let error):
          XCTAssertNotNil(error)
          expectation.fulfill()
        }
      }

      wait(for: [expectation], timeout: 3.0)
    }
  }

  func testYOLOThresholdsValidateAndApplyToLoadedPredictor() {
    let yolo = YOLO("invalid_model_path", task: .detect)
    let predictor = BasePredictor()
    yolo.predictor = predictor

    yolo.setThresholds(numItems: 3, confidence: 0.4, iou: 0.6)

    XCTAssertEqual(yolo.getNumItemsThreshold(), 3)
    XCTAssertEqual(yolo.getConfidenceThreshold() ?? -1, 0.4, accuracy: 0.001)
    XCTAssertEqual(yolo.getIouThreshold() ?? -1, 0.6, accuracy: 0.001)
    XCTAssertTrue(validateUnitRange(0, name: "threshold"))
    XCTAssertTrue(validateUnitRange(1, name: "threshold"))
    XCTAssertFalse(validateUnitRange(-0.1, name: "threshold"))
    XCTAssertFalse(validateUnitRange(1.1, name: "threshold"))
  }

  func testModelCacheValidatesPackageManifestsAndSizesEntries() throws {
    let cache = YOLOModelCache.shared
    let sourceURL = URL(string: "https://example.com/\(UUID().uuidString).zip")!
    let key = cache.cacheKey(for: sourceURL, task: .detect)
    let packageURL = cache.cacheDirectory.appendingPathComponent(key).appendingPathExtension(
      "mlpackage")
    defer { try? FileManager.default.removeItem(at: packageURL) }

    try FileManager.default.createDirectory(at: packageURL, withIntermediateDirectories: true)
    XCTAssertNil(cache.getCachedModelPath(url: sourceURL, task: .detect))

    try Data("{}".utf8).write(to: packageURL.appendingPathComponent("Manifest.json"))
    try Data(repeating: 1, count: 16).write(to: packageURL.appendingPathComponent("weights.bin"))

    XCTAssertEqual(cache.getCachedModelPath(url: sourceURL, task: .detect), packageURL)
    XCTAssertTrue(cache.isCached(url: sourceURL, task: .detect))
    XCTAssertTrue(try cache.listCachedModels().contains(key))
    XCTAssertGreaterThanOrEqual(try cache.getCacheSize(), 18)
    XCTAssertNotEqual(cache.cacheKey(for: sourceURL, task: .detect), cache.cacheKey(for: sourceURL))

    let officialURL = URL(
      string:
        "https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/yolo26n-sem.mlpackage.zip"
    )!
    let previousKey = Data((officialURL.absoluteString + "_semantic").utf8).sha256()
    XCTAssertNotEqual(cache.cacheKey(for: officialURL, task: .semantic), previousKey)
  }

  func testLoggerEvaluatesMessages() {
    var emitted = 0
    func message(_ text: String) -> String {
      emitted += 1
      return text
    }

    YOLOLog.info(message("info"))
    YOLOLog.warning(message("warning"))
    YOLOLog.error(message("error"))

    XCTAssertEqual(emitted, 3)
  }

  /// Loads a real model into a windowed YOLOView, renders a result for every task, and drives its controls, layout,
  /// and info sheet. The simulator has no camera, so results are fed in the way the frame pipeline delivers them.
  @MainActor
  func testYOLOViewRendersEveryTaskAndDrivesItsControls() async throws {
    let window = UIWindow(frame: CGRect(x: 0, y: 0, width: 390, height: 844))
    let root = UIViewController()
    window.rootViewController = root
    window.makeKeyAndVisible()
    defer { window.isHidden = true }

    let modelPath = resourceModelPath("yolo26n")
    let view = YOLOView(frame: window.bounds, modelPathOrName: modelPath, task: .detect)
    root.view.addSubview(view)
    let loaded = expectation(description: "Model loads")
    view.setModel(modelPathOrName: modelPath, task: .detect) { result in
      if case .failure(let error) = result { XCTFail("Model load failed: \(error)") }
      loaded.fulfill()
    }
    await fulfillment(of: [loaded], timeout: 30)
    XCTAssertEqual(view.labelName.text, "YOLO26n")

    // Portrait and landscape layouts stack the sliders above the toolbar.
    view.layoutIfNeeded()
    XCTAssertEqual(view.toolbar.frame, CGRect(x: 0, y: 844 - 66, width: 390, height: 66))
    XCTAssertEqual(view.sliderConf.frame.minX, 20)
    XCTAssertLessThan(view.sliderIoU.frame.maxY, view.toolbar.frame.minY)
    view.frame = CGRect(x: 0, y: 0, width: 844, height: 390)
    view.layoutIfNeeded()
    XCTAssertEqual(view.sliderConf.frame.minX, 84.4, accuracy: 0.01)
    XCTAssertEqual(view.toolbar.frame.width, 844)

    // Results reach the callbacks and the labels.
    var delivered = 0
    view.onDetection = { _ in delivered += 1 }
    view.onInferenceTime(speed: 12.34, fps: 30)
    XCTAssertEqual(view.labelFPS.text, "30.0 FPS - 12.3 ms")

    let names = ["person", "car", "dog"]
    let boxes = [
      Box(
        index: 0, cls: "person", conf: 0.9, xywh: .zero,
        xywhn: CGRect(x: 0.1, y: 0.1, width: 0.3, height: 0.5)),
      Box(
        index: 1, cls: "car", conf: 0.6, xywh: .zero,
        xywhn: CGRect(x: 0.5, y: 0.4, width: 0.4, height: 0.3)),
    ]
    let shape = CGSize(width: 640, height: 480)
    var detect = YOLOResult(orig_shape: shape, boxes: boxes, speed: 0.01, names: names)
    detect.preMs = 1
    detect.inferenceMs = 2
    detect.postMs = 3
    view.onPredict(result: detect)
    XCTAssertEqual(view.labelBreakdown.text, "1.0 pre · 2.0 inference · 3.0 post")
    XCTAssertEqual(view.boundingBoxViews.prefix(2).map { $0.shapeLayer.isHidden }, [false, false])
    XCTAssertTrue(view.boundingBoxViews[2].shapeLayer.isHidden)
    XCTAssertEqual(view.boundingBoxViews[0].textLayer.string as? String, "person 90.0")

    view.task = .obb
    var obb = YOLOResult(orig_shape: shape, boxes: [], speed: 0.01, names: names)
    obb.obb = [
      OBBResult(
        box: OBB(cx: 0.5, cy: 0.5, w: 0.2, h: 0.1, angle: 0.4), confidence: 0.8, cls: "car",
        index: 1)
    ]
    view.onPredict(result: obb)
    XCTAssertFalse(view.boundingBoxViews[0].shapeLayer.isHidden)
    XCTAssertTrue(view.boundingBoxViews[1].shapeLayer.isHidden)

    let maskImage = try XCTUnwrap(
      makeTestImage(size: CGSize(width: 4, height: 3), color: .red).cgImage)
    var segment = YOLOResult(orig_shape: shape, boxes: boxes, speed: 0.01, names: names)
    segment.masks = Masks(masks: [], combinedMask: maskImage)
    var semantic = YOLOResult(orig_shape: shape, boxes: [], speed: 0.01, names: names)
    semantic.semanticMask = SemanticMask(
      classMap: [0, 1, 2, 0], width: 2, height: 2, maskImage: maskImage)
    var depth = YOLOResult(orig_shape: shape, boxes: [], speed: 0.01, names: [])
    depth.depthMap = DepthMap(
      values: [0, 1, 2, 3], width: 2, height: 2, minDepth: 0, maxDepth: 3, image: maskImage)
    for (task, result) in [(YOLOTask.segment, segment), (.semantic, semantic), (.depth, depth)] {
      view.task = task
      view.setupSublayers()
      view.onPredict(result: result)
      let maskLayer = try XCTUnwrap(Mirror(reflecting: view).descendant("maskLayer") as? CALayer)
      XCTAssertFalse(maskLayer.isHidden, "\(task)")
      XCTAssertEqual(maskLayer.opacity, task == .depth ? 0.6 : 0.5, "\(task)")
      // The mask covers the aspect-filled image: 640x480 filling a 844x390 view scales by 844/640.
      XCTAssertEqual(maskLayer.frame.width, 844, accuracy: 0.01)
      XCTAssertEqual(maskLayer.frame.height, 480 * 844 / 640, accuracy: 0.01)
    }
    view.onPredict(result: YOLOResult(orig_shape: shape, boxes: [], speed: 0.01, names: []))
    XCTAssertTrue(
      try XCTUnwrap(Mirror(reflecting: view).descendant("maskLayer") as? CALayer).isHidden)

    view.task = .pose
    view.setupSublayers()
    var pose = YOLOResult(orig_shape: shape, boxes: [boxes[0]], speed: 0.01, names: names)
    let points = (0..<17).map { i in (x: 0.12 + Float(i) * 0.015, y: 0.12 + Float(i) * 0.02) }  // inside the box
    pose.keypointsList = [
      Keypoints(xyn: points, xy: points, conf: Array(repeating: 0.9, count: 17))
    ]
    view.onPredict(result: pose)
    let poseLayer = try XCTUnwrap(Mirror(reflecting: view).descendant("poseLayer") as? CALayer)
    XCTAssertGreaterThan(poseLayer.sublayers?.count ?? 0, 17)  // keypoints plus limbs

    view.task = .classify
    view.setupSublayers()
    var classify = YOLOResult(orig_shape: shape, boxes: [], speed: 0.01, names: names)
    classify.probs = Probs(
      top1: "dog", top5: ["dog", "car"], top1Conf: 0.75, top5Confs: [0.75, 0.2])
    view.onPredict(result: classify)
    let classificationLayers = {
      view.layer.sublayers?.filter { $0.name == "YOLOOverlayLayer" } ?? []
    }
    XCTAssertEqual(classificationLayers().count, 1)
    XCTAssertEqual(
      classificationLayers().first?.sublayers?.first.flatMap {
        ($0 as? CATextLayer)?.string as? String
      }, "dog 75.0")
    XCTAssertEqual(delivered, 8)

    // Turning overlays off clears what was drawn while results keep arriving.
    view.showOverlays = false
    XCTAssertTrue(classificationLayers().isEmpty)
    view.task = .detect
    view.onPredict(result: detect)
    XCTAssertTrue(view.boundingBoxViews[0].shapeLayer.isHidden)
    XCTAssertEqual(delivered, 9)

    // Threshold setters, sliders, and range validation stay in sync with the labels.
    view.setThresholds(numItems: 10, confidence: 0.4, iou: 0.6)
    XCTAssertEqual(view.getNumItemsThreshold(), 10)
    XCTAssertEqual(view.getConfidenceThreshold(), 0.4, accuracy: 0.001)
    XCTAssertEqual(view.getIouThreshold(), 0.6, accuracy: 0.001)
    view.setConfidenceThreshold(1.5)
    XCTAssertEqual(view.getConfidenceThreshold(), 0.4, accuracy: 0.001)
    // Host-less unit tests have no UIApplication to route control events, so call the actions directly.
    view.sliderConf.value = 0.55
    view.sliderChanged(view.sliderConf)
    view.sliderIoU.value = 0.35
    view.sliderChanged(view.sliderIoU)
    view.sliderNumItems.value = 20
    view.sliderChanged(view.sliderNumItems)
    XCTAssertEqual(view.labelSliderConf.attributedText?.string, "Confidence\t0.55")
    XCTAssertEqual(view.labelSliderIoU.attributedText?.string, "IoU\t0.35")
    view.updateThresholds(conf: 0.3, iou: 0.7, numItems: 5)
    XCTAssertEqual(view.getNumItemsThreshold(), 5)
    XCTAssertEqual(view.labelSliderIoU.attributedText?.string, "IoU\t0.70")

    view.resume()
    XCTAssertTrue(view.playButton.isHidden)
    XCTAssertFalse(view.pauseButton.isHidden)

    // The info button presents the About sheet with one link row per resource.
    view.perform(Selector(("infoTapped")))
    let navigation = try XCTUnwrap(root.presentedViewController as? UINavigationController)
    let info = try XCTUnwrap(navigation.topViewController as? YOLOInfoViewController)
    info.loadViewIfNeeded()
    XCTAssertEqual(info.title, "About YOLO")
    func buttons(in view: UIView) -> [UIButton] {
      view.subviews.flatMap { ($0 as? UIButton).map { [$0] } ?? buttons(in: $0) }
    }
    XCTAssertEqual(
      buttons(in: info.view).filter { $0.accessibilityHint?.hasPrefix("Opens ") == true }.count, 4)
  }

  /// External displays get larger box labels and classification text, scaled to the view height.
  @MainActor
  func testYOLOViewScalesOverlaysForExternalDisplays() throws {
    let view = YOLOView(frame: CGRect(x: 0, y: 0, width: 1920, height: 1080))
    XCTAssertEqual(view.boundingBoxViews.count, view.maxBoundingBoxViews)
    XCTAssertEqual(view.boundingBoxViews[0].textLayer.fontSize, 1080 * 0.03, accuracy: 0.01)
    XCTAssertEqual(view.boundingBoxViews[0].shapeLayer.lineWidth, 6)

    view.task = .classify
    var classify = YOLOResult(
      orig_shape: CGSize(width: 224, height: 224), boxes: [], speed: 0, names: ["cat"])
    classify.probs = Probs(top1: "cat", top5: ["cat"], top1Conf: 0.9, top5Confs: [0.9])
    view.onPredict(result: classify)
    let text =
      view.layer.sublayers?.first { $0.name == "YOLOOverlayLayer" }?.sublayers?.first
      as? CATextLayer
    XCTAssertEqual(text?.fontSize ?? 0, 1080 * 0.03, accuracy: 0.01)
  }

  /// Boxes draw inside their parent layer, rotate for OBB, and keep the label clamped within the parent bounds.
  @MainActor
  func testBoundingBoxViewShowsRotatesAndHides() {
    let parent = CALayer()
    parent.frame = CGRect(x: 0, y: 0, width: 200, height: 100)
    let box = BoundingBoxView()
    box.addToLayer(parent)
    XCTAssertTrue(parent.sublayers?.contains(box.shapeLayer) == true)

    let color = ClassColor(.systemBlue)
    box.show(
      frame: CGRect(x: 20, y: 30, width: 50, height: 40), label: "person 90.0", color: color,
      alpha: 0.8)
    XCTAssertFalse(box.shapeLayer.isHidden)
    XCTAssertFalse(box.textLayer.isHidden)
    XCTAssertEqual(box.shapeLayer.opacity, 0.8, accuracy: 0.001)
    XCTAssertEqual(
      box.shapeLayer.path?.boundingBox ?? .null, CGRect(x: 20, y: 30, width: 50, height: 40))
    XCTAssertLessThanOrEqual(box.textLayer.frame.maxY, 30)  // label sits above the box
    XCTAssertTrue(parent.bounds.contains(box.textLayer.frame))

    box.show(
      frame: CGRect(x: 60, y: 20, width: 80, height: 20), label: "ship 70%", color: color,
      alpha: 0.7,
      angle: .pi / 2)
    let rotated = box.shapeLayer.path?.boundingBox ?? .null
    XCTAssertEqual(rotated.width, 20, accuracy: 0.5)
    XCTAssertEqual(rotated.height, 80, accuracy: 0.5)

    box.show(
      frame: CGRect(x: 500, y: 500, width: 10, height: 10), label: "off", color: color, alpha: 1)
    XCTAssertTrue(box.textLayer.isHidden)  // a box outside the parent gets no label
    box.hide()
    XCTAssertTrue(box.shapeLayer.isHidden)
  }

  /// YOLOCamera hosts a YOLOView for a bundled model path or a file URL and forwards the front-camera request.
  @MainActor
  func testYOLOCameraHostsYOLOView() throws {
    let modelPath = resourceModelPath("yolo26n")
    for camera in [
      YOLOCamera(modelPathOrName: modelPath, task: .detect, cameraPosition: .front),
      YOLOCamera(url: URL(fileURLWithPath: modelPath), task: .detect),
    ] {
      let window = UIWindow(frame: CGRect(x: 0, y: 0, width: 390, height: 844))
      let host = UIHostingController(rootView: camera)
      window.rootViewController = host
      window.makeKeyAndVisible()
      host.view.layoutIfNeeded()
      func yoloViews(in view: UIView) -> [YOLOView] {
        view.subviews.flatMap { ($0 as? YOLOView).map { [$0] } ?? yoloViews(in: $0) }
      }
      let yoloView = try XCTUnwrap(yoloViews(in: host.view).first)
      XCTAssertEqual(yoloView.pendingCameraPosition, camera.cameraPosition == .front ? .front : nil)
      window.isHidden = true
    }
  }

  /// Downloads a zipped model from a local file URL (no network), caches it, then serves the cache.
  func testModelDownloaderCachesArchivesAndRejectsBadOnes() throws {
    let fileManager = FileManager.default
    let workDir = fileManager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fileManager.createDirectory(at: workDir, withIntermediateDirectories: true)
    defer { try? fileManager.removeItem(at: workDir) }

    // Zip a compiled test-resource model. The downloader's own compile step verifies by loading with every compute
    // unit, which the simulator's Core ML can't do, so the archive carries the `.mlmodelc` it would produce.
    let compiled = try MLModel.compileModel(
      at: URL(fileURLWithPath: resourceModelPath("yolo26n-cls")))
    defer { try? fileManager.removeItem(at: compiled) }
    let sourceURL = workDir.appendingPathComponent("yolo26n-cls.mlmodelc.zip")
    var zipError: NSError?
    var copyError: Error?
    NSFileCoordinator().coordinate(
      readingItemAt: compiled, options: .forUploading, error: &zipError
    ) { zip in
      do { try fileManager.copyItem(at: zip, to: sourceURL) } catch { copyError = error }
    }
    XCTAssertNil(zipError)
    XCTAssertNil(copyError)

    func download(_ url: URL, task: YOLOTask? = nil) -> Result<URL, Error>? {
      let done = expectation(description: "Download \(url.lastPathComponent)")
      var outcome: Result<URL, Error>?
      let downloader = YOLOModelDownloader()
      downloader.download(from: url, task: task) { result in
        outcome = result
        done.fulfill()
      }
      wait(for: [done], timeout: 30)
      return outcome
    }

    let cached = try XCTUnwrap(download(sourceURL, task: .classify)).get()
    defer { try? fileManager.removeItem(at: cached) }
    XCTAssertEqual(cached.pathExtension, "mlmodelc")
    XCTAssertTrue(
      fileManager.fileExists(atPath: cached.appendingPathComponent("coremldata.bin").path))
    XCTAssertTrue(YOLOModelCache.shared.isCached(url: sourceURL, task: .classify))
    XCTAssertEqual(try download(sourceURL, task: .classify)?.get(), cached)

    let garbage = workDir.appendingPathComponent("garbage.zip")
    try Data("not a zip".utf8).write(to: garbage)
    XCTAssertEqual(
      (download(garbage)?.failureError as? YOLOModelDownloader.DownloadError)?.errorDescription,
      "Invalid or corrupted ZIP file")
    let missing = download(workDir.appendingPathComponent("missing.zip"))?.failureError
    XCTAssertEqual(
      (missing as? YOLOModelDownloader.DownloadError)?.errorDescription?.hasPrefix(
        "Download failed"), true)
  }

}

extension Result {
  fileprivate var failureError: Failure? {
    if case .failure(let error) = self { return error }
    return nil
  }
}

private func resourceModelPath(_ name: String) -> String {
  URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("Resources/\(name).mlpackage").path
}

private func makeTestImage(size: CGSize, color: UIColor) -> UIImage {
  let format = UIGraphicsImageRendererFormat()
  format.scale = 1
  return UIGraphicsImageRenderer(size: size, format: format).image { context in
    color.setFill()
    context.fill(CGRect(origin: .zero, size: size))
  }
}

// MARK: - Mock Classes for Testing

class MockPredictor: Predictor, @unchecked Sendable {
  var labels: [String] = []
  var isUpdating: Bool = false
  var callCount = 0

  func predict(
    sampleBuffer: CMSampleBuffer, onResultsListener: ResultsListener?,
    onInferenceTime: InferenceTimeListener?
  ) {
    // Mock implementation - do nothing
  }

  func predictOnImage(image: CIImage) -> YOLOResult {
    callCount += 1
    return YOLOResult(orig_shape: image.extent.size, boxes: [], speed: 0, names: labels)
  }
}

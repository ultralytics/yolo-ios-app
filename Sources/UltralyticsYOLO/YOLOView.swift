// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO Package, providing the core UI component for real-time object detection.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  YOLOView is the primary UIView for real-time YOLO inference. It owns the camera session, loads the model, runs
//  the video frame pipeline, and renders detection overlays — bounding boxes, segmentation masks, pose skeletons,
//  or oriented boxes depending on the active task. It also exposes UI controls for confidence/IoU/max-detections
//  and supports pinch-to-zoom and photo capture with overlays burned in.

import AVFoundation
import UIKit
import Vision

#if !os(visionOS)
  func aspectFillDisplayRect(for normalizedRect: CGRect, imageSize: CGSize, viewSize: CGSize)
    -> CGRect
  {
    guard imageSize.width > 0, imageSize.height > 0, viewSize.width > 0, viewSize.height > 0 else {
      return .zero
    }
    let scale = max(viewSize.width / imageSize.width, viewSize.height / imageSize.height)
    let scaledImageSize = CGSize(width: imageSize.width * scale, height: imageSize.height * scale)
    let offset = CGPoint(
      x: (scaledImageSize.width - viewSize.width) / 2,
      y: (scaledImageSize.height - viewSize.height) / 2
    )
    return CGRect(
      x: normalizedRect.minX * imageSize.width * scale - offset.x,
      y: normalizedRect.minY * imageSize.height * scale - offset.y,
      width: normalizedRect.width * imageSize.width * scale,
      height: normalizedRect.height * imageSize.height * scale
    )
  }

  /// Delegate that receives per-frame performance metrics and YOLO inference results from a `YOLOView`.
  public protocol YOLOViewDelegate: AnyObject {
    /// Called when performance metrics (FPS and inference time) are updated.
    func yoloView(_: YOLOView, didUpdatePerformance fps: Double, inferenceTime: Double)

    /// Called when a new inference result is available.
    func yoloView(_: YOLOView, didReceiveResult result: YOLOResult)
  }

  extension YOLOViewDelegate {
    /// Default no-op so conformers only implement the callbacks they need.
    public func yoloView(_: YOLOView, didReceiveResult: YOLOResult) {}
  }

  private let defaultMaxDetectionItems = 100

  /// A UIView that runs real-time YOLO inference and renders detection, segmentation, depth, pose, or OBB overlays.
  @MainActor
  public final class YOLOView: UIView, VideoCaptureDelegate {

    /// Delegate receiving performance metrics and YOLO inference results for each frame.
    public weak var delegate: YOLOViewDelegate?

    public func onInferenceTime(speed: Double, fps: Double) {
      self.labelFPS.text = String(format: "%.1f FPS - %.1f ms", fps, speed)  // speed arrives already in ms
      self.delegate?.yoloView(self, didUpdatePerformance: fps, inferenceTime: speed)
    }

    public func onPredict(result: YOLOResult) {
      // Notify consumers of detection results regardless of overlay visibility.
      delegate?.yoloView(self, didReceiveResult: result)
      onDetection?(result)

      let breakdownTotal = result.preMs + result.inferenceMs + result.postMs
      labelBreakdown.text =
        breakdownTotal > 0
        ? String(
          format: "%.1f pre · %.1f inference · %.1f post", result.preMs, result.inferenceMs,
          result.postMs)
        : ""

      // Consumers drawing their own overlays disable the built-in rendering below via `showOverlays`;
      // its `didSet` already cleared anything previously drawn, so just skip.
      guard showOverlays else { return }

      task == .obb ? showOBBs(predictions: result) : showBoxes(predictions: result)

      if task == .segment || task == .semantic || task == .depth {
        guard let maskLayer = self.maskLayer else {
          return
        }
        let maskImage =
          task == .segment
          ? result.masks?.combinedMask
          : task == .semantic ? result.semanticMask?.maskImage : result.depthMap?.image
        if let maskImage {
          maskLayer.isHidden = false
          maskLayer.opacity = task == .depth ? 0.6 : 0.5
          maskLayer.frame = imageFrameInOverlay(for: result.orig_shape)
          maskLayer.contents = maskImage
        } else {
          maskLayer.contents = nil
          maskLayer.isHidden = true
        }
      } else if task == .classify {
        self.overlayYOLOClassificationsCALayer(on: self, result: result)
      } else if task == .pose {
        self.removeAllSubLayers(parentLayer: poseLayer)
        var keypointList = [[(x: Float, y: Float)]]()
        var confsList = [[Float]]()

        for keypoint in result.keypointsList {
          keypointList.append(keypoint.xyn)
          confsList.append(keypoint.conf)
        }
        guard let poseLayer = poseLayer else { return }
        let imageFrame = imageFrameInOverlay(for: result.orig_shape)
        poseLayer.frame = imageFrame
        drawKeypoints(
          keypointsList: keypointList, confsList: confsList, boundingBoxes: result.boxes,
          on: poseLayer, imageViewSize: imageFrame.size)
      }
    }

    public var onDetection: ((YOLOResult) -> Void)?

    /// Controls whether the built-in prediction overlays (boxes, masks, pose, classification) are drawn.
    /// When `false`, inference and the result callbacks (`delegate`, `onDetection`) keep firing, but nothing is
    /// rendered — letting consumers draw fully custom overlays. Defaults to `true`.
    public var showOverlays: Bool = true {
      didSet {
        if !showOverlays { clearPredictionOverlays() }
      }
    }

    private var videoCapture: VideoCapture
    private var busy = false
    var task = YOLOTask.detect
    var modelName: String = ""
    /// The newest model load. Each load waits for the one before it, so the last requested model is the one that stays.
    private var modelLoad: Task<Void, Never>?
    let maxBoundingBoxViews = 100
    var boundingBoxViews = [BoundingBoxView]()
    public var sliderNumItems = UISlider()
    public var labelSliderNumItems = UILabel()
    public var sliderConf = UISlider()
    public var labelSliderConf = UILabel()
    public var sliderIoU = UISlider()
    public var labelSliderIoU = UILabel()
    public var labelName = UILabel()
    public var labelFPS = UILabel()
    /// Smaller secondary line under `labelFPS` showing the pre/inference/post breakdown in ms.
    public var labelBreakdown = UILabel()
    public var labelZoom = UILabel()
    public var activityIndicator = UIActivityIndicatorView()
    public var playButton = UIButton()
    public var pauseButton = UIButton()
    public var switchCameraButton = UIButton()
    public var shareButton = UIButton()
    public var infoButton = UIButton()
    public var toolbar = UIView()
    let selection = UISelectionFeedbackGenerator()
    private let lensControl = UISegmentedControl()
    private let lensCaptionLabel = UILabel()
    private let torchButton = UIButton()
    private let torchCaptionLabel = UILabel()
    private var isTorchOn = false
    private var cameraTransitionView: UIView?
    private var lensDevices = [AVCaptureDevice]()
    private var selectedLensDeviceID: String?
    private var cameraSwitchInProgress = false
    private var overlayLayer = CALayer()
    private var maskLayer: CALayer?
    private var poseLayer: CALayer?

    private let minimumZoom: CGFloat = 1.0
    private let maximumZoom: CGFloat = 10.0
    private var lastZoomFactor: CGFloat = 1.0
    private var pausedShareImage: UIImage?
    private var pausedImageView: UIImageView?
    private var pausedOverlays = [CALayer]()

    /// Pending camera position to apply after async camera setup completes.
    public var pendingCameraPosition: AVCaptureDevice.Position?

    deinit {
      NotificationCenter.default.removeObserver(self)
      videoCapture.stop()
    }

    public init(
      frame: CGRect,
      modelPathOrName: String,
      task: YOLOTask
    ) {
      self.videoCapture = VideoCapture()
      super.init(frame: frame)
      setModel(modelPathOrName: modelPathOrName, task: task)
      setUpOrientationChangeNotification()
      self.setUpBoundingBoxViews()
      self.setupUI()
      self.videoCapture.delegate = self
      start(position: .back)
      overlayLayer.frame = bounds
    }

    /// Creates a YOLOView with no model attached; starts the camera preview only.
    public override init(frame: CGRect) {
      self.videoCapture = VideoCapture()
      self.task = .detect  // Default task
      super.init(frame: frame)
      setUpOrientationChangeNotification()
      self.setUpBoundingBoxViews()
      self.setupUI()
      self.videoCapture.delegate = self
      start(position: .back)
      overlayLayer.frame = bounds
    }

    required init?(coder: NSCoder) {
      self.videoCapture = VideoCapture()
      super.init(coder: coder)
    }

    public override func awakeFromNib() {
      super.awakeFromNib()
      setUpOrientationChangeNotification()
      setUpBoundingBoxViews()
      setupUI()
      videoCapture.delegate = self
      start(position: .back)
      overlayLayer.frame = bounds
    }

    public func setModel(
      modelPathOrName: String,
      task: YOLOTask,
      completion: (@Sendable (Result<Void, Error>) -> Void)? = nil
    ) {
      // If modelPathOrName is empty, it means no model was provided yet
      if modelPathOrName.isEmpty {
        self.activityIndicator.stopAnimating()
        completion?(.failure(PredictorError.modelFileNotFound))
        return
      }

      guard let modelURL = ModelPathResolver.resolve(modelPathOrName) else {
        completion?(.failure(PredictorError.modelFileNotFound))
        return
      }

      let previousLoad = modelLoad
      modelLoad = Task { @MainActor [weak self] in
        await previousLoad?.value
        self?.activityIndicator.startAnimating()
        let result = await withCheckedContinuation { continuation in
          BasePredictor.create(for: task, modelURL: modelURL, isRealTime: true) {
            continuation.resume(returning: $0)
          }
        }
        guard let self = self else { return }
        self.activityIndicator.stopAnimating()
        switch result {
        case .success(let predictor):
          self.boundingBoxViews.forEach { $0.hide() }
          self.removeClassificationLayers()
          self.task = task
          self.setupSublayers()
          self.modelName = modelURL.deletingPathExtension().lastPathComponent
          // The new predictor starts at its defaults; apply the slider values before the first frame.
          predictor.setNumItemsThreshold(numItems: self.getNumItemsThreshold())
          predictor.setConfidenceThreshold(confidence: self.getConfidenceThreshold())
          predictor.setIouThreshold(iou: self.getIouThreshold())
          self.videoCapture.predictor = predictor
          self.labelName.text = processString(self.modelName)
          completion?(.success(()))
        case .failure(let error):
          YOLOLog.error("Failed to load model: \(error)")
          completion?(.failure(error))
        }
      }
    }

    /// Capture session preset for the camera feed (default `.hd1280x720`).
    ///
    /// The default captures at 720p rather than `.photo`: full-sensor frames must be downscaled to the model input
    /// every frame — the dominant preprocessing cost — and 720p roughly doubles sustained throughput with no accuracy
    /// change for standard 640px models. Models with larger inputs picking out small objects can request a higher
    /// preset (e.g. `.hd1920x1080`); unsupported presets fall back to `.high` then `.photo`. Changing this while the
    /// camera is running restarts the session with the new preset.
    public var captureSessionPreset: AVCaptureSession.Preset = .hd1280x720 {
      didSet {
        guard oldValue != captureSessionPreset, videoCapture.previewLayer != nil else { return }
        let position = videoCapture.captureDevice?.position ?? .back
        videoCapture.stop()
        start(position: position)
      }
    }

    private func start(position: AVCaptureDevice.Position) {
      guard !busy else { return }
      busy = true
      videoCapture.setUp(
        sessionPreset: captureSessionPreset, position: position,
        videoOrientation: currentVideoOrientation()
      ) {
        [weak self] success in
        Task { @MainActor in
          guard let self = self else { return }
          defer { self.busy = false }
          guard success else { return }
          if let previewLayer = self.videoCapture.previewLayer {
            self.layer.insertSublayer(previewLayer, at: 0)
            previewLayer.frame = self.bounds
            for box in self.boundingBoxViews {
              box.addToLayer(previewLayer)
            }
            previewLayer.addSublayer(self.overlayLayer)
          }
          self.videoCapture.start()

          if let pending = self.pendingCameraPosition, pending != .back,
            pending != self.videoCapture.captureDevice?.position  // a Mac's first camera already faces the front
          {
            self.pendingCameraPosition = nil
            self.switchCameraTapped()
          }
          if let device = self.videoCapture.captureDevice {
            self.lastZoomFactor = device.videoZoomFactor
            self.labelZoom.text = self.zoomLabelText(
              rawZoomFactor: self.lastZoomFactor, device: device)
          }
          self.updateLensControl()
        }
      }
    }

    /// Reads one QR code from the current camera stream without replacing its session or preview.
    public func scanQRCode(
      completion: @escaping @MainActor @Sendable (Result<String?, Error>) -> Void
    ) {
      videoCapture.scanQRCode(completion: completion)
      resume()
    }

    public func cancelQRCodeScan() { videoCapture.cancelQRCodeScan() }

    public func stop() {
      // Stopping the capture session turns the hardware torch off; keep the chip truthful.
      setTorchUI(on: false)
      videoCapture.stop()
    }

    public func resume() {
      pausedShareImage = nil
      removePausedImage()
      videoCapture.start()
      playButton.isEnabled = false
      pauseButton.isEnabled = true
      playButton.isHidden = true
      pauseButton.isHidden = false
    }

    // MARK: - Threshold Configuration Methods

    /// Sets the maximum number of detection items to include in results.
    /// - Parameter numItems: The maximum number of items to include (default is 100).
    public func setNumItemsThreshold(_ numItems: Int) {
      sliderNumItems.value = Float(numItems)
      (videoCapture.predictor as? BasePredictor)?.setNumItemsThreshold(numItems: numItems)
    }

    /// Gets the current maximum number of detection items.
    /// - Returns: The current threshold value.
    public func getNumItemsThreshold() -> Int { Int(sliderNumItems.value) }

    /// Sets the confidence threshold for filtering results.
    /// - Parameter confidence: The confidence threshold value (0.0 to 1.0, default is 0.25).
    public func setConfidenceThreshold(_ confidence: Double) {
      guard validateUnitRange(confidence, name: "Confidence threshold") else { return }
      sliderConf.value = Float(confidence)
      renderThresholdLabels()
      (videoCapture.predictor as? BasePredictor)?.setConfidenceThreshold(confidence: confidence)
    }

    /// Gets the current confidence threshold.
    /// - Returns: The current confidence threshold value.
    public func getConfidenceThreshold() -> Double { Double(sliderConf.value) }

    /// Sets the IoU (Intersection over Union) threshold for non-maximum suppression.
    /// - Parameter iou: The IoU threshold value (0.0 to 1.0, default is 0.5).
    public func setIouThreshold(_ iou: Double) {
      guard validateUnitRange(iou, name: "IoU threshold") else { return }
      sliderIoU.value = Float(iou)
      renderThresholdLabels()
      (videoCapture.predictor as? BasePredictor)?.setIouThreshold(iou: iou)
    }

    /// Gets the current IoU threshold.
    /// - Returns: The current IoU threshold value.
    public func getIouThreshold() -> Double { Double(sliderIoU.value) }

    /// Sets all thresholds at once.
    /// - Parameters:
    ///   - numItems: The maximum number of items to include.
    ///   - confidence: The confidence threshold value (0.0 to 1.0).
    ///   - iou: The IoU threshold value (0.0 to 1.0).
    public func setThresholds(numItems: Int? = nil, confidence: Double? = nil, iou: Double? = nil) {
      numItems.map { setNumItemsThreshold($0) }
      confidence.map { setConfidenceThreshold($0) }
      iou.map { setIouThreshold($0) }
    }

    func setUpBoundingBoxViews() {
      // External displays are much larger than iPhone screens (< 1000 points in their largest dimension), so their boxes
      // get a font size and line width proportional to the view height
      let viewBounds = self.bounds
      let isExternalDisplay = max(viewBounds.width, viewBounds.height) > 1000
      // Ensure all bounding box views are initialized up to the maximum allowed.
      while boundingBoxViews.count < maxBoundingBoxViews {
        let boxView =
          isExternalDisplay
          ? BoundingBoxView(fontSize: max(24, viewBounds.height * 0.03)) : BoundingBoxView()
        if isExternalDisplay {
          boxView.setLineWidth(max(6, viewBounds.height * 0.005))
        }
        boundingBoxViews.append(boxView)
      }
    }

    private func imageFrameInOverlay(for imageSize: CGSize) -> CGRect {
      aspectFillDisplayRect(
        for: CGRect(x: 0, y: 0, width: 1, height: 1),
        imageSize: imageSize,
        viewSize: bounds.size
      )
    }

    func setupMaskLayerIfNeeded() {
      if maskLayer == nil {
        let layer = CALayer()
        layer.frame = self.overlayLayer.bounds
        layer.name = "maskLayer"
        layer.magnificationFilter = .linear
        layer.minificationFilter = .linear
        self.overlayLayer.addSublayer(layer)
        self.maskLayer = layer
      }
    }

    func setupPoseLayerIfNeeded() {
      if poseLayer == nil {
        let layer = CALayer()
        layer.frame = self.overlayLayer.bounds
        layer.opacity = 0.5
        self.overlayLayer.addSublayer(layer)
        self.poseLayer = layer
      }
    }

    public func resetLayers() {
      removeAllSubLayers(parentLayer: maskLayer)
      removeAllSubLayers(parentLayer: poseLayer)
      removeAllSubLayers(parentLayer: overlayLayer)

      maskLayer = nil
      poseLayer = nil
    }

    func setupSublayers() {
      resetLayers()

      switch task {
      case .segment, .semantic, .depth:
        setupMaskLayerIfNeeded()
      case .pose:
        setupPoseLayerIfNeeded()
      default: break
      }
    }

    func removeAllSubLayers(parentLayer: CALayer?) {
      guard let parentLayer = parentLayer else { return }
      parentLayer.sublayers?.forEach { $0.removeFromSuperlayer() }
      parentLayer.contents = nil
    }

    func showBoxes(predictions: YOLOResult) {
      let maxVisible = min(predictions.boxes.count, 50, boundingBoxViews.count)

      let viewSize = bounds.size
      for i in 0..<maxVisible {
        let prediction = predictions.boxes[i]
        let rect = aspectFillDisplayRect(
          for: prediction.xywhn,
          imageSize: predictions.orig_shape,
          viewSize: viewSize
        )
        showBox(
          at: i,
          className: prediction.cls,
          confidence: CGFloat(prediction.conf),
          color: classColor(prediction.index, colors: predictions.colors),
          frame: rect
        )
      }

      for i in maxVisible..<boundingBoxViews.count {
        boundingBoxViews[i].hide()
      }
    }

    func showOBBs(predictions: YOLOResult) {
      let maxVisible = min(predictions.obb.count, 50, boundingBoxViews.count)

      let viewSize = bounds.size
      for i in 0..<maxVisible {
        let detection = predictions.obb[i]
        let box = detection.box
        let rect = CGRect(
          x: CGFloat(box.cx - box.w / 2),
          y: CGFloat(box.cy - box.h / 2),
          width: CGFloat(box.w),
          height: CGFloat(box.h)
        )
        let frame = aspectFillDisplayRect(
          for: rect,
          imageSize: predictions.orig_shape,
          viewSize: viewSize
        )
        showBox(
          at: i,
          className: detection.cls,
          confidence: CGFloat(detection.confidence),
          color: classColor(detection.index, colors: predictions.colors),
          frame: frame,
          angle: CGFloat(box.angle)
        )
      }

      for i in maxVisible..<boundingBoxViews.count {
        boundingBoxViews[i].hide()
      }
    }

    /// Configures the ith bounding box view with the prediction's color/label/alpha.
    @inline(__always)
    private func showBox(
      at index: Int,
      className: String,
      confidence: CGFloat,
      color: ClassColor,
      frame: CGRect,
      angle: CGFloat? = nil
    ) {
      let label = DetectionLabelStyle.text(className: className, confidence: confidence)
      let alpha = DetectionLabelStyle.alpha(confidence: confidence)
      boundingBoxViews[index].show(
        frame: frame, label: label, color: color, alpha: alpha, angle: angle)
    }

    func removeClassificationLayers() {
      if let sublayers = self.layer.sublayers {
        for layer in sublayers where layer.name == "YOLOOverlayLayer" {
          layer.removeFromSuperlayer()
        }
      }
    }

    /// Hides and clears all built-in prediction overlays (boxes, classification, mask, pose).
    private func clearPredictionOverlays() {
      boundingBoxViews.forEach { $0.hide() }
      removeClassificationLayers()
      maskLayer?.isHidden = true
      maskLayer?.contents = nil
      removeAllSubLayers(parentLayer: poseLayer)
    }

    func overlayYOLOClassificationsCALayer(on view: UIView, result: YOLOResult) {

      removeClassificationLayers()

      let overlayLayer = CALayer()
      overlayLayer.frame = view.bounds
      overlayLayer.name = "YOLOOverlayLayer"

      guard let top1 = result.probs?.top1,
        let top1Conf = result.probs?.top1Conf
      else {
        return
      }

      let color = classColor(result.names.firstIndex(of: top1) ?? 0, colors: result.colors)

      let confidence = CGFloat(top1Conf)
      let labelText = DetectionLabelStyle.text(className: top1, confidence: confidence)

      let textLayer = CATextLayer()

      // Check if this is likely an external display and scale font accordingly
      let viewBounds = self.bounds
      let maxDimension = max(viewBounds.width, viewBounds.height)
      let fontSize: CGFloat

      if maxDimension > 1000 {
        fontSize = max(24, viewBounds.height * 0.03)
      } else {
        fontSize = 18
      }

      DetectionLabelStyle.configure(textLayer, fontSize: fontSize)
      textLayer.string = labelText
      textLayer.foregroundColor = color.textColor.cgColor
      textLayer.backgroundColor = color.color.cgColor
      textLayer.opacity = Float(DetectionLabelStyle.alpha(confidence: confidence))
      let textSize = DetectionLabelStyle.size(for: labelText, fontSize: fontSize)
      textLayer.frame = CGRect(
        x: (viewBounds.width - textSize.width) / 2,
        y: (viewBounds.height - textSize.height) / 2,
        width: textSize.width,
        height: textSize.height
      )

      overlayLayer.addSublayer(textLayer)

      view.layer.addSublayer(overlayLayer)
    }

    private func setupUI() {
      labelName.text = processString(modelName)
      labelName.textAlignment = .center
      labelName.font = UIFont.systemFont(ofSize: 24, weight: .medium)
      labelName.textColor = .white
      labelName.font = UIFont.preferredFont(forTextStyle: .title1)
      self.addSubview(labelName)

      labelFPS.text = String(format: "%.1f FPS - %.1f ms", 0.0, 0.0)
      labelFPS.textAlignment = .center
      labelFPS.textColor = .white
      labelFPS.font = UIFont.preferredFont(forTextStyle: .body)
      self.addSubview(labelFPS)

      labelBreakdown.text = ""
      labelBreakdown.textAlignment = .center
      labelBreakdown.textColor = UIColor.white.withAlphaComponent(0.7)
      labelBreakdown.font = UIFont.preferredFont(forTextStyle: .caption1)
      self.addSubview(labelBreakdown)

      labelSliderNumItems.isHidden = true
      configureSlider(sliderNumItems, min: 1, max: 100, value: Float(defaultMaxDetectionItems))
      sliderNumItems.isHidden = true

      labelSliderConf.font = UIFont.preferredFont(forTextStyle: .subheadline)
      self.addSubview(labelSliderConf)

      configureSlider(sliderConf, min: 0, max: 1, value: 0.25)
      self.addSubview(sliderConf)

      labelSliderIoU.font = UIFont.preferredFont(forTextStyle: .subheadline)
      self.addSubview(labelSliderIoU)

      configureSlider(sliderIoU, min: 0, max: 1, value: Float(defaultIouThreshold))
      self.addSubview(sliderIoU)
      renderThresholdLabels()
      // The threshold labels sit directly on the camera feed, so a soft shadow keeps them legible over bright scenes.
      for label in [labelSliderConf, labelSliderIoU] {
        label.layer.shadowOpacity = 1
        label.layer.shadowRadius = 4
        label.layer.shadowOffset = .zero
      }

      labelZoom.text = "1.00x"
      labelZoom.textColor = .white
      labelZoom.font = UIFont.systemFont(ofSize: 12, weight: .semibold)
      labelZoom.textAlignment = .center
      self.addSubview(labelZoom)

      let config = UIImage.SymbolConfiguration(pointSize: 20, weight: .regular, scale: .default)

      playButton.setImage(UIImage(systemName: "play.fill", withConfiguration: config), for: .normal)
      pauseButton.setImage(
        UIImage(systemName: "pause.fill", withConfiguration: config), for: .normal)
      switchCameraButton = UIButton()
      switchCameraButton.setImage(
        UIImage(systemName: "camera.rotate", withConfiguration: config), for: .normal)
      shareButton.setImage(
        UIImage(systemName: "square.and.arrow.up", withConfiguration: config), for: .normal)
      infoButton.setImage(
        UIImage(systemName: "info.circle", withConfiguration: config), for: .normal)
      infoButton.accessibilityLabel = "Ultralytics"
      playButton.isEnabled = false
      pauseButton.isEnabled = true
      playButton.isHidden = true
      playButton.addTarget(self, action: #selector(playTapped), for: .touchUpInside)
      pauseButton.addTarget(self, action: #selector(pauseTapped), for: .touchUpInside)
      switchCameraButton.addTarget(self, action: #selector(switchCameraTapped), for: .touchUpInside)
      infoButton.addTarget(self, action: #selector(infoTapped), for: .touchUpInside)

      setupToolbar()
      setupLensControl()

      self.addGestureRecognizer(UIPinchGestureRecognizer(target: self, action: #selector(pinch)))
    }

    /// Applies the shared slider styling and wires up `sliderChanged` as the value-changed handler.
    private func configureSlider(_ slider: UISlider, min: Float, max: Float, value: Float) {
      slider.minimumValue = min
      slider.maximumValue = max
      slider.value = value
      slider.minimumTrackTintColor = .white
      slider.maximumTrackTintColor = .systemGray.withAlphaComponent(0.7)
      slider.addTarget(self, action: #selector(sliderChanged), for: .valueChanged)
    }

    /// Configures the toolbar background and adds the play/pause/camera/share/info buttons as subviews.
    private func setupToolbar() {
      toolbar.backgroundColor = .black.withAlphaComponent(0.7)
      [playButton, pauseButton, switchCameraButton, shareButton, infoButton].forEach { button in
        button.tintColor = .white
        toolbar.addSubview(button)
      }
      self.addSubview(toolbar)
    }

    private func setupLensControl() {
      lensControl.isHidden = true
      lensControl.applyCameraStyle()
      lensControl.addTarget(self, action: #selector(lensChanged(_:)), for: .valueChanged)
      self.addSubview(lensControl)

      lensCaptionLabel.isHidden = true
      lensCaptionLabel.textAlignment = .center
      lensCaptionLabel.textColor = UIColor.white.withAlphaComponent(0.78)
      lensCaptionLabel.font = UIFont.systemFont(ofSize: 11, weight: .medium)
      self.addSubview(lensCaptionLabel)

      torchButton.isHidden = true
      torchButton.backgroundColor = UIColor.black.withAlphaComponent(0.38)
      // Capsule, matching the lens pill next to it (UISegmentedControl renders as a capsule).
      torchButton.layer.cornerRadius = 17
      torchButton.addTarget(self, action: #selector(torchTapped), for: .touchUpInside)
      self.addSubview(torchButton)

      torchCaptionLabel.isHidden = true
      torchCaptionLabel.text = "Torch on"
      torchCaptionLabel.textColor = .systemYellow
      torchCaptionLabel.font = UIFont.systemFont(ofSize: 11, weight: .semibold)
      // Shrink rather than truncate when the clamped frame is a few points short (375pt-wide triple-lens phones),
      // mirroring the Flutter row's scale-down behavior.
      torchCaptionLabel.adjustsFontSizeToFitWidth = true
      torchCaptionLabel.minimumScaleFactor = 0.7
      self.addSubview(torchCaptionLabel)
      setTorchUI(on: false)
    }

    public override func layoutSubviews() {
      super.layoutSubviews()
      overlayLayer.frame = bounds
      let isLandscape = bounds.width > bounds.height
      activityIndicator.frame = CGRect(x: center.x - 50, y: center.y - 50, width: 100, height: 100)

      updateLensControlVisibility()

      let width = bounds.width
      let height = bounds.height
      labelName.frame = CGRect(x: 0, y: layoutMargins.top, width: width, height: height * 0.1)
      labelFPS.frame = CGRect(
        x: 0, y: labelName.frame.maxY + 15, width: width, height: height * 0.04)
      labelBreakdown.frame = CGRect(
        x: 0, y: labelFPS.frame.maxY, width: width, height: labelFPS.frame.height * 0.8)
      if isLandscape {
        layoutBottomControls(
          width: width, height: height, sliderX: width * 0.1,
          sliderWidth: min(max(width * 0.28, 220), 300))
      } else {
        layoutBottomControls(width: width, height: height, sliderX: 20, sliderWidth: width * 0.46)
      }

      self.videoCapture.previewLayer?.frame = self.bounds
      pausedImageView?.frame = bounds
      cameraTransitionView?.frame = self.bounds
    }

    public override func didMoveToWindow() {
      super.didMoveToWindow()
      guard window != nil else { return }
      videoCapture.updateVideoOrientation(orientation: currentVideoOrientation())
    }

    /// Lays out the toolbar, the zoom row above it (or the lens controls), then stacks the threshold labels and sliders
    /// upward from that row so they never overlap it; shared between portrait and landscape layouts.
    private func layoutBottomControls(
      width: CGFloat, height: CGFloat, sliderX: CGFloat, sliderWidth: CGFloat
    ) {
      layoutToolbarButtons(width: width, height: height)
      labelZoom.frame = CGRect(
        x: width / 2 - 50, y: toolbar.frame.minY - 26, width: 100, height: 18)
      layoutLensControl(width: width)

      // A floating toolbar leaves the bottom corners free on iPad and Mac, so the sliders sit beside it there.
      let sideMargin: CGFloat = 32
      let sideWidth = toolbar.frame.minX - sideMargin - 24
      let besideToolbar = sideWidth >= 200
      let sliderX = besideToolbar ? sideMargin : sliderX
      let sliderWidth = besideToolbar ? min(sideWidth, 300) : sliderWidth
      let labelHeight = ceil(labelSliderConf.font.lineHeight)
      let sliderHeight: CGFloat = 30
      let iouY = (besideToolbar ? toolbar.frame.maxY : labelZoom.frame.minY - 12) - sliderHeight
      let confY = iouY - labelHeight - 2 - 10 - sliderHeight
      labelSliderConf.frame = CGRect(
        x: sliderX, y: confY - labelHeight - 2, width: sliderWidth, height: labelHeight)
      sliderConf.frame = CGRect(x: sliderX, y: confY, width: sliderWidth, height: sliderHeight)
      labelSliderIoU.frame = CGRect(
        x: sliderX, y: iouY - labelHeight - 2, width: sliderWidth, height: labelHeight)
      sliderIoU.frame = CGRect(x: sliderX, y: iouY, width: sliderWidth, height: sliderHeight)
      renderThresholdLabels()
    }

    /// Threshold name on the left and its value right-aligned at the slider's trailing edge, as in the Flutter showcase.
    private func renderThresholdLabels() {
      for (label, name, value) in [
        (labelSliderConf, "Confidence", sliderConf.value), (labelSliderIoU, "IoU", sliderIoU.value),
      ] {
        let paragraph = NSMutableParagraphStyle()
        paragraph.tabStops = [
          NSTextTab(textAlignment: .right, location: max(label.bounds.width - 1, 0))
        ]
        let text = NSMutableAttributedString(
          string: name + "\t",
          attributes: [
            .foregroundColor: UIColor.white.withAlphaComponent(0.8), .paragraphStyle: paragraph,
          ])
        text.append(
          NSAttributedString(
            string: String(format: "%.2f", value),
            attributes: [
              .foregroundColor: UIColor.white, .paragraphStyle: paragraph,
              .font: UIFont.monospacedDigitSystemFont(
                ofSize: label.font.pointSize, weight: .medium),
            ]))
        label.attributedText = text
      }
    }

    /// Gives every toolbar button an equal slot; play and pause share one because only one of them is visible. The bar
    /// spans a phone's width, and floats as a centered capsule in the roomier windows of iPad and Mac.
    private func layoutToolbarButtons(width: CGFloat, height: CGFloat) {
      let toolBarHeight: CGFloat = 66
      let buttonHeight: CGFloat = toolBarHeight * 0.75
      let buttons =
        toolbar.subviews.compactMap { $0 as? UIButton }.filter {
          $0 !== playButton && $0 !== infoButton
        } + [infoButton]
      let floats =
        traitCollection.horizontalSizeClass == .regular
        && traitCollection.verticalSizeClass == .regular
      let inset: CGFloat = floats ? 8 : 0
      let slot = floats ? 68 : width / CGFloat(buttons.count)
      let barWidth = slot * CGFloat(buttons.count) + inset * 2
      let barHeight = floats ? buttonHeight + inset : toolBarHeight

      toolbar.frame = CGRect(
        x: (width - barWidth) / 2, y: height - barHeight - inset * 3, width: barWidth,
        height: barHeight)
      toolbar.layer.cornerRadius = floats ? barHeight / 2 : 0
      for (index, button) in buttons.enumerated() {
        button.frame = CGRect(
          x: inset + slot * (CGFloat(index) + 0.5) - buttonHeight / 2, y: inset / 2,
          width: buttonHeight, height: buttonHeight)
      }
      playButton.frame = pauseButton.frame
    }

    private func layoutLensControl(width: CGFloat) {
      guard !lensControl.isHidden else { return }
      let controlHeight: CGFloat = 34
      let captionHeight: CGFloat = 14
      let zoomHeight: CGFloat = 18
      let controlWidth = min(CGFloat(lensDevices.count) * 60, width - 40)
      lensControl.frame = CGRect(
        x: (width - controlWidth) / 2,
        y: toolbar.frame.minY - controlHeight - 14,
        width: controlWidth,
        height: controlHeight
      )
      // Torch chip sits directly right of the centered lens pill, with its "Torch on" note beside it —
      // mirrors the Flutter showcase layout (`yolo-flutter-app/lib/widgets/lens_picker.dart`).
      torchButton.frame = CGRect(
        x: lensControl.frame.maxX + 6,
        y: lensControl.frame.minY,
        width: 41,
        height: controlHeight
      )
      let captionX = torchButton.frame.maxX + 6
      torchCaptionLabel.frame = CGRect(
        x: captionX,
        y: lensControl.frame.minY,
        width: min(60, max(0, width - captionX)),
        height: controlHeight
      )
      lensCaptionLabel.frame = CGRect(
        x: 20,
        y: lensControl.frame.minY - captionHeight - 4,
        width: width - 40,
        height: captionHeight
      )
      labelZoom.frame = CGRect(
        x: center.x - 50,
        y: lensCaptionLabel.frame.minY - zoomHeight - 2,
        width: 100,
        height: zoomHeight
      )
    }

    private func setUpOrientationChangeNotification() {
      NotificationCenter.default.addObserver(
        self, selector: #selector(orientationDidChange),
        name: UIDevice.orientationDidChangeNotification, object: nil)
    }

    @objc func orientationDidChange() {
      videoCapture.updateVideoOrientation(orientation: currentVideoOrientation())
    }

    private func currentVideoOrientation() -> AVCaptureVideoOrientation {
      if window?.screen != UIScreen.main {
        return AVCaptureVideoOrientation(UIDevice.current.orientation)
          ?? videoCapture.previewLayer?.connection?.videoOrientation
          ?? .portrait
      }

      if let interfaceOrientation = window?.windowScene?.interfaceOrientation,
        let videoOrientation = AVCaptureVideoOrientation(interfaceOrientation)
      {
        return videoOrientation
      }

      if let videoOrientation = videoCapture.previewLayer?.connection?.videoOrientation {
        return videoOrientation
      }

      return AVCaptureVideoOrientation(UIDevice.current.orientation) ?? .portrait
    }

    @objc public func sliderChanged(_ sender: Any) {
      guard let slider = sender as? UISlider else { return }
      let predictor = videoCapture.predictor as? BasePredictor

      if slider === sliderNumItems {
        let numItems = Int(sliderNumItems.value)
        predictor?.setNumItemsThreshold(numItems: numItems)
      } else if slider === sliderConf {
        let conf = Double(round(100 * sliderConf.value)) / 100
        renderThresholdLabels()
        predictor?.setConfidenceThreshold(confidence: conf)
      } else if slider === sliderIoU {
        let iou = Double(round(100 * sliderIoU.value)) / 100
        renderThresholdLabels()
        predictor?.setIouThreshold(iou: iou)
      }
    }

    /// Update thresholds programmatically (for external display sync).
    public func updateThresholds(conf: Double, iou: Double, numItems: Int) {
      sliderConf.value = Float(conf)
      sliderIoU.value = Float(iou)
      sliderNumItems.value = Float(numItems)
      renderThresholdLabels()

      if let predictor = videoCapture.predictor as? BasePredictor {
        predictor.setConfidenceThreshold(confidence: conf)
        predictor.setIouThreshold(iou: iou)
        predictor.setNumItemsThreshold(numItems: numItems)
      }
    }

    @objc func pinch(_ pinch: UIPinchGestureRecognizer) {
      guard let device = videoCapture.captureDevice else { return }

      // Return zoom value between the minimum and maximum zoom values
      func minMaxZoom(_ factor: CGFloat) -> CGFloat {
        return min(
          min(max(factor, minimumZoom), maximumZoom), device.activeFormat.videoMaxZoomFactor)
      }

      func update(scale factor: CGFloat) {
        do {
          try device.lockForConfiguration()
          defer {
            device.unlockForConfiguration()
          }
          device.videoZoomFactor = factor
        } catch {
          YOLOLog.error("Zoom configuration failed: \(error.localizedDescription)")
        }
      }

      let newScaleFactor = minMaxZoom(pinch.scale * lastZoomFactor)
      switch pinch.state {
      case .began, .changed:
        update(scale: newScaleFactor)
        self.labelZoom.text = zoomLabelText(rawZoomFactor: newScaleFactor, device: device)
        updateSelectedLens(rawZoomFactor: newScaleFactor, device: device)
        self.labelZoom.font = UIFont.systemFont(ofSize: 12, weight: .semibold)
      case .ended:
        lastZoomFactor = minMaxZoom(newScaleFactor)
        update(scale: lastZoomFactor)
        updateSelectedLens(rawZoomFactor: lastZoomFactor, device: device)
        self.labelZoom.font = UIFont.systemFont(ofSize: 12, weight: .semibold)
      default: break
      }
    }

    /// Turns the torch on/off and returns the actual resulting state (`false` when the active device has no torch or
    /// configuration fails), keeping the torch chip in sync with the hardware.
    @discardableResult
    public func setTorchMode(_ enabled: Bool) -> Bool {
      var on = false
      defer { setTorchUI(on: on) }
      guard let device = videoCapture.captureDevice, device.hasTorch else { return false }

      do {
        try device.lockForConfiguration()
        defer {
          device.unlockForConfiguration()
        }

        if enabled {
          try device.setTorchModeOn(level: AVCaptureDevice.maxAvailableTorchLevel)
        } else {
          device.torchMode = .off
        }
        on = device.torchMode == .on
        return on
      } catch {
        YOLOLog.error("Torch configuration failed: \(error.localizedDescription)")
        return false
      }
    }

    @objc private func torchTapped() {
      selection.selectionChanged()
      setTorchMode(!isTorchOn)
    }

    /// Syncs the torch chip and its "Torch on" note to the given state, matching the Flutter showcase torch chip.
    /// 13pt is the SF Symbols font size whose rendered bolt matches Flutter's 17pt icon box.
    private func setTorchUI(on: Bool) {
      isTorchOn = on
      let config = UIImage.SymbolConfiguration(pointSize: 13, weight: .regular, scale: .default)
      torchButton.setImage(
        UIImage(systemName: on ? "bolt.fill" : "bolt.slash.fill", withConfiguration: config),
        for: .normal)
      torchButton.tintColor = on ? .systemYellow : .white
      torchButton.accessibilityLabel = on ? "Turn torch off" : "Turn torch on"
      torchCaptionLabel.isHidden = torchButton.isHidden || !on
    }

    @objc func playTapped() {
      selection.selectionChanged()
      resume()
    }

    @objc func pauseTapped() {
      selection.selectionChanged()
      playButton.isEnabled = false
      pauseButton.isEnabled = false
      // Stopping the capture session turns the hardware torch off; keep the chip truthful.
      setTorchUI(on: false)
      videoCapture.capturePhoto { [weak self] image, result in
        self?.videoCapture.stop()
        if let result {
          self?.onPredict(result: result)
        }
        self?.pausedShareImage = image
        self?.showPausedImage(image)
        self?.playButton.isEnabled = true
        self?.playButton.isHidden = false
        self?.pauseButton.isHidden = true
      }
    }

    @objc func switchCameraTapped() {
      selection.selectionChanged()
      pausedShareImage = nil
      removePausedImage()

      let currentPosition = videoCapture.captureDevice?.position ?? .back
      let nextCameraPosition: AVCaptureDevice.Position = currentPosition == .back ? .front : .back
      let newCameraDevice =
        nextCameraPosition == .back
        ? captureDevices(position: .back).first { $0.deviceType == .builtInWideAngleCamera }
          ?? nextCaptureDevice(after: videoCapture.captureDevice)
        : bestCaptureDevice(position: nextCameraPosition)
      guard let newCameraDevice else { return }
      switchToCamera(newCameraDevice)
    }

    @objc private func lensChanged(_ sender: UISegmentedControl) {
      selection.selectionChanged()
      guard sender.selectedSegmentIndex >= 0,
        sender.selectedSegmentIndex < lensDevices.count
      else {
        return
      }
      switchToCamera(lensDevices[sender.selectedSegmentIndex])
    }

    @objc private func infoTapped() {
      selection.selectionChanged()
      guard let viewController = nearestViewController() else { return }

      let infoViewController = YOLOInfoViewController()
      let navigationController = UINavigationController(rootViewController: infoViewController)
      navigationController.modalPresentationStyle = .pageSheet
      if #available(iOS 15.0, *), let sheet = navigationController.sheetPresentationController {
        sheet.detents = [.medium(), .large()]
        sheet.prefersGrabberVisible = true
        sheet.prefersScrollingExpandsWhenScrolledToEdge = true
      }
      viewController.present(navigationController, animated: true)
    }

    private func nearestViewController() -> UIViewController? {
      var responder: UIResponder? = self
      while let currentResponder = responder {
        if let viewController = currentResponder as? UIViewController {
          return viewController
        }
        responder = currentResponder.next
      }
      return nil
    }

    private func switchToCamera(_ device: AVCaptureDevice) {
      guard !cameraSwitchInProgress else { return }
      let changesPosition = videoCapture.captureDevice?.position != device.position
      cameraSwitchInProgress = true
      setCameraControlsEnabled(false)
      if changesPosition {
        showCameraTransition()
      }

      videoCapture.selectCaptureDevice(device, videoOrientation: currentVideoOrientation()) {
        [weak self] success in
        guard let self else { return }

        self.cameraSwitchInProgress = false
        self.setCameraControlsEnabled(true)
        if changesPosition {
          self.hideCameraTransition()
        }

        guard success else {
          self.updateLensControl()
          return
        }

        let activeDevice = self.videoCapture.captureDevice ?? device
        self.selectedLensDeviceID = device.position == .back ? device.uniqueID : nil
        let rawZoomFactor =
          zoomFactor(for: device, on: activeDevice)
          ?? min(max(activeDevice.videoZoomFactor, self.minimumZoom), self.maximumZoom)
        self.lastZoomFactor = rawZoomFactor
        self.labelZoom.text = self.zoomLabelText(rawZoomFactor: rawZoomFactor, device: activeDevice)
        // Switching the camera input drops the torch (the new device may not have one); sync the chip
        // with the actual hardware state so it never reads stale.
        self.setTorchUI(on: activeDevice.torchMode == .on)
        self.updateLensControl()
      }
    }

    private func showCameraTransition() {
      cameraTransitionView?.removeFromSuperview()

      let transitionView = UIView(frame: bounds)
      transitionView.isUserInteractionEnabled = false
      transitionView.backgroundColor = .black

      if let snapshot = snapshotView(afterScreenUpdates: false) {
        snapshot.frame = transitionView.bounds
        transitionView.addSubview(snapshot)
      }

      let blurView = UIVisualEffectView(effect: UIBlurEffect(style: .systemUltraThinMaterialDark))
      blurView.frame = transitionView.bounds
      blurView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
      transitionView.addSubview(blurView)

      addSubview(transitionView)  // top of the hierarchy: cover the whole HUD (labels, sliders, toolbar) uniformly
      cameraTransitionView = transitionView
    }

    private func hideCameraTransition() {
      guard let transitionView = cameraTransitionView else { return }
      cameraTransitionView = nil
      UIView.animate(
        withDuration: 0.18,
        delay: 0.06,
        options: [.beginFromCurrentState, .curveEaseOut]
      ) {
        transitionView.alpha = 0
      } completion: { _ in
        transitionView.removeFromSuperview()
      }
    }

    private func setCameraControlsEnabled(_ isEnabled: Bool) {
      switchCameraButton.isEnabled = isEnabled
      lensControl.isEnabled = isEnabled
      UIView.animate(withDuration: 0.12) {
        self.switchCameraButton.alpha = isEnabled ? 1 : 0.45
        self.lensControl.alpha = isEnabled ? 1 : 0.55
      }
    }

    private func updateLensControl() {
      let currentDevice = videoCapture.captureDevice
      let position = currentDevice?.position ?? .back
      lensDevices =
        position == .front ? currentDevice.map { [$0] } ?? [] : captureDevices(position: position)
      if let selectedLensDeviceID,
        !lensDevices.contains(where: { $0.uniqueID == selectedLensDeviceID })
      {
        self.selectedLensDeviceID = nil
      }
      if position == .back, let currentDevice, selectedLensDeviceID == nil {
        selectedLensDeviceID =
          lensDevice(
            rawZoomFactor: currentDevice.videoZoomFactor, device: currentDevice)?.uniqueID
      }
      lensControl.removeAllSegments()

      for (index, device) in lensDevices.enumerated() {
        lensControl.insertSegment(withTitle: lensTitle(for: device), at: index, animated: false)
      }

      let selectedDeviceID = selectedLensDeviceID ?? currentDevice?.uniqueID
      lensControl.selectedSegmentIndex =
        lensDevices.firstIndex { $0.uniqueID == selectedDeviceID }
        ?? UISegmentedControl.noSegment
      lensCaptionLabel.text = selectedLensDevice().map { lensCaption(for: $0) }
      updateLensControlVisibility()
      setNeedsLayout()
    }

    private func updateLensControlVisibility() {
      lensControl.isHidden = switchCameraButton.isHidden || lensDevices.isEmpty
      lensCaptionLabel.isHidden = lensControl.isHidden
      // Hide the torch chip when the active device has no torch (e.g. front camera) — a visible chip
      // that can't do anything reads as broken.
      torchButton.isHidden = lensControl.isHidden || videoCapture.captureDevice?.hasTorch != true
      torchCaptionLabel.isHidden = torchButton.isHidden || !isTorchOn
    }

    private func lensTitle(for device: AVCaptureDevice) -> String {
      if device.position == .front {
        return "1"
      }

      switch device.deviceType {
      case .builtInUltraWideCamera, .builtInWideAngleCamera, .builtInTelephotoCamera:
        if let displayZoomFactor = displayZoomFactor(
          for: device, activeDevice: videoCapture.captureDevice)
        {
          return zoomTitle(displayZoomFactor)
        }
        return fallbackLensTitle(for: device)
      default: return device.localizedName
      }
    }

    private func fallbackLensTitle(for device: AVCaptureDevice) -> String {
      switch device.deviceType {
      case .builtInUltraWideCamera: return "0.5"
      case .builtInWideAngleCamera: return "1"
      case .builtInTelephotoCamera: return "2"
      default: return device.localizedName
      }
    }

    private func zoomTitle(_ zoomFactor: CGFloat) -> String {
      let roundedZoom = (zoomFactor * 10).rounded() / 10
      return roundedZoom.truncatingRemainder(dividingBy: 1) == 0
        ? String(format: "%.0f", roundedZoom)
        : String(format: "%.1f", roundedZoom)
    }

    private func zoomLabelText(rawZoomFactor: CGFloat, device: AVCaptureDevice) -> String {
      String(format: "%.2fx", displayZoomFactor(rawZoomFactor, for: device))
    }

    private func selectedLensDevice() -> AVCaptureDevice? {
      guard let selectedLensDeviceID else { return videoCapture.captureDevice }
      return lensDevices.first { $0.uniqueID == selectedLensDeviceID } ?? videoCapture.captureDevice
    }

    private func updateSelectedLens(rawZoomFactor: CGFloat, device: AVCaptureDevice) {
      guard device.position == .back else {
        selectedLensDeviceID = nil
        return
      }

      guard let selectedLens = lensDevice(rawZoomFactor: rawZoomFactor, device: device) else {
        return
      }

      selectedLensDeviceID = selectedLens.uniqueID
      lensControl.selectedSegmentIndex =
        lensDevices.firstIndex { $0.uniqueID == selectedLens.uniqueID }
        ?? UISegmentedControl.noSegment
      lensCaptionLabel.text = lensCaption(for: selectedLens)
    }

    private func lensDevice(rawZoomFactor: CGFloat, device: AVCaptureDevice) -> AVCaptureDevice? {
      let lensZooms = lensDevices.compactMap { lens -> (device: AVCaptureDevice, zoom: CGFloat)? in
        guard lens.position == .back, physicalLensTypes.contains(lens.deviceType),
          let zoom = zoomFactor(for: lens, on: device)
        else {
          return nil
        }
        return (lens, zoom)
      }.sorted { $0.zoom < $1.zoom }

      return lensZooms.last(where: { rawZoomFactor >= $0.zoom - 0.01 })?.device
        ?? lensZooms.first?.device
    }

    private func lensCaption(for device: AVCaptureDevice) -> String {
      if device.position == .front {
        return "Front camera"
      }

      switch device.deviceType {
      case .builtInUltraWideCamera: return "Ultra wide camera"
      case .builtInWideAngleCamera: return "Wide camera"
      case .builtInTelephotoCamera: return "Telephoto camera"
      default: return device.localizedName
      }
    }

    public func capturePhoto(completion: @escaping (UIImage?) -> Void) {
      if let pausedShareImage, !videoCapture.captureSession.isRunning {
        completion(renderShareImage(pausedShareImage))
        return
      }

      videoCapture.capturePhoto { [weak self] image, result in
        guard let self, let image else {
          completion(nil)
          return
        }
        if let result {
          self.onPredict(result: result)
        }
        completion(self.renderShareImage(image))
      }
    }

    private func renderShareImage(_ image: UIImage) -> UIImage? {
      if pausedImageView != nil {
        UIGraphicsBeginImageContextWithOptions(bounds.size, true, 0.0)
        drawHierarchy(in: bounds, afterScreenUpdates: true)
        let snapshot = UIGraphicsGetImageFromCurrentImageContext()
        UIGraphicsEndImageContext()
        return snapshot
      }
      guard let previewLayer = videoCapture.previewLayer else { return image }

      let imageView = UIImageView(image: image)
      imageView.contentMode = .scaleAspectFill
      imageView.frame = bounds
      let imageLayer = imageView.layer
      layer.insertSublayer(imageLayer, above: previewLayer)

      // The frozen frame now covers the preview layer and every overlay nested inside it (boxes, mask,
      // pose). Lift those overlays just above the frozen frame — still below the view's controls, matching
      // the live z-order — so `drawHierarchy` captures them, then restore them after the snapshot.
      let overlays = previewLayer.sublayers ?? []
      var aboveLayer: CALayer = imageLayer
      for overlay in overlays {
        layer.insertSublayer(overlay, above: aboveLayer)
        aboveLayer = overlay
      }

      UIGraphicsBeginImageContextWithOptions(bounds.size, true, 0.0)
      drawHierarchy(in: bounds, afterScreenUpdates: true)
      let snapshot = UIGraphicsGetImageFromCurrentImageContext()
      UIGraphicsEndImageContext()

      imageLayer.removeFromSuperlayer()
      overlays.forEach { previewLayer.addSublayer($0) }
      return snapshot
    }

    private func showPausedImage(_ image: UIImage?) {
      removePausedImage()
      guard let image, let previewLayer = videoCapture.previewLayer else { return }
      let imageView = UIImageView(image: image)
      imageView.contentMode = .scaleAspectFill
      imageView.clipsToBounds = true
      imageView.frame = bounds
      layer.insertSublayer(imageView.layer, above: previewLayer)
      pausedImageView = imageView

      pausedOverlays = previewLayer.sublayers ?? []
      var aboveLayer = imageView.layer
      for overlay in pausedOverlays {
        layer.insertSublayer(overlay, above: aboveLayer)
        aboveLayer = overlay
      }
    }

    private func removePausedImage() {
      pausedImageView?.layer.removeFromSuperlayer()
      if let previewLayer = videoCapture.previewLayer {
        pausedOverlays.forEach { previewLayer.addSublayer($0) }
      }
      pausedImageView = nil
      pausedOverlays.removeAll()
    }

    public func setInferenceFlag(ok: Bool) {
      videoCapture.inferenceOK = ok
    }
  }
#endif

public func processString(_ input: String) -> String {
  var output = input.replacingOccurrences(
    of: "yolo",
    with: "YOLO",
    options: .caseInsensitive,
    range: nil
  )

  output = output.replacingOccurrences(
    of: "obb",
    with: "OBB",
    options: .caseInsensitive,
    range: nil
  )

  guard !output.isEmpty else {
    return output
  }

  let first = output[output.startIndex]
  let firstUppercased = String(first).uppercased()

  if String(first) != firstUppercased {
    output = firstUppercased + output.dropFirst()
  }

  return output
}

extension UISegmentedControl {
  /// Camera HUD segment style shared by the lens picker and host controls such as the app's model sizes.
  public func applyCameraStyle() {
    backgroundColor = UIColor.black.withAlphaComponent(0.38)
    selectedSegmentTintColor = UIColor.white.withAlphaComponent(0.18)
    setTitleTextAttributes(
      [.foregroundColor: UIColor.white, .font: UIFont.systemFont(ofSize: 13, weight: .semibold)],
      for: .normal)
    setTitleTextAttributes(
      [
        .foregroundColor: UIColor.systemYellow, .font: UIFont.systemFont(ofSize: 13, weight: .bold),
      ],
      for: .selected)
  }
}

// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  YOLOVisionApp is the native visionOS 27+ entry point for Ultralytics YOLO. It shares the exact same
//  UltralyticsYOLO SDK, RemoteModels registry, and ModelCacheManager / ModelDownloadManager as the iOS and Mac app,
//  presenting all seven tasks in a volumetric RealityKit stage with floating glass ornaments.

#if os(visionOS)
  import AVFoundation
  import CoreImage
  import Observation
  import PhotosUI
  import SwiftUI
  import UltralyticsYOLO
  import UniformTypeIdentifiers

  #if canImport(ScreenCaptureKit)
    import ScreenCaptureKit
  #endif

  @main
  struct YOLOVisionApp: App {
    @State private var controller = VisionModelController()

    var body: some Scene {
      WindowGroup {
        VisionContentView(controller: controller)
          .onOpenURL { url in controller.importModel(from: url) }
      }
      .windowStyle(.volumetric)
      .defaultSize(width: 1.15, height: 0.74, depth: 0.45, in: .meters)
    }
  }

  private struct VisionContentView: View {
    @Bindable var controller: VisionModelController
    @State private var showModelPicker = false
    @State private var showThresholds = false
    @State private var showPasteURL = false
    @State private var pastedURL = ""
    @State private var selectedPhotoItem: PhotosPickerItem?

    var body: some View {
      SpatialStageView(controller: controller)
        .onDrop(of: [.image, .movie], isTargeted: nil) { providers in
          controller.handleDrop(providers)
        }
        .ornament(attachmentAnchor: .scene(.topFront)) {
          topOrnament
        }
        .ornament(attachmentAnchor: .scene(.bottomFront)) {
          bottomOrnament
        }
        .onChange(of: selectedPhotoItem) { _, item in
          guard let item else { return }
          Task { await controller.loadPickedMedia(item) }
        }
        .alert("Import from Ultralytics Platform", isPresented: $showPasteURL) {
          TextField("https://platform.ultralytics.com/deploy/mobile/...", text: $pastedURL)
          Button("Cancel", role: .cancel) { pastedURL = "" }
          Button("Import") {
            let trimmed = pastedURL.trimmingCharacters(in: .whitespacesAndNewlines)
            pastedURL = ""
            if let url = URL(string: trimmed) { controller.importModel(from: url) }
          }
        } message: {
          Text("Paste a Platform mobile export link to download a custom model for offline use.")
        }
        .alert(
          controller.pendingImport?.name ?? "Download model",
          isPresented: Binding(
            get: { controller.pendingImport != nil },
            set: { if !$0 { controller.pendingImport = nil } }
          )
        ) {
          Button("Cancel", role: .cancel) { controller.pendingImport = nil }
          Button("Download") { controller.confirmPendingImport() }
        } message: {
          if let model = controller.pendingImport {
            let taskName =
              appTasks.first { String(describing: $0.yoloTask) == model.task }?.name ?? model.task
            Text(
              "\(taskName) · \(ByteCountFormatter.string(fromByteCount: model.size, countStyle: .file))\nDownload for offline use?"
            )
          }
        }
        .alert(
          "Ultralytics YOLO",
          isPresented: Binding(
            get: { controller.alertMessage != nil },
            set: { if !$0 { controller.alertMessage = nil } }
          )
        ) {
          Button("OK", role: .cancel) { controller.alertMessage = nil }
        } message: {
          Text(controller.alertMessage ?? "")
        }
        .task { controller.startIfNeeded() }
    }

    private var topOrnament: some View {
      HStack(spacing: 14) {
        Button {
          showModelPicker.toggle()
        } label: {
          VStack(spacing: 2) {
            Text(controller.eyebrowText)
              .font(.system(size: 11, weight: .semibold))
              .foregroundStyle(.secondary)
              .tracking(0.8)
              .lineLimit(1)
              .fixedSize(horizontal: true, vertical: false)
            HStack(spacing: 5) {
              Text(controller.currentModelName.isEmpty ? "Models" : controller.currentModelName)
                .font(.system(size: 16, weight: .semibold))
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
              Image(systemName: "chevron.down")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.secondary)
            }
          }
          .padding(.horizontal, 12)
          .padding(.vertical, 6)
        }
        .buttonStyle(.borderless)
        .disabled(controller.isLoadingModel)
        .popover(isPresented: $showModelPicker) {
          VisionModelPickerView(
            controller: controller,
            onDismiss: { showModelPicker = false },
            onPasteLink: {
              showModelPicker = false
              showPasteURL = true
            }
          )
        }

        if controller.isLoadingModel {
          HStack(spacing: 10) {
            ProgressView(value: controller.downloadProgress)
              .progressViewStyle(.linear)
              .frame(width: 90)
            Text(controller.loadingMessage)
              .font(.caption)
              .foregroundStyle(.secondary)
            if controller.canCancelLoad {
              Button("Cancel") { controller.cancelLoading() }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
          }
        } else if !controller.fpsText.isEmpty {
          Divider().frame(height: 26)
          VStack(alignment: .leading, spacing: 1) {
            Text(controller.fpsText)
              .font(.system(size: 13, weight: .semibold).monospacedDigit())
            if !controller.breakdownText.isEmpty {
              Text(controller.breakdownText)
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(.secondary)
            }
          }
        }
      }
      .padding(.horizontal, 16)
      .padding(.vertical, 10)
      .glassBackgroundEffect()
    }

    private var bottomOrnament: some View {
      HStack(spacing: 10) {
        // Quick task switcher chips for one-pinch jumping across all 7 tasks.
        ForEach(appTasks, id: \.name) { task in
          Button(task.shortName) {
            controller.selectTask(task.name)
          }
          .buttonStyle(.bordered)
          .tint(controller.currentTask == task.name ? .blue : nil)
          .controlSize(.small)
          .disabled(controller.isLoadingModel)
        }

        Divider().frame(height: 24)

        // Demo scene switch
        Menu {
          Button("Demo: Street & Bus") { controller.loadDemo(.bus) }
          Button("Demo: Aerial Marina (OBB)") { controller.loadDemo(.boats) }
        } label: {
          Label("Demo", systemImage: "sparkles.rectangle.stack")
        }
        .buttonStyle(.borderless)

        // Photos & Videos picker (supports 2D & Spatial Photos / Videos)
        PhotosPicker(selection: $selectedPhotoItem, matching: .any(of: [.images, .videos])) {
          Label("Library", systemImage: "photo.on.rectangle")
        }
        .buttonStyle(.borderless)

        // Live Persona / External UVC camera
        Button {
          controller.toggleCamera()
        } label: {
          Label(
            controller.source == .camera ? "Stop" : "Camera",
            systemImage: controller.source == .camera ? "video.slash.fill" : "video.fill"
          )
        }
        .buttonStyle(.borderless)
        .tint(controller.source == .camera ? .yellow : nil)

        #if canImport(ScreenCaptureKit)
          Button {
            controller.toggleWindowCapture()
          } label: {
            Label(
              controller.source == .window ? "Stop" : "Window",
              systemImage: controller.source == .window
                ? "rectangle.inset.filled" : "macwindow.on.rectangle"
            )
          }
          .buttonStyle(.borderless)
          .tint(controller.source == .window ? .yellow : nil)
        #endif

        if controller.isLiveSource {
          Button {
            controller.togglePause()
          } label: {
            Image(systemName: controller.isPaused ? "play.fill" : "pause.fill")
          }
          .buttonStyle(.borderless)
        }

        if controller.currentYOLOTask == .depth {
          Divider().frame(height: 24)
          Button {
            controller.showDepthColormap.toggle()
          } label: {
            Label(
              controller.showDepthColormap ? "Photo" : "Depth",
              systemImage: controller.showDepthColormap ? "photo" : "cube.transparent"
            )
          }
          .buttonStyle(.borderless)
        }

        Divider().frame(height: 24)

        Button {
          showThresholds.toggle()
        } label: {
          Image(systemName: "slider.horizontal.3")
        }
        .buttonStyle(.borderless)
        .popover(isPresented: $showThresholds) {
          VStack(alignment: .leading, spacing: 14) {
            Text("Inference & 3D Controls").font(.headline)
            sliderRow(
              "Confidence", value: $controller.confidence, range: 0.05...0.95, format: "%.2f")
            sliderRow("IoU", value: $controller.iou, range: 0.05...0.95, format: "%.2f")
            sliderRow(
              "Max Items",
              value: Binding(
                get: { Double(controller.maxItems) },
                set: { controller.maxItems = Int($0.rounded()) }
              ), range: 1...100, format: "%.0f")
            if controller.currentYOLOTask == .depth {
              sliderRow(
                "3D Relief", value: $controller.reliefDepth, range: 0.04...0.24, format: "%.2fm")
            }
            Button("Reset 3D Angle") { controller.resetViewToken += 1 }
              .buttonStyle(.bordered)
          }
          .padding(18)
          .frame(width: 280)
        }

        if let shareImage = controller.latestResult?.annotatedImage {
          ShareLink(
            item: Image(uiImage: shareImage),
            preview: SharePreview("Ultralytics YOLO", image: Image(uiImage: shareImage))
          ) {
            Image(systemName: "square.and.arrow.up")
          }
          .buttonStyle(.borderless)
        }
      }
      .padding(.horizontal, 16)
      .padding(.vertical, 10)
      .glassBackgroundEffect()
    }

    private func sliderRow(
      _ title: String, value: Binding<Double>, range: ClosedRange<Double>, format: String
    ) -> some View {
      VStack(alignment: .leading, spacing: 4) {
        HStack {
          Text(title).font(.subheadline)
          Spacer()
          Text(String(format: format, value.wrappedValue))
            .font(.subheadline.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        Slider(value: value, in: range)
          .onChange(of: value.wrappedValue) { _, _ in controller.thresholdsDidChange() }
      }
    }
  }

  private struct VisionModelPickerView: View {
    let controller: VisionModelController
    let onDismiss: () -> Void
    let onPasteLink: () -> Void
    @Environment(\.openURL) private var openURL

    var body: some View {
      List {
        Section("Custom") {
          HStack {
            Button {
              onPasteLink()
            } label: {
              Label("Import from Platform URL", systemImage: "link.badge.plus")
            }
            Spacer()
            Button {
              openURL(
                URL(string: "https://docs.ultralytics.com/platform/train/models#export-model")!)
            } label: {
              Image(systemName: "questionmark.circle")
            }
            .buttonStyle(.borderless)
          }
          ForEach(controller.customModels, id: \.identifier) { entry in
            HStack {
              Button {
                onDismiss()
                controller.selectCustomModel(entry)
              } label: {
                HStack {
                  Image(systemName: "checkmark")
                    .opacity(entry.identifier == controller.currentModelIdentifier ? 1 : 0)
                  VStack(alignment: .leading) {
                    Text(entry.displayName)
                    if let task = appTasks.first(where: {
                      String(describing: $0.yoloTask) == entry.task
                    })?.name {
                      Text(task).font(.caption).foregroundStyle(.secondary)
                    }
                  }
                }
              }
              Spacer()
              Button(role: .destructive) {
                controller.removeCustomModel(entry)
              } label: {
                Image(systemName: "trash")
              }
              .buttonStyle(.borderless)
            }
          }
        }

        Section("Official (YOLO26)") {
          ForEach(appTasks, id: \.name) { task in
            let entries = makeModelEntries(for: task.name).filter { entry in
              (remoteModelsInfo[task.name] ?? []).contains {
                $0.modelName.lowercased() == entry.displayName.lowercased()
              }
            }
            HStack {
              Text(task.name)
                .font(.system(size: 14, weight: .medium))
                .frame(width: 78, alignment: .leading)
              ForEach(entries, id: \.identifier) { entry in
                let size = String(entry.displayName.split(separator: "-")[0].suffix(1))
                let selected = entry.identifier == controller.currentModelIdentifier
                let downloaded =
                  entry.isLocalBundle
                  || ModelCacheManager.shared.isModelDownloaded(key: entry.identifier)
                Button(size) {
                  onDismiss()
                  controller.loadModel(entry: entry, forTask: task.name)
                }
                .buttonStyle(.bordered)
                .tint(selected ? .blue : nil)
                .opacity(downloaded || selected ? 1.0 : 0.55)
                .controlSize(.small)
              }
            }
          }
        }
      }
      .frame(width: 390, height: 480)
    }
  }

  // MARK: - VisionModelController

  @Observable
  @MainActor
  final class VisionModelController {
    enum DemoScene: String {
      case bus = "DemoBus"
      case boats = "DemoBoats"
    }

    enum MediaSource: Equatable {
      case demo(DemoScene)
      case photo
      case video
      case camera
      case window
    }

    var currentTask = "Detect"
    var currentModelName = ""
    var currentModelIdentifier = ""
    var isLoadingModel = false
    var downloadProgress: Double = 0
    var loadingMessage = ""
    var canCancelLoad = false
    var fpsText = ""
    var breakdownText = ""
    var displayImage: CGImage?
    var latestResult: YOLOResult?
    var selectedDetectionIndex: Int?
    var source: MediaSource = .demo(.bus)
    var isPaused = false
    var confidence: Double = 0.25
    var iou: Double = 0.50
    var maxItems: Int = 30
    var reliefDepth: Double = 0.12
    var showDepthColormap = false
    var resetViewToken = 0
    var pendingImport: MobileModelImport?
    var alertMessage: String?
    var customModels: [ModelEntry] = ModelCacheManager.shared.customModels

    private var started = false
    private var activePredictor: BasePredictor?
    private var activeLoadingEntry: ModelEntry?
    private var staticCIImage: CIImage?
    private var inferenceInFlight = false
    private var videoPlayer: AVPlayer?
    private var videoOutput: AVPlayerItemVideoOutput?
    private var videoEndObserver: NSObjectProtocol?
    private var videoLoopTask: Task<Void, Never>?
    private var cameraBridge: VisionCameraBridge?
    #if canImport(ScreenCaptureKit)
      private var windowBridge: VisionWindowCaptureBridge?
    #endif
    private let ciContext = CIContext()

    var currentYOLOTask: YOLOTask {
      appTasks.first { $0.name == currentTask }?.yoloTask ?? .detect
    }

    var isLiveSource: Bool {
      source == .video || source == .camera || source == .window
    }

    var eyebrowText: String {
      let entry = customModels.first { $0.identifier == currentModelIdentifier }
      let isCustom = entry?.installedExtension != nil
      let isCoreAI = (entry?.installedExtension ?? remoteModelExtension) == "aimodel"
      return "\(currentTask)\(isCustom ? " · Custom" : "")\(isCoreAI ? " · Core AI" : " · Core ML")"
        .uppercased()
    }

    func startIfNeeded() {
      guard !started else { return }
      started = true
      ModelDownloadManager.shared.progressHandler = { [weak self] progress in
        Task { @MainActor in
          guard let self else { return }
          self.downloadProgress = progress
          self.loadingMessage =
            progress >= 1 ? "Installing..." : "Downloading \(Int(progress * 100))%"
          self.canCancelLoad = progress < 1
        }
      }
      loadDemo(.bus)
      if let saved = customModels.first(where: {
        $0.identifier == UserDefaults.standard.string(forKey: "selectedCustomModel")
      }), let task = appTasks.first(where: { String(describing: $0.yoloTask) == saved.task }) {
        loadModel(entry: saved, forTask: task.name)
      } else {
        let savedTask = UserDefaults.standard.string(forKey: "selectedTask")
        let initialTask = appTasks.first { $0.name == savedTask }?.name ?? "Detect"
        selectTask(initialTask)
      }
    }

    func selectTask(_ taskName: String) {
      let entries = makeModelEntries(for: taskName)
      guard let first = entries.first else { return }
      if taskName == "OBB", source == .demo(.bus) {
        loadDemo(.boats)
      } else if taskName != "OBB", source == .demo(.boats) {
        loadDemo(.bus)
      }
      loadModel(entry: first, forTask: taskName)
    }

    func selectCustomModel(_ entry: ModelEntry) {
      guard
        let task = appTasks.first(where: { String(describing: $0.yoloTask) == entry.task })?.name
      else { return }
      loadModel(entry: entry, forTask: task)
    }

    func removeCustomModel(_ entry: ModelEntry) {
      do {
        try ModelCacheManager.shared.removeCustomModel(entry)
        customModels = ModelCacheManager.shared.customModels
        if currentModelIdentifier == entry.identifier { selectTask(currentTask) }
      } catch { alertMessage = error.localizedDescription }
    }

    func loadModel(entry: ModelEntry, forTask taskName: String) {
      guard !isLoadingModel else { return }
      isLoadingModel = true
      activeLoadingEntry = entry
      downloadProgress = 0
      selectedDetectionIndex = nil

      let yoloTask = appTasks.first { $0.name == taskName }?.yoloTask ?? .detect
      if let localURL = localModelURL(for: entry, taskName: taskName) {
        canCancelLoad = false
        loadingMessage = "Loading \(processString(entry.displayName))..."
        loadPredictor(at: localURL, entry: entry, taskName: taskName, yoloTask: yoloTask)
      } else if let remoteURL = entry.remoteURL {
        canCancelLoad = true
        loadingMessage = "Downloading \(processString(entry.displayName))..."
        ModelCacheManager.shared.loadModel(
          from: remoteURL.lastPathComponent, remoteURL: remoteURL, key: entry.identifier
        ) { [weak self] success, key in
          Task { @MainActor in
            guard let self else { return }
            guard success else {
              self.finishLoad(success: false, entry: entry, taskName: taskName, predictor: nil)
              return
            }
            let url = ModelCacheManager.shared.modelURL(for: key)
            self.loadingMessage = "Loading \(processString(entry.displayName))..."
            self.canCancelLoad = false
            self.loadPredictor(at: url, entry: entry, taskName: taskName, yoloTask: yoloTask)
          }
        }
      } else {
        finishLoad(success: false, entry: entry, taskName: taskName, predictor: nil)
      }
    }

    private func loadPredictor(
      at url: URL, entry: ModelEntry, taskName: String, yoloTask: YOLOTask
    ) {
      BasePredictor.create(
        for: yoloTask, modelURL: url, isRealTime: false, numItemsThreshold: maxItems
      ) { [weak self] result in
        Task { @MainActor in
          guard let self else { return }
          switch result {
          case .success(let predictor):
            predictor.setConfidenceThreshold(confidence: self.confidence)
            predictor.setIouThreshold(iou: self.iou)
            predictor.setNumItemsThreshold(numItems: self.maxItems)
            self.finishLoad(success: true, entry: entry, taskName: taskName, predictor: predictor)
          case .failure(let error):
            self.alertMessage = "Failed to load \(entry.displayName): \(error.localizedDescription)"
            self.finishLoad(success: false, entry: entry, taskName: taskName, predictor: nil)
          }
        }
      }
    }

    private func finishLoad(
      success: Bool, entry: ModelEntry, taskName: String, predictor: BasePredictor?
    ) {
      isLoadingModel = false
      activeLoadingEntry = nil
      canCancelLoad = false
      downloadProgress = 0
      loadingMessage = ""
      if success, let predictor {
        activePredictor = predictor
        currentTask = taskName
        currentModelName =
          entry.installedURL == nil ? processString(entry.displayName) : entry.displayName
        currentModelIdentifier = entry.identifier
        UserDefaults.standard.set(taskName, forKey: "selectedTask")
        UserDefaults.standard.set(
          entry.installedURL == nil ? nil : entry.identifier, forKey: "selectedCustomModel")
        runOnCurrentStaticFrame()
      }
    }

    func cancelLoading() {
      guard isLoadingModel, let entry = activeLoadingEntry else { return }
      if !entry.isLocalBundle { ModelDownloadManager.shared.cancelDownload(key: entry.identifier) }
      isLoadingModel = false
      activeLoadingEntry = nil
      canCancelLoad = false
    }

    func thresholdsDidChange() {
      activePredictor?.setConfidenceThreshold(confidence: confidence)
      activePredictor?.setIouThreshold(iou: iou)
      activePredictor?.setNumItemsThreshold(numItems: maxItems)
      runOnCurrentStaticFrame()
    }

    // MARK: - Platform Custom Model Import

    func importModel(from url: URL) {
      guard !isLoadingModel else { return }
      isLoadingModel = true
      loadingMessage = "Checking link..."
      Task {
        do {
          let model = try await MobileModelImport.resolve(url)
          isLoadingModel = false
          loadingMessage = ""
          if let installed = customModels.first(where: { $0.identifier == model.exportId }) {
            selectCustomModel(installed)
            return
          }
          pendingImport = model
        } catch {
          isLoadingModel = false
          loadingMessage = ""
          alertMessage = error.localizedDescription
        }
      }
    }

    func confirmPendingImport() {
      guard let model = pendingImport, !isLoadingModel else { return }
      pendingImport = nil
      isLoadingModel = true
      canCancelLoad = true
      loadingMessage = "Downloading \(model.name)..."
      ModelDownloadManager.shared.startDownload(
        url: model.downloadUrl, fileName: "\(model.exportId).zip", key: model.exportId,
        modelImport: model
      ) { [weak self] success, _ in
        Task { @MainActor in
          guard let self else { return }
          self.isLoadingModel = false
          self.canCancelLoad = false
          guard success else {
            self.alertMessage = "Download failed. Check your connection and try a new link."
            return
          }
          do {
            try ModelCacheManager.shared.saveCustomModel(model.entry)
            self.customModels = ModelCacheManager.shared.customModels
            self.selectCustomModel(model.entry)
          } catch { self.alertMessage = error.localizedDescription }
        }
      }
    }

    // MARK: - Input Sources

    func loadDemo(_ demo: DemoScene) {
      stopLiveStreams()
      source = .demo(demo)
      guard let url = Bundle.main.url(forResource: demo.rawValue, withExtension: "jpg"),
        let uiImage = UIImage(contentsOfFile: url.path)
      else { return }
      setStaticImage(uiImage)
    }

    func loadPickedMedia(_ item: PhotosPickerItem) async {
      if let data = try? await item.loadTransferable(type: Data.self),
        let uiImage = UIImage(data: data)
      {
        stopLiveStreams()
        source = .photo
        setStaticImage(uiImage)
        return
      }
      if let movie = try? await item.loadTransferable(type: PickedMovie.self) {
        startVideo(url: movie.url)
      }
    }

    func handleDrop(_ providers: [NSItemProvider]) -> Bool {
      guard let provider = providers.first else { return false }
      if provider.hasItemConformingToTypeIdentifier(UTType.movie.identifier) {
        provider.loadFileRepresentation(forTypeIdentifier: UTType.movie.identifier) {
          [weak self] url, _ in
          guard let url else { return }
          let copy = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension(url.pathExtension)
          try? FileManager.default.copyItem(at: url, to: copy)
          Task { @MainActor in self?.startVideo(url: copy) }
        }
        return true
      }
      if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
        provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) {
          [weak self] data, _ in
          guard let data, let image = UIImage(data: data) else { return }
          Task { @MainActor in
            self?.stopLiveStreams()
            self?.source = .photo
            self?.setStaticImage(image)
          }
        }
        return true
      }
      return false
    }

    func toggleCamera() {
      if source == .camera {
        loadDemo(currentYOLOTask == .obb ? .boats : .bus)
        return
      }
      stopLiveStreams()
      Task { [weak self] in
        let granted = await AVCaptureDevice.requestAccess(for: .video)
        guard let self else { return }
        guard granted else {
          self.alertMessage = "Camera access was denied."
          return
        }
        let bridge = VisionCameraBridge { [weak self] pixelBuffer in
          self?.ingestLivePixelBuffer(pixelBuffer)
        }
        guard bridge.start() else {
          self.alertMessage =
            "No live camera is available here. Connect an external UVC camera or enable your Persona on Apple Vision Pro."
          return
        }
        self.cameraBridge = bridge
        self.source = .camera
        self.isPaused = false
      }
    }

    #if canImport(ScreenCaptureKit)
      func toggleWindowCapture() {
        if source == .window {
          loadDemo(currentYOLOTask == .obb ? .boats : .bus)
          return
        }
        stopLiveStreams()
        let bridge = VisionWindowCaptureBridge(
          onFrame: { [weak self] pixelBuffer in self?.ingestLivePixelBuffer(pixelBuffer) },
          onError: { [weak self] message in
            Task { @MainActor in
              self?.alertMessage = message
              self?.loadDemo(.bus)
            }
          }
        )
        windowBridge = bridge
        source = .window
        isPaused = false
        bridge.presentPicker()
      }
    #endif

    func togglePause() {
      isPaused.toggle()
      if isPaused { videoPlayer?.pause() } else { videoPlayer?.play() }
    }

    private func startVideo(url: URL) {
      stopLiveStreams()
      source = .video
      isPaused = false
      let item = AVPlayerItem(url: url)
      let output = AVPlayerItemVideoOutput(outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
      ])
      item.add(output)
      let player = AVPlayer(playerItem: item)
      player.actionAtItemEnd = .none
      videoEndObserver = NotificationCenter.default.addObserver(
        forName: AVPlayerItem.didPlayToEndTimeNotification, object: item, queue: .main
      ) { [weak player] _ in
        player?.seek(to: .zero)
        player?.play()
      }
      videoPlayer = player
      videoOutput = output
      player.play()
      videoLoopTask = Task { [weak self] in
        while !Task.isCancelled {
          try? await Task.sleep(for: .milliseconds(33))
          guard let self, !self.isPaused, let output = self.videoOutput else { continue }
          let time = output.itemTime(forHostTime: CACurrentMediaTime())
          if output.hasNewPixelBuffer(forItemTime: time),
            let buffer = output.pixelBufferAndDisplayTime(forItemTime: time).pixelBuffer
          {
            buffer.withUnsafeBuffer { self.ingestLivePixelBuffer($0) }
          }
        }
      }
    }

    private func stopLiveStreams() {
      videoLoopTask?.cancel()
      videoLoopTask = nil
      if let videoEndObserver {
        NotificationCenter.default.removeObserver(videoEndObserver)
        self.videoEndObserver = nil
      }
      videoPlayer?.pause()
      videoPlayer = nil
      videoOutput = nil
      cameraBridge?.stop()
      cameraBridge = nil
      #if canImport(ScreenCaptureKit)
        windowBridge?.stop()
        windowBridge = nil
      #endif
      isPaused = false
    }

    private func setStaticImage(_ uiImage: UIImage) {
      let ci: CIImage
      if let cgImage = uiImage.cgImage {
        ci = CIImage(cgImage: cgImage).oriented(
          CGImagePropertyOrientation(uiImage.imageOrientation))
      } else if let converted = CIImage(image: uiImage) {
        ci = converted
      } else {
        return
      }
      staticCIImage = ci
      displayImage = ciContext.createCGImage(ci, from: ci.extent)
      selectedDetectionIndex = nil
      runOnCurrentStaticFrame()
    }

    private func runOnCurrentStaticFrame() {
      guard !isLiveSource, let ci = staticCIImage else { return }
      runInference(on: ci, cgImage: displayImage)
    }

    private nonisolated func ingestLivePixelBuffer(_ buffer: CVPixelBuffer) {
      let ci = CIImage(cvPixelBuffer: buffer)
      Task { @MainActor [weak self] in
        guard let self, !self.isPaused, !self.inferenceInFlight else { return }
        let cg = self.ciContext.createCGImage(ci, from: ci.extent)
        self.runInference(on: ci, cgImage: cg)
      }
    }

    private func runInference(on ciImage: CIImage, cgImage: CGImage?) {
      guard let predictor = activePredictor, !inferenceInFlight else { return }
      inferenceInFlight = true
      Task.detached(priority: .userInitiated) {
        let result = predictor.predictOnImage(image: ciImage)
        await MainActor.run { [weak self] in
          guard let self else { return }
          self.inferenceInFlight = false
          if let cgImage { self.displayImage = cgImage }
          self.latestResult = result
          let ms = result.speed * 1000
          let fps = result.speed > 0 ? 1.0 / result.speed : 0
          self.fpsText = String(format: "%.1f FPS · %.1f ms", fps, ms)
          let total = result.preMs + result.inferenceMs + result.postMs
          self.breakdownText =
            total > 0
            ? String(
              format: "%.1f pre · %.1f infer · %.1f post",
              result.preMs, result.inferenceMs, result.postMs)
            : ""
        }
      }
    }
  }

  private struct PickedMovie: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
      FileRepresentation(contentType: .movie) { movie in
        SentTransferredFile(movie.url)
      } importing: { received in
        let copy = FileManager.default.temporaryDirectory
          .appendingPathComponent(UUID().uuidString)
          .appendingPathExtension(received.file.pathExtension)
        try FileManager.default.copyItem(at: received.file, to: copy)
        return Self(url: copy)
      }
    }
  }

  /// Captures frames from Apple Vision Pro's Persona camera or an attached UVC external camera.
  private final class VisionCameraBridge: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
    @unchecked Sendable
  {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "vision-camera-queue")
    private let onFrame: @Sendable (CVPixelBuffer) -> Void

    init(onFrame: @escaping @Sendable (CVPixelBuffer) -> Void) {
      self.onFrame = onFrame
    }

    func start() -> Bool {
      let external = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.external, .builtInWideAngleCamera], mediaType: .video, position: .unspecified
      ).devices.first
      guard let device = external ?? AVCaptureDevice.systemPreferredCamera,
        let input = try? AVCaptureDeviceInput(device: device),
        session.canAddInput(input)
      else { return false }

      let output = AVCaptureVideoDataOutput()
      output.alwaysDiscardsLateVideoFrames = true
      output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
      ]
      output.setSampleBufferDelegate(self, queue: queue)
      guard session.canAddOutput(output) else { return false }

      session.beginConfiguration()
      session.addInput(input)
      session.addOutput(output)
      session.commitConfiguration()
      queue.async { [session] in session.startRunning() }
      return true
    }

    func stop() {
      queue.async { [session] in session.stopRunning() }
    }

    func captureOutput(
      _: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from _: AVCaptureConnection
    ) {
      if let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) { onFrame(buffer) }
    }
  }

  #if canImport(ScreenCaptureKit)
    /// Streams any user-picked visionOS 27 window into the YOLO inference pipeline via ScreenCaptureKit.
    private final class VisionWindowCaptureBridge: NSObject, SCContentSharingPickerObserver,
      SCStreamOutput, @unchecked Sendable
    {
      private let queue = DispatchQueue(label: "vision-window-capture")
      private let onFrame: @Sendable (CVPixelBuffer) -> Void
      private let onError: @Sendable (String) -> Void
      private var stream: SCStream?

      init(
        onFrame: @escaping @Sendable (CVPixelBuffer) -> Void,
        onError: @escaping @Sendable (String) -> Void
      ) {
        self.onFrame = onFrame
        self.onError = onError
      }

      @MainActor
      func presentPicker() {
        let picker = SCContentSharingPicker.shared
        picker.add(self)
        picker.isActive = true
        picker.present()
      }

      func stop() {
        SCContentSharingPicker.shared.remove(self)
        let active = stream
        stream = nil
        Task { try? await active?.stopCapture() }
      }

      func contentSharingPicker(_: SCContentSharingPicker, didCancelFor _: SCStream?) {
        onError("Window capture cancelled.")
      }

      func contentSharingPicker(
        _: SCContentSharingPicker, didUpdateWith filter: SCContentFilter, for _: SCStream?
      ) {
        let stream = SCStream(filter: filter, configuration: SCStreamConfiguration(), delegate: nil)
        self.stream = stream
        do {
          try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
          Task {
            do { try await stream.startCapture() } catch {
              self.onError("Window capture failed: \(error.localizedDescription)")
            }
          }
        } catch {
          onError("Window capture failed: \(error.localizedDescription)")
        }
      }

      func contentSharingPickerStartDidFailWithError(_ error: any Error) {
        onError("Window capture failed: \(error.localizedDescription)")
      }

      func stream(
        _: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType
      ) {
        guard type == .screen, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
          return
        }
        onFrame(buffer)
      }
    }
  #endif
#endif

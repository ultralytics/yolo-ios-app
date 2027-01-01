// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  YOLOVisionApp is the native visionOS 27+ entry point for Ultralytics YOLO. It shares the exact same
//  UltralyticsYOLO SDK, RemoteModels registry, and ModelCacheManager / ModelDownloadManager as the iOS and Mac app,
//  presenting all seven tasks in a volumetric RealityKit stage with a labeled glass task rail and minimal ornaments.

import AVFoundation
import CoreImage
import Observation
import PhotosUI
import SwiftUI
import UltralyticsYOLO
import os

/// Shared Core Image context reused by the spatial stage and inference queue.
let visionCIContext = CIContext()

@main
struct YOLOVisionApp: App {
  @State private var controller = VisionModelController()

  var body: some Scene {
    WindowGroup {
      VisionContentView(controller: controller)
        .onOpenURL { controller.handleOpenURL($0) }
    }
    .windowStyle(.volumetric)
    .defaultSize(width: 1.48, height: 0.88, depth: 0.40, in: .meters)
  }
}

private struct VisionContentView: View {
  @Bindable var controller: VisionModelController
  @Environment(\.scenePhase) private var scenePhase
  @State private var showModelPicker = false
  @State private var showSettings = false
  @State private var showPhotoPicker = false
  @State private var showPasteURL = false
  @State private var pastedURL = ""
  @State private var selectedPhotoItem: PhotosPickerItem?

  var body: some View {
    SpatialStageView(controller: controller)
      .ornament(attachmentAnchor: .scene(.leadingFront), contentAlignment: .trailing) {
        taskRailOrnament.padding(.trailing, 14)
      }
      .ornament(attachmentAnchor: .scene(.topFront)) { topOrnament }
      .ornament(attachmentAnchor: .scene(.bottomFront)) { bottomOrnament }
      .photosPicker(
        isPresented: $showPhotoPicker, selection: $selectedPhotoItem,
        matching: .any(of: [.images, .videos])
      )
      .onChange(of: selectedPhotoItem) { _, item in
        guard let item else { return }
        selectedPhotoItem = nil
        Task { await controller.loadPickedMedia(item) }
      }
      .onChange(of: scenePhase) { _, phase in
        if phase == .background { controller.stopLiveStreamsIfNeeded() }
      }
      .onDisappear { controller.stopLiveStreamsIfNeeded() }
      .alert("Import from Ultralytics Platform", isPresented: $showPasteURL) {
        TextField("https://platform.ultralytics.com/deploy/mobile/...", text: $pastedURL)
        Button("Cancel", role: .cancel) { pastedURL = "" }
        Button("Import") {
          let trimmed = pastedURL.trimmingCharacters(in: .whitespacesAndNewlines)
          pastedURL = ""
          if let url = URL(string: trimmed), url.scheme != nil {
            controller.handleOpenURL(url)
          } else {
            controller.alertMessage = "Enter a valid Ultralytics Platform model export URL."
          }
        }
      } message: {
        Text("Paste a Platform mobile export link to download a custom model for offline use.")
      }
      .alert(
        controller.pendingImport?.name ?? "Download model",
        isPresented: Binding(
          get: { controller.pendingImport != nil },
          set: { if !$0 { controller.cancelPendingImport() } }
        )
      ) {
        Button("Cancel", role: .cancel) { controller.cancelPendingImport() }
        Button("Download") { controller.confirmPendingImport() }
      } message: {
        if let model = controller.pendingImport { Text(model.confirmMessage) }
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

  private var taskRailOrnament: some View {
    VStack(alignment: .leading, spacing: 6) {
      if let logo = UIImage(named: "ultralytics_yolo_logotype") {
        Image(uiImage: logo).renderingMode(.template).resizable().scaledToFit()
          .frame(width: 136).foregroundStyle(.white)
          .padding(.horizontal, 14).padding(.top, 10).padding(.bottom, 4)
          .accessibilityLabel("Ultralytics YOLO")
        Divider().frame(width: 136).padding(.horizontal, 14).padding(.bottom, 4)
      }
      ForEach(appTasks, id: \.name) { task in
        let selected = controller.currentTask == task.name
        Button {
          controller.selectTask(task.name)
        } label: {
          HStack(spacing: 12) {
            Image(systemName: task.symbol).font(.system(size: 17, weight: .medium)).frame(width: 24)
            Text(task.name).font(.system(size: 16, weight: selected ? .semibold : .regular))
              .lineLimit(1)
          }
          .foregroundStyle(selected ? .white : .secondary)
          .frame(width: 136, alignment: .leading)
          .padding(.horizontal, 14).padding(.vertical, 10)
          .background(
            selected ? Color.white.opacity(0.24) : .clear, in: RoundedRectangle(cornerRadius: 14))
        }
        .buttonStyle(.plain).hoverEffect().disabled(controller.isLoadingModel)
      }
    }
    .padding(10).glassBackgroundEffect(in: .rect(cornerRadius: 24))
  }

  private var topOrnament: some View {
    HStack(spacing: 18) {
      Button {
        showModelPicker.toggle()
      } label: {
        HStack(spacing: 6) {
          Text(controller.currentModelName.isEmpty ? "Models" : controller.currentModelName)
            .font(.system(size: 18, weight: .medium)).lineLimit(1).fixedSize(
              horizontal: true, vertical: false)
          Image(systemName: "chevron.down").font(.system(size: 12, weight: .semibold))
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 6).padding(.vertical, 4)
      }
      .buttonStyle(.borderless).disabled(controller.isLoadingModel)
      .popover(isPresented: $showModelPicker) {
        VisionModelPickerView(
          controller: controller,
          onDismiss: { showModelPicker = false },
          onPasteLink: {
            showModelPicker = false
            showPasteURL = true
          })
      }

      if controller.isLoadingModel {
        HStack(spacing: 10) {
          ProgressView(value: controller.downloadProgress).progressViewStyle(.linear).frame(
            width: 90)
          Text(controller.loadingMessage).font(.caption).foregroundStyle(.secondary)
          if controller.canCancelLoad {
            Button("Cancel") { controller.cancelLoading() }.buttonStyle(.bordered).controlSize(
              .small)
          }
        }
      } else if !controller.fpsText.isEmpty {
        Text(controller.fpsText)
          .font(.system(size: 16, weight: .regular).monospacedDigit()).foregroundStyle(.secondary)
      }
    }
    .padding(.horizontal, 20).padding(.vertical, 10).glassBackgroundEffect()
  }

  private var bottomOrnament: some View {
    HStack(spacing: 14) {
      if controller.isLiveSource {
        Button {
          controller.togglePause()
        } label: {
          Image(systemName: controller.isPaused ? "play.fill" : "pause.fill")
            .font(.system(size: 16, weight: .semibold)).frame(width: 28, height: 28)
        }
        .buttonStyle(.borderless)
      }

      Menu {
        Button {
          showPhotoPicker = true
        } label: {
          Label("Photo or Video Library...", systemImage: "photo.on.rectangle")
        }
        Button {
          controller.toggleCamera()
        } label: {
          Label(
            controller.source == .camera ? "Stop Camera" : "Camera",
            systemImage: controller.source == .camera ? "video.slash.fill" : "video")
        }
        Section("Demo Scenes") {
          ForEach(VisionModelController.DemoScene.allCases, id: \.self) { demo in
            Button {
              controller.loadDemo(demo)
            } label: {
              if controller.source == .demo(demo) {
                Label(demo.title, systemImage: "checkmark")
              } else {
                Text(demo.title)
              }
            }
          }
        }
      } label: {
        HStack(spacing: 6) {
          Image(systemName: controller.sourceSymbol).font(.system(size: 15, weight: .medium))
          Text(controller.sourceLabel).font(.system(size: 15, weight: .medium))
            .lineLimit(1).fixedSize(horizontal: true, vertical: false)
          Image(systemName: "chevron.down").font(.system(size: 10, weight: .semibold))
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 6).padding(.vertical, 4)
      }
      .buttonStyle(.borderless)

      if controller.currentYOLOTask == .depth {
        Divider().frame(height: 22)
        sliderControl(
          "3D relief", value: $controller.reliefDepth, range: 0.04...0.24, format: "%.2f m",
          inline: true
        ) {}
      } else if controller.supportsThresholds {
        Divider().frame(height: 22)
        sliderControl(
          "Confidence", value: $controller.confidence, range: 0.05...0.95, format: "%.2f",
          inline: true
        ) {
          controller.thresholdsDidChange()
        }
      }

      Divider().frame(height: 22)
      Button {
        showSettings.toggle()
      } label: {
        Image(systemName: "slider.horizontal.3").font(.system(size: 16, weight: .medium)).frame(
          width: 28, height: 28)
      }
      .buttonStyle(.borderless).popover(isPresented: $showSettings) { settingsPopover }

      if let shareImage = controller.shareableImage {
        ShareLink(
          item: Image(uiImage: shareImage),
          preview: SharePreview("Ultralytics YOLO", image: Image(uiImage: shareImage))
        ) {
          Image(systemName: "square.and.arrow.up").font(.system(size: 16, weight: .medium)).frame(
            width: 28, height: 28)
        }
        .buttonStyle(.borderless)
      }
    }
    .padding(.horizontal, 18).padding(.vertical, 10).glassBackgroundEffect()
  }

  private var settingsPopover: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Controls").font(.headline)
      if controller.supportsThresholds {
        sliderControl("IoU", value: $controller.iou, range: 0.05...0.95, format: "%.2f") {
          controller.thresholdsDidChange()
        }
        sliderControl(
          "Max Items",
          value: Binding(
            get: { Double(controller.maxItems) }, set: { controller.maxItems = Int($0.rounded()) }),
          range: 1...100, format: "%.0f"
        ) { controller.thresholdsDidChange() }
      }
      if controller.currentYOLOTask == .depth {
        Toggle("Depth Colormap", isOn: $controller.showDepthColormap).font(.subheadline)
        if let depth = controller.latestResult?.depthMap {
          HStack {
            Text("Depth Range").font(.subheadline).foregroundStyle(.secondary)
            Spacer()
            Text(String(format: "%.1f – %.1f m", depth.minDepth, depth.maxDepth)).font(
              .subheadline.monospacedDigit())
          }
        }
      }
      Button("Reset 3D Angle") { controller.resetViewToken += 1 }.buttonStyle(.bordered)
      Divider()
      VStack(alignment: .leading, spacing: 3) {
        Text(controller.runtimeLabel).font(.caption.weight(.medium)).foregroundStyle(.secondary)
        if !controller.breakdownText.isEmpty {
          Text(controller.breakdownText).font(.caption.monospacedDigit()).foregroundStyle(
            .secondary)
        }
      }
    }
    .padding(18).frame(width: 280)
  }

  @ViewBuilder
  private func sliderControl(
    _ title: String, value: Binding<Double>, range: ClosedRange<Double>, format: String,
    inline: Bool = false, onChange: @escaping () -> Void
  ) -> some View {
    let formatted = String(format: format, value.wrappedValue)
    if inline {
      HStack(spacing: 10) {
        Text(title).font(.system(size: 15)).foregroundStyle(.secondary).fixedSize(
          horizontal: true, vertical: false)
        Slider(value: value, in: range).frame(width: 160).controlSize(.small).tint(.white)
          .onChange(of: value.wrappedValue) { _, _ in onChange() }
        Text(formatted).font(.system(size: 15).monospacedDigit()).foregroundStyle(.secondary)
          .lineLimit(1).fixedSize(horizontal: true, vertical: false).frame(
            minWidth: 52, alignment: .trailing)
      }
    } else {
      VStack(alignment: .leading, spacing: 4) {
        HStack {
          Text(title).font(.subheadline)
          Spacer()
          Text(formatted).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
        }
        Slider(value: value, in: range).onChange(of: value.wrappedValue) { _, _ in onChange() }
      }
    }
  }
}

private struct VisionModelPickerView: View {
  let controller: VisionModelController
  let onDismiss: () -> Void
  let onPasteLink: () -> Void
  @Environment(\.openURL) private var openURL
  @State private var officialGroups: [(task: String, entries: [ModelEntry])] = []
  @State private var downloadedKeys = Set<String>()

  var body: some View {
    List {
      Section("Custom") {
        HStack {
          Button(action: onPasteLink) {
            Label("Import from Platform URL", systemImage: "link.badge.plus")
          }
          Spacer()
          Button {
            openURL(platformExportGuideURL)
          } label: {
            Image(systemName: "questionmark.circle")
          }
          .buttonStyle(.borderless)
        }
        ForEach(controller.customModels, id: \.identifier) { entry in
          HStack {
            Button {
              onDismiss()
              if entry.identifier != controller.currentModelIdentifier {
                controller.selectCustomModel(entry)
              }
            } label: {
              HStack {
                Image(systemName: "checkmark").opacity(
                  entry.identifier == controller.currentModelIdentifier ? 1 : 0)
                VStack(alignment: .leading) {
                  Text(entry.displayName)
                  if let name = taskName(for: entry.task) {
                    Text(name).font(.caption).foregroundStyle(.secondary)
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
            .buttonStyle(.borderless).disabled(controller.isLoadingModel)
          }
        }
      }

      Section("Official (YOLO26 · \(remoteModelExtension == "aimodel" ? "Core AI" : "Core ML"))") {
        ForEach(officialGroups, id: \.task) { group in
          HStack {
            Text(group.task).font(.system(size: 14, weight: .medium)).frame(
              width: 78, alignment: .leading)
            ForEach(group.entries, id: \.identifier) { entry in
              let selected = entry.identifier == controller.currentModelIdentifier
              let ready = entry.isLocalBundle || downloadedKeys.contains(entry.identifier)
              Button(entry.sizeTag) {
                onDismiss()
                if !selected { controller.loadModel(entry: entry, forTask: group.task) }
              }
              .buttonStyle(.bordered).tint(selected ? .blue : nil).opacity(
                ready || selected ? 1 : 0.55
              )
              .controlSize(.small)
            }
          }
        }
      }
    }
    .frame(width: 390, height: 480)
    .onAppear {
      officialGroups = officialModelGroups()
      downloadedKeys = Set(
        officialGroups.flatMap(\.entries).filter {
          !$0.isLocalBundle && ModelCacheManager.shared.isModelDownloaded(key: $0.identifier)
        }.map(\.identifier))
    }
  }
}

// MARK: - VisionModelController

@Observable @MainActor
final class VisionModelController {
  enum DemoScene: String, CaseIterable {
    case loadingBay = "DemoDetect"
    case bottlingLine = "DemoSegment"
    case operatingRoom = "DemoDepth"
    case assemblyCell = "DemoPose"
    case containerPort = "DemoOBB"

    var title: String {
      switch self {
      case .loadingBay: "Loading Bay"
      case .bottlingLine: "Bottling Line"
      case .operatingRoom: "Operating Room"
      case .assemblyCell: "Assembly Cell"
      case .containerPort: "Container Port"
      }
    }
  }

  enum MediaSource: Equatable {
    case demo(DemoScene)
    case photo, video, camera
  }

  private struct FrameSlot: @unchecked Sendable {
    var busy = false
    var pending: (ci: UncheckedSendable<CIImage>, isLive: Bool, generation: UInt64)?
    var lastLive: CIImage?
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
  var frameVersion: UInt64 = 0
  var latestResult: YOLOResult?
  var resultVersion: UInt64 = 0
  var selectedDetectionIndex: Int?
  var source: MediaSource = .demo(.loadingBay)
  var isPaused = false
  var confidence: Double = 0.25
  var iou: Double = 0.50
  var maxItems: Int = 30
  var reliefDepth: Double = 0.12
  var showDepthColormap = true
  var resetViewToken = 0
  var pendingImport: MobileModelImport?
  var alertMessage: String?
  var customModels: [ModelEntry] = ModelCacheManager.shared.customModels

  private var started = false
  private var pendingOpenURL: URL?
  private var sourceToken: UInt64 = 0
  private var loadSourceToken: UInt64 = 0
  private var pendingCameraToken: UInt64?
  private var activeLoadingEntry: ModelEntry?
  private var staticCIImage: CIImage?
  private var inferenceGeneration: UInt64 = 0
  private var lastLiveFrameTime: CFTimeInterval = 0
  private var smoothedLiveFPS: Double = 0
  private var videoPlayer: AVPlayer?
  private var videoOutput: AVPlayerItemVideoOutput?
  private var videoTransform: CGAffineTransform = .identity
  private var videoEndObserver: NSObjectProtocol?
  private var videoLoopTask: Task<Void, Never>?
  private var tempMovieURL: URL?
  private var cameraBridge: VisionCameraBridge?

  /// Serializes every `BasePredictor` mutation and synchronous inference call off `@MainActor`.
  private let inferenceQueue = DispatchQueue(label: "vision-inference-queue")
  private let frameSlot = OSAllocatedUnfairLock(initialState: FrameSlot())
  private let predictorBox = PredictorBox()

  var currentYOLOTask: YOLOTask { appTasks.first { $0.name == currentTask }?.yoloTask ?? .detect }
  var supportsThresholds: Bool { [.detect, .segment, .pose, .obb].contains(currentYOLOTask) }
  var isLiveSource: Bool { source == .video || source == .camera }

  var sourceLabel: String {
    switch source {
    case .demo: "Demo"
    case .photo, .video: "Library"
    case .camera: "Camera"
    }
  }

  var sourceSymbol: String {
    switch source {
    case .demo, .photo, .video: "photo.on.rectangle.angled"
    case .camera: "video.fill"
    }
  }

  var shareableImage: UIImage? { latestResult?.annotatedImage }

  var runtimeLabel: String {
    let entry = customModels.first { $0.identifier == currentModelIdentifier }
    let tags = ModelEntry.runtimeTags(for: entry)
    return "\(currentTask)\(tags.contains("Core AI") ? tags : "\(tags) · Core ML")"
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
    loadDemo(.loadingBay)
    if let url = pendingOpenURL {
      pendingOpenURL = nil
      importModel(from: url)
    } else {
      loadSavedModelOrFirstOfficial()
    }
  }

  private func loadSavedModelOrFirstOfficial() {
    if let saved = customModels.first(where: {
      $0.identifier == UserDefaults.standard.string(forKey: "selectedCustomModel")
    }), let task = taskName(for: saved.task) {
      loadModel(entry: saved, forTask: task)
    } else {
      let savedTask = UserDefaults.standard.string(forKey: "selectedTask")
      selectTask(appTasks.first { $0.name == savedTask }?.name ?? "Detect")
    }
  }

  func handleOpenURL(_ url: URL) {
    if !started || isLoadingModel { pendingOpenURL = url } else { importModel(from: url) }
  }

  func selectTask(_ taskName: String, force: Bool = false) {
    guard force || taskName != currentTask || currentModelName.isEmpty,
      let first = makeModelEntries(for: taskName).first
    else { return }
    loadModel(entry: first, forTask: taskName)
  }

  func selectCustomModel(_ entry: ModelEntry) {
    guard let task = taskName(for: entry.task) else { return }
    loadModel(entry: entry, forTask: task)
  }

  func removeCustomModel(_ entry: ModelEntry) {
    guard !isLoadingModel else { return }
    do {
      try ModelCacheManager.shared.removeCustomModel(entry)
      customModels = ModelCacheManager.shared.customModels
      if currentModelIdentifier == entry.identifier { selectTask(currentTask, force: true) }
    } catch { alertMessage = error.localizedDescription }
  }

  func loadModel(entry: ModelEntry, forTask taskName: String) {
    guard !isLoadingModel else { return }
    isLoadingModel = true
    activeLoadingEntry = entry
    loadSourceToken = sourceToken
    downloadProgress = 0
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
            if self.isLoadingModel {
              self.alertMessage =
                "Failed to download \(processString(entry.displayName)). Check your connection and try again."
            }
            self.finishLoad(success: false, entry: entry, taskName: taskName, predictor: nil)
            return
          }
          self.loadingMessage = "Loading \(processString(entry.displayName))..."
          self.canCancelLoad = false
          self.loadPredictor(
            at: ModelCacheManager.shared.modelURL(for: key), entry: entry, taskName: taskName,
            yoloTask: yoloTask)
        }
      }
    } else {
      finishLoad(success: false, entry: entry, taskName: taskName, predictor: nil)
    }
  }

  private func loadPredictor(at url: URL, entry: ModelEntry, taskName: String, yoloTask: YOLOTask) {
    BasePredictor.create(
      for: yoloTask, modelURL: url, isRealTime: false, numItemsThreshold: maxItems
    ) { [weak self] result in
      Task { @MainActor in
        guard let self else { return }
        switch result {
        case .success(let predictor):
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
    if success, let predictor {
      let taskChanged = taskName != currentTask
      currentTask = taskName
      currentModelName =
        entry.installedURL == nil ? processString(entry.displayName) : entry.displayName
      currentModelIdentifier = entry.identifier
      UserDefaults.standard.set(taskName, forKey: "selectedTask")
      UserDefaults.standard.set(
        entry.installedURL == nil ? nil : entry.identifier, forKey: "selectedCustomModel")
      invalidateResults()
      let (conf, iouVal, maxVal) = (confidence, iou, maxItems)
      inferenceQueue.async { [weak self] in
        predictor.setConfidenceThreshold(confidence: conf)
        predictor.setIouThreshold(iou: iouVal)
        predictor.setNumItemsThreshold(numItems: maxVal)
        self?.predictorBox.predictor = predictor
      }
      if taskChanged, sourceToken == loadSourceToken, case .demo(let demo) = source,
        demo != defaultDemo
      {
        applyDemo(defaultDemo)
      } else {
        rerunCurrentFrame()
      }
    }
    endLoading()
  }

  private func endLoading(drainQueue: Bool = true, fallbackToDefault: Bool = false) {
    isLoadingModel = false
    activeLoadingEntry = nil
    canCancelLoad = false
    downloadProgress = 0
    loadingMessage = ""
    guard drainQueue else { return }
    if let queuedURL = pendingOpenURL {
      pendingOpenURL = nil
      importModel(from: queuedURL)
    } else if fallbackToDefault, currentModelName.isEmpty, pendingImport == nil {
      loadSavedModelOrFirstOfficial()
    }
  }

  func cancelLoading() {
    guard isLoadingModel, let entry = activeLoadingEntry else { return }
    if !entry.isLocalBundle { ModelDownloadManager.shared.cancelDownload(key: entry.identifier) }
    endLoading(fallbackToDefault: entry.installedURL != nil)
  }

  func thresholdsDidChange() {
    let (conf, iouVal, maxVal) = (confidence, iou, maxItems)
    inferenceQueue.async { [weak self] in
      guard let predictor = self?.predictorBox.predictor else { return }
      predictor.setConfidenceThreshold(confidence: conf)
      predictor.setIouThreshold(iou: iouVal)
      predictor.setNumItemsThreshold(numItems: maxVal)
    }
    rerunCurrentFrame()
  }

  // MARK: - Platform Custom Model Import

  private func importModel(from url: URL) {
    isLoadingModel = true
    loadingMessage = "Checking link..."
    Task {
      do {
        let model = try await MobileModelImport.resolve(url)
        if let installed = customModels.first(where: { $0.identifier == model.exportId }) {
          endLoading(drainQueue: false)
          selectCustomModel(installed)
          return
        }
        pendingImport = model
        endLoading(drainQueue: false)
      } catch {
        alertMessage = error.localizedDescription
        endLoading(fallbackToDefault: true)
      }
    }
  }

  func cancelPendingImport() {
    guard pendingImport != nil else { return }
    pendingImport = nil
    endLoading(fallbackToDefault: true)
  }

  func confirmPendingImport() {
    guard let model = pendingImport, !isLoadingModel else { return }
    pendingImport = nil
    isLoadingModel = true
    activeLoadingEntry = model.entry
    canCancelLoad = true
    downloadProgress = 0
    loadingMessage = "Downloading \(model.name)..."
    ModelCacheManager.shared.installCustomModel(model) { [weak self] result in
      guard let self else { return }
      switch result {
      case .success(let entry):
        self.customModels = ModelCacheManager.shared.customModels
        self.endLoading(drainQueue: false)
        self.selectCustomModel(entry)
      case .failure(let error):
        if self.isLoadingModel { self.alertMessage = error.localizedDescription }
        self.endLoading(fallbackToDefault: true)
      }
    }
  }

  // MARK: - Input Sources

  private var defaultDemo: DemoScene {
    switch currentYOLOTask {
    case .segment: .bottlingLine
    case .depth: .operatingRoom
    case .pose: .assemblyCell
    case .obb: .containerPort
    case .detect, .semantic, .classify: .loadingBay
    }
  }

  func stopLiveStreamsIfNeeded() {
    sourceToken &+= 1
    if isLiveSource { loadDemo(defaultDemo) }
  }

  func loadDemo(_ demo: DemoScene) {
    stopLiveStreams()
    applyDemo(demo)
  }

  private func applyDemo(_ demo: DemoScene) {
    source = .demo(demo)
    guard let url = Bundle.main.url(forResource: demo.rawValue, withExtension: "jpg"),
      let uiImage = UIImage(contentsOfFile: url.path)
    else { return }
    setStaticImage(uiImage)
  }

  func loadPickedMedia(_ item: PhotosPickerItem) async {
    sourceToken &+= 1
    let token = sourceToken
    if item.supportedContentTypes.contains(where: { $0.conforms(to: .movie) }) {
      if let movie = try? await item.loadTransferable(type: PickedMovie.self) {
        if sourceToken == token {
          startVideo(url: movie.url)
        } else {
          try? FileManager.default.removeItem(at: movie.url)
        }
      } else if sourceToken == token {
        alertMessage = "Failed to open the selected video."
      }
      return
    }
    if let data = try? await item.loadTransferable(type: Data.self),
      let uiImage = UIImage(data: data)
    {
      guard sourceToken == token else { return }
      stopLiveStreams()
      source = .photo
      setStaticImage(uiImage)
    } else if sourceToken == token {
      alertMessage = "Failed to open the selected photo."
    }
  }

  func toggleCamera() {
    if source == .camera {
      loadDemo(defaultDemo)
      return
    }
    guard pendingCameraToken != sourceToken else { return }
    sourceToken &+= 1
    let token = sourceToken
    pendingCameraToken = token
    Task { [weak self] in
      let granted = await AVCaptureDevice.requestAccess(for: .video)
      guard let self, self.sourceToken == token else { return }
      guard granted else {
        self.pendingCameraToken = nil
        self.alertMessage = "Camera access was denied."
        return
      }
      let bridge = VisionCameraBridge { [weak self] bridge, buffer in
        let boxed = UncheckedSendable(CIImage(cvPixelBuffer: buffer))
        Task { @MainActor [weak self] in
          guard let self, self.cameraBridge === bridge else { return }
          self.submitLiveCIImage(boxed.value)
        }
      }
      let started = await bridge.start()
      guard self.sourceToken == token else {
        bridge.stop()
        return
      }
      self.pendingCameraToken = nil
      guard started else {
        self.alertMessage =
          "No live camera is available here. Connect an external UVC camera or enable your Persona on Apple Vision Pro."
        return
      }
      self.stopLiveStreams()
      self.cameraBridge = bridge
      self.source = .camera
      self.invalidateResults()
    }
  }

  func togglePause() {
    isPaused.toggle()
    if isPaused {
      videoPlayer?.pause()
      videoLoopTask?.cancel()
      videoLoopTask = nil
      rerunCurrentFrame()
    } else {
      inferenceGeneration &+= 1
      videoPlayer?.play()
      if source == .video { startVideoLoop() }
      rerunCurrentFrame()
    }
  }

  private func startVideo(url: URL) {
    stopLiveStreams()
    let token = sourceToken
    tempMovieURL = url
    source = .video
    videoTransform = .identity
    let asset = AVURLAsset(url: url)
    let item = AVPlayerItem(asset: asset)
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
    (videoPlayer, videoOutput) = (player, output)
    invalidateResults()
    Task { [weak self] in
      if let track = try? await asset.loadTracks(withMediaType: .video).first,
        let transform = try? await track.load(.preferredTransform),
        let self, self.sourceToken == token
      {
        self.videoTransform = transform
      }
      guard let self, self.sourceToken == token, !self.isPaused else { return }
      player.play()
      self.startVideoLoop()
    }
  }

  private func startVideoLoop() {
    videoLoopTask?.cancel()
    videoLoopTask = Task { [weak self] in
      while !Task.isCancelled {
        try? await Task.sleep(for: .milliseconds(33))
        guard let self, !self.isPaused, let output = self.videoOutput else { return }
        let time = output.itemTime(forHostTime: CACurrentMediaTime())
        if output.hasNewPixelBuffer(forItemTime: time),
          let buffer = output.pixelBufferAndDisplayTime(forItemTime: time).pixelBuffer
        {
          let xform = self.videoTransform
          buffer.withUnsafeBuffer { pixelBuffer in
            var ci = CIImage(cvPixelBuffer: pixelBuffer)
            if !xform.isIdentity { ci = ci.oriented(Self.exifOrientation(for: xform)) }
            self.submitLiveCIImage(ci)
          }
        }
      }
    }
  }

  private func stopLiveStreams() {
    sourceToken &+= 1
    frameSlot.withLock {
      $0.pending = nil
      $0.lastLive = nil
    }
    videoLoopTask?.cancel()
    videoLoopTask = nil
    if let videoEndObserver {
      NotificationCenter.default.removeObserver(videoEndObserver)
      self.videoEndObserver = nil
    }
    videoPlayer?.pause()
    (videoPlayer, videoOutput, videoTransform) = (nil, nil, .identity)
    if let tempMovieURL {
      try? FileManager.default.removeItem(at: tempMovieURL)
      self.tempMovieURL = nil
    }
    cameraBridge?.stop()
    cameraBridge = nil
    isPaused = false
  }

  // MARK: - Unified Synchronous Inference Pipeline

  private func invalidateResults() {
    inferenceGeneration &+= 1
    lastLiveFrameTime = 0
    smoothedLiveFPS = 0
    fpsText = ""
    breakdownText = ""
    latestResult = nil
    resultVersion &+= 1
    selectedDetectionIndex = nil
  }

  private func setStaticImage(_ uiImage: UIImage) {
    let ci: CIImage
    if let cg = uiImage.cgImage {
      ci = CIImage(cgImage: cg).oriented(CGImagePropertyOrientation(uiImage.imageOrientation))
    } else if let converted = CIImage(image: uiImage) {
      ci = converted
    } else {
      return
    }
    let scaled = Self.capped(ci)
    staticCIImage = scaled
    displayImage = visionCIContext.createCGImage(scaled, from: scaled.extent)
    frameVersion &+= 1
    invalidateResults()
    submitFrame(scaled, isLive: false, generation: inferenceGeneration)
  }

  private static func capped(_ ci: CIImage) -> CIImage {
    let maxEdge = max(ci.extent.width, ci.extent.height)
    guard maxEdge > 1920 else { return ci }
    let scale = 1920 / maxEdge
    return ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
  }

  private func rerunCurrentFrame() {
    if !isLiveSource, let ci = staticCIImage {
      submitFrame(ci, isLive: false, generation: inferenceGeneration)
    } else if isPaused, let cg = displayImage {
      submitFrame(CIImage(cgImage: cg), isLive: false, generation: inferenceGeneration)
    } else if isLiveSource, let ci = frameSlot.withLock({ $0.lastLive }) {
      submitFrame(ci, isLive: true, generation: inferenceGeneration)
    }
  }

  private func submitLiveCIImage(_ ci: CIImage) {
    frameSlot.withLock { $0.lastLive = ci }
    guard !isPaused else { return }
    submitFrame(ci, isLive: true, generation: inferenceGeneration)
  }

  private func submitFrame(_ ci: CIImage, isLive: Bool, generation: UInt64) {
    let boxed = UncheckedSendable(Self.capped(ci))
    let start = frameSlot.withLock { slot -> Bool in
      if slot.busy {
        slot.pending = (boxed, isLive, generation)
        return false
      }
      slot.busy = true
      return true
    }
    if start { runFrame(boxed, isLive: isLive, generation: generation) }
  }

  private nonisolated func runFrame(
    _ image: UncheckedSendable<CIImage>, isLive: Bool, generation: UInt64
  ) {
    inferenceQueue.async { [weak self] in
      guard let self else { return }
      if let predictor = self.predictorBox.predictor {
        predictor.drawsAnnotations = !isLive
        let result = predictor.predictOnImage(image: image.value)
        let cg =
          isLive ? visionCIContext.createCGImage(image.value, from: image.value.extent) : nil
        Task { @MainActor [weak self] in
          guard let self, self.inferenceGeneration == generation,
            !isLive || (self.isLiveSource && !self.isPaused)
          else { return }
          if isLive { self.selectedDetectionIndex = nil }
          self.publish(result: result, cgImage: cg, isLive: isLive)
        }
      }
      let next = self.frameSlot.withLock { slot -> (UncheckedSendable<CIImage>, Bool, UInt64)? in
        if let pending = slot.pending {
          slot.pending = nil
          return pending
        }
        slot.busy = false
        return nil
      }
      if let (nextImg, nextLive, nextGen) = next {
        self.runFrame(nextImg, isLive: nextLive, generation: nextGen)
      }
    }
  }

  private func publish(result: YOLOResult, cgImage: CGImage?, isLive: Bool) {
    if let cgImage {
      displayImage = cgImage
      frameVersion &+= 1
    }
    latestResult = result
    resultVersion &+= 1
    let fps: Double
    if isLive {
      let now = CACurrentMediaTime()
      let dt = lastLiveFrameTime > 0 ? now - lastLiveFrameTime : 0
      lastLiveFrameTime = now
      if dt > 0.001 && dt < 2.0 {
        let instant = 1.0 / dt
        smoothedLiveFPS = smoothedLiveFPS > 0 ? smoothedLiveFPS * 0.8 + instant * 0.2 : instant
        fps = smoothedLiveFPS
      } else {
        fps = smoothedLiveFPS > 0 ? smoothedLiveFPS : (result.speed > 0 ? 1.0 / result.speed : 0)
      }
    } else {
      fps = result.speed > 0 ? 1.0 / result.speed : 0
    }
    fpsText = String(format: "%.1f FPS", fps)
    let total = result.preMs + result.inferenceMs + result.postMs
    breakdownText =
      total > 0
      ? String(
        format: "%.1f pre · %.1f inference · %.1f post",
        result.preMs, result.inferenceMs, result.postMs)
      : ""
  }

  private nonisolated static func exifOrientation(for t: CGAffineTransform)
    -> CGImagePropertyOrientation
  {
    if t.a == 0 && t.b == 1 && t.c == -1 && t.d == 0 { return .right }
    if t.a == 0 && t.b == -1 && t.c == 1 && t.d == 0 { return .left }
    if t.a == -1 && t.b == 0 && t.c == 0 && t.d == -1 { return .down }
    return .up
  }
}

private struct UncheckedSendable<T>: @unchecked Sendable {
  let value: T
  init(_ value: T) { self.value = value }
}

private final class PredictorBox: @unchecked Sendable {
  var predictor: BasePredictor?
}

private struct PickedMovie: Transferable {
  let url: URL
  static var transferRepresentation: some TransferRepresentation {
    FileRepresentation(contentType: .movie) {
      SentTransferredFile($0.url)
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
  private let onFrame: @Sendable (VisionCameraBridge, CVPixelBuffer) -> Void

  init(onFrame: @escaping @Sendable (VisionCameraBridge, CVPixelBuffer) -> Void) {
    self.onFrame = onFrame
  }

  func start() async -> Bool {
    await withCheckedContinuation { continuation in
      queue.async { [self] in
        let discovered = AVCaptureDevice.DiscoverySession(
          deviceTypes: [.external, .builtInWideAngleCamera], mediaType: .video,
          position: .unspecified
        ).devices.first
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
          kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.setSampleBufferDelegate(self, queue: queue)
        guard let device = discovered ?? AVCaptureDevice.systemPreferredCamera,
          let input = try? AVCaptureDeviceInput(device: device),
          session.canAddInput(input), session.canAddOutput(output)
        else {
          continuation.resume(returning: false)
          return
        }
        session.beginConfiguration()
        session.addInput(input)
        session.addOutput(output)
        session.commitConfiguration()
        session.startRunning()
        continuation.resume(returning: true)
      }
    }
  }

  func stop() { queue.async { [session] in session.stopRunning() } }

  func captureOutput(
    _: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from _: AVCaptureConnection
  ) {
    if let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) { onFrame(self, buffer) }
  }
}

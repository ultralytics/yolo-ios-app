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
import UniformTypeIdentifiers
import os

#if canImport(ScreenCaptureKit)
  import ScreenCaptureKit
#endif

@main
struct YOLOVisionApp: App {
  @State private var controller = VisionModelController()

  var body: some Scene {
    WindowGroup {
      VisionContentView(controller: controller)
        .onOpenURL { url in controller.handleOpenURL(url) }
    }
    .windowStyle(.volumetric)
    .defaultSize(width: 1.40, height: 0.80, depth: 0.60, in: .meters)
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
      .preferredSurroundingsEffect(.colorMultiply(controller.surroundingsTint))
      .onDrop(of: [.image, .movie], isTargeted: nil) { providers in
        controller.handleDrop(providers)
      }
      .ornament(attachmentAnchor: .scene(.leadingFront), contentAlignment: .trailing) {
        taskRailOrnament
          .padding(.trailing, 20)
      }
      .ornament(attachmentAnchor: .scene(.topFront)) {
        topOrnament
      }
      .ornament(attachmentAnchor: .scene(.bottomFront)) {
        bottomOrnament
      }
      .photosPicker(
        isPresented: $showPhotoPicker,
        selection: $selectedPhotoItem,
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
        if let model = controller.pendingImport {
          let name = taskName(for: model.task) ?? model.task
          Text(
            "\(name) · \(ByteCountFormatter.string(fromByteCount: model.size, countStyle: .file))\nDownload for offline use?"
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

  private var taskRailOrnament: some View {
    VStack(alignment: .leading, spacing: 6) {
      if let logo = UIImage(named: "ultralytics_yolo_logotype") {
        Image(uiImage: logo)
          .renderingMode(.template)
          .resizable()
          .scaledToFit()
          .frame(width: 128)
          .foregroundStyle(.white)
          .padding(.horizontal, 14)
          .padding(.top, 10)
          .padding(.bottom, 4)
          .accessibilityLabel("Ultralytics YOLO")
        Divider()
          .frame(width: 128)
          .padding(.horizontal, 14)
          .padding(.bottom, 4)
      }
      ForEach(appTasks, id: \.name) { task in
        let selected = controller.currentTask == task.name
        Button {
          controller.selectTask(task.name)
        } label: {
          HStack(spacing: 12) {
            Image(systemName: task.symbol)
              .font(.system(size: 16, weight: .medium))
              .frame(width: 22)
            Text(task.name)
              .font(.system(size: 15, weight: selected ? .semibold : .regular))
              .lineLimit(1)
          }
          .foregroundStyle(selected ? .white : .secondary)
          .frame(width: 128, alignment: .leading)
          .padding(.horizontal, 14)
          .padding(.vertical, 10)
          .background(
            selected ? Color.white.opacity(0.24) : .clear,
            in: RoundedRectangle(cornerRadius: 14)
          )
        }
        .buttonStyle(.plain)
        .hoverEffect()
        .disabled(controller.isLoadingModel)
      }
    }
    .padding(10)
    .glassBackgroundEffect(in: .rect(cornerRadius: 24))
  }

  private var topOrnament: some View {
    HStack(spacing: 18) {
      Button {
        showModelPicker.toggle()
      } label: {
        HStack(spacing: 6) {
          Text(controller.currentModelName.isEmpty ? "Models" : controller.currentModelName)
            .font(.system(size: 18, weight: .medium))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
          Image(systemName: "chevron.down")
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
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
        Text(controller.fpsText)
          .font(.system(size: 16, weight: .regular).monospacedDigit())
          .foregroundStyle(.secondary)
      }
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 10)
    .glassBackgroundEffect()
  }

  private var bottomOrnament: some View {
    HStack(spacing: 14) {
      if controller.isLiveSource {
        Button {
          controller.togglePause()
        } label: {
          Image(systemName: controller.isPaused ? "play.fill" : "pause.fill")
            .font(.system(size: 16, weight: .semibold))
            .frame(width: 28, height: 28)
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
            systemImage: controller.source == .camera ? "video.slash.fill" : "video"
          )
        }

        #if canImport(ScreenCaptureKit)
          Button {
            controller.toggleWindowCapture()
          } label: {
            Label(
              controller.source == .window ? "Stop Window Capture" : "Window Capture",
              systemImage: controller.source == .window
                ? "rectangle.inset.filled" : "macwindow.on.rectangle"
            )
          }
        #endif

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
          Image(systemName: controller.sourceSymbol)
            .font(.system(size: 15, weight: .medium))
          Text(controller.sourceLabel)
            .font(.system(size: 15, weight: .medium))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
          Image(systemName: "chevron.down")
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
      }
      .buttonStyle(.borderless)

      if controller.currentYOLOTask == .depth {
        Divider().frame(height: 22)
        inlineSlider(
          "3D relief",
          value: $controller.reliefDepth,
          range: 0.04...0.24,
          format: "%.2f m"
        ) {}
      } else if controller.supportsThresholds {
        Divider().frame(height: 22)
        inlineSlider(
          "Confidence",
          value: $controller.confidence,
          range: 0.05...0.95,
          format: "%.2f"
        ) { controller.thresholdsDidChange() }
      }

      Divider().frame(height: 22)

      Button {
        showSettings.toggle()
      } label: {
        Image(systemName: "slider.horizontal.3")
          .font(.system(size: 16, weight: .medium))
          .frame(width: 28, height: 28)
      }
      .buttonStyle(.borderless)
      .popover(isPresented: $showSettings) {
        settingsPopover
      }

      if let shareImage = controller.shareableImage {
        ShareLink(
          item: Image(uiImage: shareImage),
          preview: SharePreview("Ultralytics YOLO", image: Image(uiImage: shareImage))
        ) {
          Image(systemName: "square.and.arrow.up")
            .font(.system(size: 16, weight: .medium))
            .frame(width: 28, height: 28)
        }
        .buttonStyle(.borderless)
      }
    }
    .padding(.horizontal, 18)
    .padding(.vertical, 10)
    .glassBackgroundEffect()
  }

  private var settingsPopover: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Controls").font(.headline)
      if controller.supportsThresholds {
        sliderRow(
          "Confidence", value: $controller.confidence, range: 0.05...0.95, format: "%.2f"
        ) { controller.thresholdsDidChange() }
        sliderRow(
          "IoU", value: $controller.iou, range: 0.05...0.95, format: "%.2f"
        ) { controller.thresholdsDidChange() }
        sliderRow(
          "Max Items",
          value: Binding(
            get: { Double(controller.maxItems) },
            set: { controller.maxItems = Int($0.rounded()) }
          ), range: 1...100, format: "%.0f"
        ) { controller.thresholdsDidChange() }
      }
      if controller.currentYOLOTask == .depth {
        sliderRow(
          "3D Relief", value: $controller.reliefDepth, range: 0.04...0.24, format: "%.2f m"
        ) {}
        Toggle("Depth Colormap", isOn: $controller.showDepthColormap)
          .font(.subheadline)
        if let depth = controller.latestResult?.depthMap {
          HStack {
            Text("Depth Range").font(.subheadline).foregroundStyle(.secondary)
            Spacer()
            Text(String(format: "%.1f – %.1f m", depth.minDepth, depth.maxDepth))
              .font(.subheadline.monospacedDigit())
          }
        }
      }
      Button("Reset 3D Angle") { controller.resetViewToken += 1 }
        .buttonStyle(.bordered)
      Divider()
      VStack(alignment: .leading, spacing: 3) {
        Text(controller.runtimeLabel)
          .font(.caption.weight(.medium))
          .foregroundStyle(.secondary)
        if !controller.breakdownText.isEmpty {
          Text(controller.breakdownText)
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
      }
    }
    .padding(18)
    .frame(width: 280)
  }

  private func inlineSlider(
    _ title: String,
    value: Binding<Double>,
    range: ClosedRange<Double>,
    format: String,
    onChange: @escaping () -> Void
  ) -> some View {
    HStack(spacing: 10) {
      Text(title)
        .font(.system(size: 15, weight: .regular))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: true, vertical: false)
      Slider(value: value, in: range)
        .frame(width: 150)
        .tint(.white)
        .onChange(of: value.wrappedValue) { _, _ in onChange() }
      Text(String(format: format, value.wrappedValue))
        .font(.system(size: 15, weight: .regular).monospacedDigit())
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .fixedSize(horizontal: true, vertical: false)
        .frame(minWidth: 52, alignment: .trailing)
    }
  }

  private func sliderRow(
    _ title: String,
    value: Binding<Double>,
    range: ClosedRange<Double>,
    format: String,
    onChange: @escaping () -> Void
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
        .onChange(of: value.wrappedValue) { _, _ in onChange() }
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
          Button {
            onPasteLink()
          } label: {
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
                Image(systemName: "checkmark")
                  .opacity(entry.identifier == controller.currentModelIdentifier ? 1 : 0)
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
            .buttonStyle(.borderless)
          }
        }
      }

      Section {
        ForEach(officialGroups, id: \.task) { group in
          HStack {
            Text(group.task)
              .font(.system(size: 14, weight: .medium))
              .frame(width: 78, alignment: .leading)
            ForEach(group.entries, id: \.identifier) { entry in
              let selected = entry.identifier == controller.currentModelIdentifier
              let downloaded = entry.isLocalBundle || downloadedKeys.contains(entry.identifier)
              Button(entry.sizeTag) {
                onDismiss()
                if !selected { controller.loadModel(entry: entry, forTask: group.task) }
              }
              .buttonStyle(.bordered)
              .tint(selected ? .blue : nil)
              .opacity(downloaded || selected ? 1.0 : 0.55)
              .controlSize(.small)
            }
          }
        }
      } header: {
        Text("Official (YOLO26 · \(remoteModelExtension == "aimodel" ? "Core AI" : "Core ML"))")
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

@Observable
@MainActor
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
    case photo
    case video
    case camera
    case window
  }

  private enum LiveStreamMode {
    case stopped
    case paused
    case running
  }

  private struct LiveState: @unchecked Sendable {
    var busy = false
    var mode: LiveStreamMode = .stopped
    var generation: UInt64 = 0
    var latest: (buffer: UncheckedSendable<CVPixelBuffer>, transform: CGAffineTransform)?
    var needsProcess = false
    weak var inFlightPredictor: BasePredictor?
    var activeRelay: FrameResultRelay?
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
  var reliefDepth: Double = 0.18
  var showDepthColormap = true
  var resetViewToken = 0
  var pendingImport: MobileModelImport?
  var alertMessage: String?
  var customModels: [ModelEntry] = ModelCacheManager.shared.customModels

  private var started = false
  private var pendingOpenURL: URL?
  private var sourceToken: UInt64 = 0
  private var pendingCameraToken: UInt64?
  private var activeLoadingEntry: ModelEntry?
  private var staticCIImage: CIImage?
  private var inferenceGeneration: UInt64 = 0
  private var staticInferenceInFlight = false
  private var pendingStaticRerun = false
  private var videoPlayer: AVPlayer?
  private var videoOutput: AVPlayerItemVideoOutput?
  private var videoTransform: CGAffineTransform = .identity
  private var videoEndObserver: NSObjectProtocol?
  private var videoLoopTask: Task<Void, Never>?
  private var tempMovieURL: URL?
  private var cameraBridge: VisionCameraBridge?
  #if canImport(ScreenCaptureKit)
    private var windowBridge: VisionWindowCaptureBridge?
    private var pendingWindowBridge: VisionWindowCaptureBridge?
  #endif

  /// Serializes every `BasePredictor` mutation and inference call off `@MainActor`.
  private let inferenceQueue = DispatchQueue(label: "vision-inference-queue")
  private let queueCIContext = CIContext()
  private let liveState = OSAllocatedUnfairLock(initialState: LiveState())
  private let predictorBox = PredictorBox()

  var currentYOLOTask: YOLOTask {
    appTasks.first { $0.name == currentTask }?.yoloTask ?? .detect
  }

  var supportsThresholds: Bool {
    switch currentYOLOTask {
    case .detect, .segment, .pose, .obb: true
    case .semantic, .depth, .classify: false
    }
  }

  var isLiveSource: Bool {
    source == .video || source == .camera || source == .window
  }

  var sourceLabel: String {
    switch source {
    case .demo: "Demo"
    case .photo, .video: "Library"
    case .camera: "Camera"
    case .window: "Window"
    }
  }

  var sourceSymbol: String {
    switch source {
    case .demo, .photo, .video: "photo.on.rectangle.angled"
    case .camera: "video.fill"
    case .window: "macwindow.on.rectangle"
    }
  }

  /// Dimmed scene-matched passthrough tint for `.preferredSurroundingsEffect(.colorMultiply(_:))`.
  var surroundingsTint: Color {
    switch currentYOLOTask {
    case .detect: Color(red: 0.28, green: 0.33, blue: 0.38)
    case .segment: Color(red: 0.27, green: 0.33, blue: 0.35)
    case .semantic: Color(red: 0.24, green: 0.29, blue: 0.34)
    case .depth: Color(red: 0.19, green: 0.19, blue: 0.31)
    case .classify: Color(red: 0.28, green: 0.26, blue: 0.33)
    case .pose: Color(red: 0.31, green: 0.34, blue: 0.37)
    case .obb: Color(red: 0.16, green: 0.27, blue: 0.29)
    }
  }

  /// Snapshot image for ShareLink (static/paused annotated image, or current display frame for live streams).
  var shareableImage: UIImage? {
    if let annotated = latestResult?.annotatedImage { return annotated }
    return displayImage.map(UIImage.init(cgImage:))
  }

  var runtimeLabel: String {
    let entry = customModels.first { $0.identifier == currentModelIdentifier }
    let isCustom = entry?.installedExtension != nil
    let isCoreAI = (entry?.installedExtension ?? remoteModelExtension) == "aimodel"
    return "\(currentTask)\(isCustom ? " · Custom" : "") · \(isCoreAI ? "Core AI" : "Core ML")"
  }

  isolated deinit {
    if let tempMovieURL { try? FileManager.default.removeItem(at: tempMovieURL) }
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
    if !started || isLoadingModel {
      pendingOpenURL = url
    } else {
      importModel(from: url)
    }
  }

  func selectTask(_ taskName: String) {
    guard let first = makeModelEntries(for: taskName).first else { return }
    loadModel(entry: first, forTask: taskName)
  }

  func selectCustomModel(_ entry: ModelEntry) {
    guard let task = taskName(for: entry.task) else { return }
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
      currentTask = taskName
      currentModelName =
        entry.installedURL == nil ? processString(entry.displayName) : entry.displayName
      currentModelIdentifier = entry.identifier
      UserDefaults.standard.set(taskName, forKey: "selectedTask")
      UserDefaults.standard.set(
        entry.installedURL == nil ? nil : entry.identifier, forKey: "selectedCustomModel")
      invalidateResults(syncLive: false)
      let newGen = inferenceGeneration
      let conf = confidence
      let iouVal = iou
      let maxVal = maxItems
      inferenceQueue.async { [weak self] in
        guard let self else { return }
        predictor.setConfidenceThreshold(confidence: conf)
        predictor.setIouThreshold(iou: iouVal)
        predictor.setNumItemsThreshold(numItems: maxVal)
        self.predictorBox.predictor = predictor
        let next: (UncheckedSendable<CVPixelBuffer>, CGAffineTransform)? = self.liveState.withLock {
          $0.generation = max($0.generation, newGen)
          $0.inFlightPredictor = nil
          $0.activeRelay = nil
          if $0.mode == .running, let latest = $0.latest {
            $0.busy = true
            $0.needsProcess = false
            return latest
          }
          $0.busy = false
          return nil
        }
        if let (buf, xform) = next {
          self.processLiveBuffer(buf, transform: xform)
        }
      }
      if case .demo(let currentDemo) = source, currentDemo != defaultDemo {
        loadDemo(defaultDemo)
      } else {
        runOnCurrentStaticFrame()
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
    let isCustomImport = entry.installedURL != nil
    if !entry.isLocalBundle { ModelDownloadManager.shared.cancelDownload(key: entry.identifier) }
    endLoading(fallbackToDefault: isCustomImport)
  }

  func thresholdsDidChange() {
    let conf = confidence
    let iouVal = iou
    let maxVal = maxItems
    inferenceQueue.async { [weak self] in
      guard let self, let predictor = self.predictorBox.predictor else { return }
      predictor.setConfidenceThreshold(confidence: conf)
      predictor.setIouThreshold(iou: iouVal)
      predictor.setNumItemsThreshold(numItems: maxVal)
      let next: (UncheckedSendable<CVPixelBuffer>, CGAffineTransform)? = self.liveState.withLock {
        guard $0.mode == .running, let latest = $0.latest else { return nil }
        if $0.busy {
          $0.needsProcess = true
          return nil
        }
        $0.busy = true
        $0.needsProcess = false
        return latest
      }
      if let (buf, xform) = next {
        self.processLiveBuffer(buf, transform: xform)
      }
    }
    runOnCurrentStaticFrame()
  }

  // MARK: - Platform Custom Model Import

  private func importModel(from url: URL) {
    guard !isLoadingModel else {
      pendingOpenURL = url
      return
    }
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
    ModelDownloadManager.shared.startDownload(
      url: model.downloadUrl, fileName: "\(model.exportId).zip", key: model.exportId,
      modelImport: model
    ) { [weak self] success, _ in
      Task { @MainActor in
        guard let self else { return }
        let wasLoading = self.isLoadingModel
        guard success else {
          if wasLoading {
            self.alertMessage = "Download failed. Check your connection and try a new link."
          }
          self.endLoading(fallbackToDefault: true)
          return
        }
        do {
          try ModelCacheManager.shared.saveCustomModel(model.entry)
          self.customModels = ModelCacheManager.shared.customModels
          self.endLoading(drainQueue: false)
          self.selectCustomModel(model.entry)
        } catch {
          self.alertMessage = error.localizedDescription
          self.endLoading(fallbackToDefault: true)
        }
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

  private func beginSourceRequest() -> UInt64 {
    sourceToken &+= 1
    return sourceToken
  }

  func stopLiveStreamsIfNeeded() {
    sourceToken &+= 1
    #if canImport(ScreenCaptureKit)
      pendingWindowBridge?.stop()
      pendingWindowBridge = nil
    #endif
    guard isLiveSource else { return }
    loadDemo(defaultDemo)
  }

  func loadDemo(_ demo: DemoScene) {
    stopLiveStreams()
    source = .demo(demo)
    guard let url = Bundle.main.url(forResource: demo.rawValue, withExtension: "jpg"),
      let uiImage = UIImage(contentsOfFile: url.path)
    else { return }
    setStaticImage(uiImage)
  }

  func loadPickedMedia(_ item: PhotosPickerItem) async {
    let token = beginSourceRequest()
    // Check movie types first so large videos never load into RAM via Data.
    if item.supportedContentTypes.contains(where: { $0.conforms(to: .movie) }) {
      if let movie = try? await item.loadTransferable(type: PickedMovie.self) {
        if sourceToken == token {
          startVideo(url: movie.url)
        } else {
          try? FileManager.default.removeItem(at: movie.url)
        }
      }
      return
    }
    if let data = try? await item.loadTransferable(type: Data.self),
      let uiImage = UIImage(data: data),
      sourceToken == token
    {
      stopLiveStreams()
      source = .photo
      setStaticImage(uiImage)
    }
  }

  func handleDrop(_ providers: [NSItemProvider]) -> Bool {
    guard let provider = providers.first else { return false }
    if provider.hasItemConformingToTypeIdentifier(UTType.movie.identifier) {
      let token = beginSourceRequest()
      provider.loadFileRepresentation(forTypeIdentifier: UTType.movie.identifier) {
        [weak self] url, _ in
        guard let url else { return }
        do {
          let copy = try copyToTempMovie(url)
          Task { @MainActor in
            guard let self, self.sourceToken == token else {
              try? FileManager.default.removeItem(at: copy)
              return
            }
            self.startVideo(url: copy)
          }
        } catch {
          Task { @MainActor in
            guard let self, self.sourceToken == token else { return }
            self.alertMessage = "Failed to open dropped video."
          }
        }
      }
      return true
    }
    if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
      let token = beginSourceRequest()
      provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) {
        [weak self] data, _ in
        guard let data, let image = UIImage(data: data) else { return }
        Task { @MainActor in
          guard let self, self.sourceToken == token else { return }
          self.stopLiveStreams()
          self.source = .photo
          self.setStaticImage(image)
        }
      }
      return true
    }
    return false
  }

  func toggleCamera() {
    if source == .camera {
      loadDemo(defaultDemo)
      return
    }
    guard pendingCameraToken != sourceToken else { return }
    let token = beginSourceRequest()
    pendingCameraToken = token
    Task { [weak self] in
      let granted = await AVCaptureDevice.requestAccess(for: .video)
      guard let self, self.sourceToken == token else { return }
      guard granted else {
        self.pendingCameraToken = nil
        self.alertMessage = "Camera access was denied."
        return
      }
      let bridge = VisionCameraBridge { [weak self] pixelBuffer in
        self?.ingestLivePixelBuffer(pixelBuffer)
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
      self.isPaused = false
      self.invalidateResults()
      self.setLiveMode(.running)
    }
  }

  #if canImport(ScreenCaptureKit)
    func toggleWindowCapture() {
      if source == .window {
        loadDemo(defaultDemo)
        return
      }
      pendingWindowBridge?.stop()
      pendingWindowBridge = nil
      let token = beginSourceRequest()
      let bridge = VisionWindowCaptureBridge(
        onPicked: { [weak self] pickedBridge in
          guard let self else { return false }
          if self.windowBridge === pickedBridge { return true }
          guard self.sourceToken == token else { return false }
          self.pendingWindowBridge = nil
          self.stopLiveStreams()
          self.windowBridge = pickedBridge
          self.source = .window
          self.isPaused = false
          self.invalidateResults()
          self.setLiveMode(.running)
          return true
        },
        onFrame: { [weak self] pixelBuffer in self?.ingestLivePixelBuffer(pixelBuffer) },
        onCancel: { [weak self] cancelledBridge in
          Task { @MainActor in
            guard let self else { return }
            if self.pendingWindowBridge === cancelledBridge {
              self.pendingWindowBridge?.stop()
              self.pendingWindowBridge = nil
            } else if self.windowBridge === cancelledBridge {
              self.loadDemo(self.defaultDemo)
            }
          }
        },
        onError: { [weak self] failedBridge, message in
          Task { @MainActor in
            guard let self else { return }
            if self.pendingWindowBridge === failedBridge {
              self.pendingWindowBridge?.stop()
              self.pendingWindowBridge = nil
              self.alertMessage = message
            } else if self.windowBridge === failedBridge {
              self.alertMessage = message
              self.loadDemo(self.defaultDemo)
            }
          }
        }
      )
      pendingWindowBridge = bridge
      bridge.presentPicker()
    }
  #endif

  func togglePause() {
    isPaused.toggle()
    if isPaused {
      setLiveMode(.paused)
      videoPlayer?.pause()
      videoLoopTask?.cancel()
      videoLoopTask = nil
      runOnCurrentStaticFrame()
    } else {
      inferenceGeneration &+= 1
      setLiveMode(isLiveSource ? .running : .stopped)
      videoPlayer?.play()
      if source == .video { startVideoLoop() }
    }
  }

  private func startVideo(url: URL) {
    stopLiveStreams()
    tempMovieURL = url
    source = .video
    isPaused = false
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
    videoPlayer = player
    videoOutput = output
    invalidateResults()
    setLiveMode(.running)
    Task { [weak self] in
      if let track = try? await asset.loadTracks(withMediaType: .video).first,
        let transform = try? await track.load(.preferredTransform)
      {
        self?.videoTransform = transform
      }
    }
    player.play()
    startVideoLoop()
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
          let transform = self.videoTransform
          buffer.withUnsafeBuffer { self.ingestLivePixelBuffer($0, transform: transform) }
        }
      }
    }
  }

  private func stopLiveStreams() {
    sourceToken &+= 1
    setLiveMode(.stopped)
    videoLoopTask?.cancel()
    videoLoopTask = nil
    if let videoEndObserver {
      NotificationCenter.default.removeObserver(videoEndObserver)
      self.videoEndObserver = nil
    }
    videoPlayer?.pause()
    videoPlayer = nil
    videoOutput = nil
    videoTransform = .identity
    if let tempMovieURL {
      try? FileManager.default.removeItem(at: tempMovieURL)
      self.tempMovieURL = nil
    }
    cameraBridge?.stop()
    cameraBridge = nil
    #if canImport(ScreenCaptureKit)
      pendingWindowBridge?.stop()
      pendingWindowBridge = nil
      windowBridge?.stop()
      windowBridge = nil
    #endif
    isPaused = false
  }

  private func setLiveMode(_ mode: LiveStreamMode) {
    let gen = inferenceGeneration
    let toDispatch: (UncheckedSendable<CVPixelBuffer>, CGAffineTransform)? = liveState.withLock {
      $0.mode = mode
      $0.generation = gen
      if mode == .stopped {
        $0.latest = nil
        $0.needsProcess = false
        return nil
      }
      guard mode == .running, let latest = $0.latest else { return nil }
      if $0.busy {
        $0.needsProcess = true
        return nil
      }
      $0.busy = true
      $0.needsProcess = false
      return latest
    }
    if let (buf, xform) = toDispatch {
      processLiveBuffer(buf, transform: xform)
    }
  }

  private func invalidateResults(syncLive: Bool = true) {
    inferenceGeneration &+= 1
    let gen = inferenceGeneration
    if syncLive { liveState.withLock { $0.generation = gen } }
    latestResult = nil
    resultVersion &+= 1
    selectedDetectionIndex = nil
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
    displayImage = queueCIContext.createCGImage(ci, from: ci.extent)
    frameVersion &+= 1
    invalidateResults()
    runOnCurrentStaticFrame()
  }

  private func runOnCurrentStaticFrame() {
    let ci: CIImage?
    if !isLiveSource {
      ci = staticCIImage
    } else if isPaused, let cg = displayImage {
      ci = CIImage(cgImage: cg)
    } else {
      ci = nil
    }
    guard let ci else { return }
    if staticInferenceInFlight {
      pendingStaticRerun = true
      return
    }
    staticInferenceInFlight = true
    pendingStaticRerun = false
    let generation = inferenceGeneration
    inferenceQueue.async { [weak self] in
      guard let self, let predictor = self.predictorBox.predictor else {
        Task { @MainActor [weak self] in
          self?.staticInferenceInFlight = false
        }
        return
      }
      let result = predictor.predictOnImage(image: ci)
      Task { @MainActor [weak self] in
        guard let self else { return }
        self.staticInferenceInFlight = false
        if self.inferenceGeneration == generation {
          self.publish(result: result, cgImage: nil)
        }
        if self.pendingStaticRerun {
          self.pendingStaticRerun = false
          self.runOnCurrentStaticFrame()
        }
      }
    }
  }

  /// Lock-gated live frame path: retains the latest live buffer while paused or busy (so still window captures
  /// always catch up on resume, model switch, or scroll settle) and supports `Segmenter`'s async mask callback.
  private nonisolated func ingestLivePixelBuffer(
    _ buffer: CVPixelBuffer, transform: CGAffineTransform = .identity
  ) {
    let retained = UncheckedSendable(buffer)
    let shouldDispatch: Bool = liveState.withLock { state in
      guard state.mode != .stopped else { return false }
      state.latest = (retained, transform)
      guard state.mode == .running else {
        state.needsProcess = true
        return false
      }
      if state.busy {
        // Recover if an async predictor cleared `isUpdating` on error without calling `on(result:)`.
        if let predictor = state.inFlightPredictor, !predictor.isUpdating {
          state.busy = false
          state.inFlightPredictor = nil
          state.activeRelay = nil
        } else {
          state.needsProcess = true
          return false
        }
      }
      state.busy = true
      state.needsProcess = false
      return true
    }
    guard shouldDispatch else { return }
    processLiveBuffer(retained, transform: transform)
  }

  private nonisolated func processLiveBuffer(
    _ retainedBuffer: UncheckedSendable<CVPixelBuffer>, transform: CGAffineTransform
  ) {
    inferenceQueue.async { [weak self] in
      guard let self else { return }
      guard let generation = self.liveState.withLock({ $0.mode == .running ? $0.generation : nil })
      else {
        self.finishLiveSlot(predictor: nil)
        return
      }
      guard let predictor = self.predictorBox.predictor, !predictor.isUpdating else {
        self.liveState.withLock {
          if $0.mode == .running, $0.latest != nil { $0.needsProcess = true }
          if $0.inFlightPredictor == nil { $0.busy = false }
        }
        return
      }

      var ci = CIImage(cvPixelBuffer: retainedBuffer.value)
      let cgImage: CGImage?
      let orientedBuffer: CVPixelBuffer
      if !transform.isIdentity {
        ci = ci.oriented(Self.exifOrientation(for: transform))
        cgImage = self.queueCIContext.createCGImage(ci, from: ci.extent)
        orientedBuffer = self.renderToPixelBuffer(ci) ?? retainedBuffer.value
      } else {
        cgImage = self.queueCIContext.createCGImage(ci, from: ci.extent)
        orientedBuffer = retainedBuffer.value
      }

      // Real-time fast path: skips 2D annotation drawing and unused per-instance masks.
      let relay = FrameResultRelay { [weak self, weak predictor] result in
        let finished = predictor
        finished?.isUpdating = false
        self?.finishLiveSlot(predictor: finished)
        Task { @MainActor [weak self] in
          guard let self, self.isLiveSource, !self.isPaused,
            self.inferenceGeneration == generation
          else { return }
          self.selectedDetectionIndex = nil
          self.publish(result: result, cgImage: cgImage)
        }
      }

      predictor.isUpdating = true
      self.liveState.withLock {
        $0.inFlightPredictor = predictor
        $0.activeRelay = relay
      }
      predictor.predict(
        pixelBuffer: orientedBuffer, onResultsListener: relay, onInferenceTime: nil)

      // Synchronous error path: `predict` cleared `isUpdating` without invoking `on(result:)`.
      if !predictor.isUpdating {
        self.finishLiveSlot(predictor: predictor)
      }
    }
  }

  private nonisolated func finishLiveSlot(predictor: BasePredictor?) {
    let next: (UncheckedSendable<CVPixelBuffer>, CGAffineTransform)? = liveState.withLock { state in
      guard state.inFlightPredictor === predictor else { return nil }
      state.inFlightPredictor = nil
      state.activeRelay = nil
      if state.mode == .running, state.needsProcess, let latest = state.latest {
        state.needsProcess = false
        return latest
      }
      state.busy = false
      return nil
    }
    if let (buf, xform) = next {
      processLiveBuffer(buf, transform: xform)
    }
  }

  private func publish(result: YOLOResult, cgImage: CGImage?) {
    if let cgImage {
      displayImage = cgImage
      frameVersion &+= 1
    }
    latestResult = result
    resultVersion &+= 1
    let fps = result.fps ?? (result.speed > 0 ? 1.0 / result.speed : 0)
    fpsText = String(format: "%.1f FPS", fps)
    let total = result.preMs + result.inferenceMs + result.postMs
    breakdownText =
      total > 0
      ? String(
        format: "%.1f pre · %.1f infer · %.1f post",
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

  private nonisolated func renderToPixelBuffer(_ image: CIImage) -> CVPixelBuffer? {
    let width = Int(image.extent.width)
    let height = Int(image.extent.height)
    guard width > 0, height > 0 else { return nil }
    var out: CVPixelBuffer?
    CVPixelBufferCreate(
      nil, width, height, kCVPixelFormatType_32BGRA,
      [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &out)
    guard let out else { return nil }
    let translated = image.transformed(
      by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
    queueCIContext.render(translated, to: out)
    return out
  }
}

private struct UncheckedSendable<T>: @unchecked Sendable {
  let value: T
  init(_ value: T) { self.value = value }
}

private final class PredictorBox: @unchecked Sendable {
  /// Accessed exclusively on `inferenceQueue`.
  var predictor: BasePredictor?
}

private final class FrameResultRelay: ResultsListener, @unchecked Sendable {
  private let handler: @Sendable (YOLOResult) -> Void
  init(_ handler: @escaping @Sendable (YOLOResult) -> Void) { self.handler = handler }
  func on(result: YOLOResult) { handler(result) }
}

private func copyToTempMovie(_ url: URL) throws -> URL {
  let copy = FileManager.default.temporaryDirectory
    .appendingPathComponent(UUID().uuidString)
    .appendingPathExtension(url.pathExtension)
  try FileManager.default.copyItem(at: url, to: copy)
  return copy
}

private struct PickedMovie: Transferable {
  let url: URL
  static var transferRepresentation: some TransferRepresentation {
    FileRepresentation(contentType: .movie) { movie in
      SentTransferredFile(movie.url)
    } importing: { received in
      Self(url: try copyToTempMovie(received.file))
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

  func start() async -> Bool {
    await withCheckedContinuation { continuation in
      queue.async { [self] in
        let external = AVCaptureDevice.DiscoverySession(
          deviceTypes: [.external, .builtInWideAngleCamera], mediaType: .video,
          position: .unspecified
        ).devices.first
        guard let device = external ?? AVCaptureDevice.systemPreferredCamera,
          let input = try? AVCaptureDeviceInput(device: device),
          session.canAddInput(input)
        else {
          continuation.resume(returning: false)
          return
        }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
          kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else {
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
    SCStreamOutput, SCStreamDelegate, @unchecked Sendable
  {
    private let queue = DispatchQueue(label: "vision-window-capture")
    private let onPicked: @MainActor @Sendable (VisionWindowCaptureBridge) -> Bool
    private let onFrame: @Sendable (CVPixelBuffer) -> Void
    private let onCancel: @Sendable (VisionWindowCaptureBridge) -> Void
    private let onError: @Sendable (VisionWindowCaptureBridge, String) -> Void
    private let streamLock = OSAllocatedUnfairLock<SCStream?>(initialState: nil)

    init(
      onPicked: @escaping @MainActor @Sendable (VisionWindowCaptureBridge) -> Bool,
      onFrame: @escaping @Sendable (CVPixelBuffer) -> Void,
      onCancel: @escaping @Sendable (VisionWindowCaptureBridge) -> Void,
      onError: @escaping @Sendable (VisionWindowCaptureBridge, String) -> Void
    ) {
      self.onPicked = onPicked
      self.onFrame = onFrame
      self.onCancel = onCancel
      self.onError = onError
    }

    @MainActor
    func presentPicker() {
      let picker = SCContentSharingPicker.shared
      picker.add(self)
      picker.isActive = true
      picker.present()
    }

    @MainActor
    func stop() {
      let picker = SCContentSharingPicker.shared
      picker.remove(self)
      picker.isActive = false
      let active = streamLock.withLock { s -> SCStream? in
        defer { s = nil }
        return s
      }
      Task { try? await active?.stopCapture() }
    }

    func contentSharingPicker(_: SCContentSharingPicker, didCancelFor _: SCStream?) {
      onCancel(self)
    }

    func contentSharingPicker(
      _: SCContentSharingPicker, didUpdateWith filter: SCContentFilter, for _: SCStream?
    ) {
      let stream = SCStream(
        filter: filter, configuration: SCStreamConfiguration(), delegate: self)
      let previous = streamLock.withLock { s -> SCStream? in
        defer { s = stream }
        return s
      }
      do {
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        Task {
          try? await previous?.stopCapture()
          guard await onPicked(self), self.streamLock.withLock({ $0 === stream }) else { return }
          do {
            try await stream.startCapture()
            if !self.streamLock.withLock({ $0 === stream }) {
              try? await stream.stopCapture()
            }
          } catch {
            self.onError(self, "Window capture failed: \(error.localizedDescription)")
          }
        }
      } catch {
        onError(self, "Window capture failed: \(error.localizedDescription)")
      }
    }

    func contentSharingPickerStartDidFailWithError(_ error: any Error) {
      onError(self, "Window capture failed: \(error.localizedDescription)")
    }

    func stream(_: SCStream, didStopWithError error: any Error) {
      onCancel(self)
    }

    func stream(
      _: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType
    ) {
      guard type == .screen,
        let attachments = CMSampleBufferGetSampleAttachmentsArray(
          sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
        let statusRaw = attachments.first?[.status] as? Int,
        let status = SCFrameStatus(rawValue: statusRaw),
        status == .complete || status == .started,
        let buffer = CMSampleBufferGetImageBuffer(sampleBuffer)
      else { return }
      onFrame(buffer)
    }
  }
#endif

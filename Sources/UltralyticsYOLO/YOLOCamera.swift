// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO Package, providing real-time camera-based object detection.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  YOLOCamera is a SwiftUI wrapper around YOLOView that runs real-time inference on the device camera. It manages
//  camera setup, frame capture, model loading, and inference, and forwards results through an optional callback.

#if !os(visionOS)
  import AVFoundation
  import SwiftUI

  /// A SwiftUI view that provides real-time camera-based object detection using YOLO models.
  public struct YOLOCamera: View {
    public let modelPathOrName: String?
    public let modelURL: URL?
    public let task: YOLOTask
    public let cameraPosition: AVCaptureDevice.Position
    public let onDetection: ((YOLOResult) -> Void)?

    /// Creates a camera view that loads a model from the app bundle or a local file path.
    ///
    /// - Parameters:
    ///   - modelPathOrName: A resource name to look up in the main bundle (e.g. `"yolo11n"` — the
    ///     initializer searches for `.mlmodelc` then `.mlpackage`; a bundled Core AI model needs its
    ///     `.aimodel` extension in the name) or an absolute filesystem path
    ///     to a `.mlmodel`/`.mlpackage`/`.mlmodelc`/`.aimodel` file.
    ///   - task: The YOLO task to run (detect/segment/semantic/depth/classify/pose/obb). Defaults to `.detect`.
    ///   - cameraPosition: Which camera to use. Defaults to `.back`.
    ///   - onDetection: Optional callback fired with each frame's inference result.
    public init(
      modelPathOrName: String,
      task: YOLOTask = .detect,
      cameraPosition: AVCaptureDevice.Position = .back,
      onDetection: ((YOLOResult) -> Void)? = nil
    ) {
      self.modelPathOrName = modelPathOrName
      self.modelURL = nil
      self.task = task
      self.cameraPosition = cameraPosition
      self.onDetection = onDetection
    }

    /// Creates a camera view that loads a model from a local file URL.
    ///
    /// - Parameters:
    ///   - url: Local file URL pointing at a `.mlmodel`, `.mlpackage`, `.mlmodelc`, or `.aimodel` on disk. To use a
    ///     remote model, download it first (e.g. with `YOLOModelDownloader`) and pass the resulting file URL.
    ///   - task: The YOLO task to run (detect/segment/semantic/depth/classify/pose/obb). Defaults to `.detect`.
    ///   - cameraPosition: Which camera to use. Defaults to `.back`.
    ///   - onDetection: Optional callback fired with each frame's inference result.
    public init(
      url: URL,
      task: YOLOTask = .detect,
      cameraPosition: AVCaptureDevice.Position = .back,
      onDetection: ((YOLOResult) -> Void)? = nil
    ) {
      self.modelPathOrName = nil
      self.modelURL = url
      self.task = task
      self.cameraPosition = cameraPosition
      self.onDetection = onDetection
    }

    public var body: some View {
      YOLOViewRepresentable(
        modelPathOrName: modelPathOrName,
        modelURL: modelURL,
        task: task,
        cameraPosition: cameraPosition
      ) { result in
        self.onDetection?(result)
      }
    }
  }

  struct YOLOViewRepresentable: UIViewRepresentable {
    let modelPathOrName: String?
    let modelURL: URL?
    let task: YOLOTask
    let cameraPosition: AVCaptureDevice.Position
    let onDetection: ((YOLOResult) -> Void)?

    func makeUIView(context: Context) -> YOLOView {
      let modelPath = modelURL?.path ?? modelPathOrName ?? ""
      assert(!modelPath.isEmpty, "Either modelPathOrName or modelURL must be provided")
      let view = YOLOView(frame: .zero, modelPathOrName: modelPath, task: task)
      if cameraPosition == .front {
        view.pendingCameraPosition = .front
      }
      return view
    }

    func updateUIView(_ uiView: YOLOView, context: Context) {
      uiView.onDetection = onDetection
    }
  }
#endif

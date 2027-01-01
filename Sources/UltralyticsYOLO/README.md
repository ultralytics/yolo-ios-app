<a href="https://www.ultralytics.com"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# YOLO Swift Package: Simple, Powerful YOLO Integration in Swift

The YOLO Swift Package provides an easy way to integrate Core ML- and Core AI-exported [Ultralytics YOLO](https://docs.ultralytics.com) models into your native Swift applications. It supports multiple computer vision tasks, including [Object Detection](https://docs.ultralytics.com/tasks/detect), [Instance Segmentation](https://docs.ultralytics.com/tasks/segment), [Semantic Segmentation](https://docs.ultralytics.com/tasks/semantic), Depth Estimation, [Image Classification](https://docs.ultralytics.com/tasks/classify), [Pose Estimation](https://docs.ultralytics.com/tasks/pose), and [Oriented Bounding Box Detection](https://docs.ultralytics.com/tasks/obb). With minimal code, you can add powerful YOLO-based features to your app and leverage real-time inference with camera streams in both [SwiftUI](https://developer.apple.com/xcode/swiftui/) and [UIKit](https://developer.apple.com/documentation/uikit).

[![Ultralytics Actions](https://github.com/ultralytics/yolo-ios-app/actions/workflows/format.yml/badge.svg)](https://github.com/ultralytics/yolo-ios-app/actions/workflows/format.yml)
[![Ultralytics Discord](https://img.shields.io/discord/1089800235347353640?logo=discord&logoColor=white&label=Discord&color=blue)](https://discord.com/invite/ultralytics)
[![Ultralytics Forums](https://img.shields.io/discourse/users?server=https%3A%2F%2Fcommunity.ultralytics.com&logo=discourse&label=Forums&color=blue)](https://community.ultralytics.com)
[![Ultralytics Reddit](https://img.shields.io/reddit/subreddit-subscribers/ultralytics?style=flat&logo=reddit&logoColor=white&label=Reddit&color=blue)](https://reddit.com/r/ultralytics)

- [✨ Features](#-features)
- [📋 Requirements](#-requirements)
- [🚀 Installation](#-installation)
- [💡 Usage](#-usage)
  - [YOLO Class (Inference)](#yolo-class-inference)
  - [YOLOCamera / YOLOView (Real-Time Camera Inference)](#yolocamera--yoloview-real-time-camera-inference)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)

## ✨ Features

- ✅ **Simple API**: Easily utilize Core ML and Core AI YOLO models with Python-like code syntax in [Swift](https://developer.apple.com/swift/).
- ✅ **Multiple Task Support**: Handles Object Detection, Instance Segmentation, Semantic Segmentation, Depth Estimation, Classification, Pose Estimation, and Oriented Bounding Box Detection tasks seamlessly. Explore more about these tasks in the [Ultralytics documentation](https://docs.ultralytics.com/tasks).
- ✅ **SwiftUI / UIKit Integration**: Includes pre-built view components for straightforward integration of real-time camera inference.
- ✅ **URL-Based Model Loading**: Load models directly from remote URLs with automatic downloading and caching via the `YOLO` class.
- ✅ **Zero Dependencies**: Pure Swift built only on Apple's first-party frameworks (Foundation, Core ML, Core AI, Vision, Accelerate, Compression) — **no third-party packages** to vet, license, or keep up to date. Even ZIP extraction for downloaded models is handled by a small, self-contained extractor, so the package installs instantly via [Swift Package Manager](https://www.swift.org/package-manager/) with nothing to resolve.

**Compatibility note:** `YOLOTask.semantic` and `YOLOTask.depth` are public enum cases for semantic segmentation and depth estimation. Apps with exhaustive `switch` statements over `YOLOTask` should add these cases or include a `default`.

## 📋 Requirements

| Platform | Minimum Version | Notes                                                   |
| -------- | --------------- | ------------------------------------------------------- |
| iOS      | 13.0+           | iPhone, iPad, and Mac (via Mac Catalyst)                |
| visionOS | 1.0+            | Inference, Core ML, and Core AI (27.0+); no `YOLOView`  |

- **Swift 5.10+**: Required for modern language features.
- **Xcode 15.3+**: Required for Swift 5.10 (the package's `swift-tools-version`) and the modern [Swift Concurrency](https://developer.apple.com/documentation/swift/concurrency) APIs. Download from the [Apple Developer site](https://developer.apple.com/xcode/). Xcode 26 or later is recommended on recent macOS versions.

## 🚀 Installation

### Swift Package Manager

In Xcode, navigate to `File > Add Packages...` and enter the repository URL:

```
https://github.com/ultralytics/yolo-ios-app.git
```

Select the repository when it appears, then choose the `main` branch or the latest version tag.

In the "Choose Package Products for yolo-ios-app" dialog, add the `UltralyticsYOLO` product to your app target and click **Add Package**.

Alternatively, declare the dependency in your own `Package.swift`:

```swift
// In your Package.swift dependencies array
dependencies: [
    .package(url: "https://github.com/ultralytics/yolo-ios-app.git", from: "8.9.28")
]

// In your target's dependencies
.target(
    name: "YourTarget",
    dependencies: [
        .product(name: "UltralyticsYOLO", package: "yolo-ios-app") // Use the package name defined above
    ]
)
```

Once added, the package is integrated automatically.

CocoaPods is not supported: 8.9.24 is the last release on CocoaPods trunk, and the `v8.9.25` tag is the last with a
podspec.

## 💡 Usage

The YOLO Swift Package primarily provides two main components: the **`YOLO` class** for inference and **`YOLOCamera` / `YOLOView`** for real-time camera integration.

### Import

Start by importing the package in your Swift files:

```swift
import UltralyticsYOLO
```

### YOLO Class (Inference)

Use the `YOLO` class for performing inference on static images ([`UIImage`](https://developer.apple.com/documentation/uikit/uiimage), `CIImage`, `CGImage`), image file paths, or URLs. It supports Object Detection, Instance Segmentation, Semantic Segmentation, Depth Estimation, Classification, Pose Estimation, and Oriented Bounding Box Detection.

Initialize the `YOLO` class with a valid Ultralytics YOLO model exported to Core ML or Core AI format. You can load an official model from a remote URL, point to your own local `.mlpackage`, `.mlmodelc`, or `.aimodel`, or reference a model already included in your app [bundle](https://developer.apple.com/documentation/foundation/bundle).

```swift
import UltralyticsYOLO
import UIKit

// --- Initialization ---
// Start with an official Ultralytics model URL.
// The model is downloaded once, cached, and then loaded from disk on later runs.
var model: YOLO?
let officialModelURL = URL(
    string: "https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/yolo26n.mlpackage.zip"
)!
model = YOLO(url: officialModelURL, task: .detect) { result in
    switch result {
    case .success:
        print("Model ready")
    case .failure(let error):
        print("Failed to load model: \(error)")
    }
}

// Or load your own fine-tuned Core ML export from disk.
model = YOLO("/path/to/your-custom-model.mlpackage", task: .detect) { result in
    // handle result
    _ = result
}

// Opt in to Core AI on iOS 27 and later devices by passing an `.aimodel` path or an `.aimodel.zip` URL. On an earlier
// iOS version or in the iOS Simulator it fails with `PredictorError.coreAIUnavailable`.
if BasePredictor.isCoreAIAvailable {
    model = YOLO("/path/to/yolo26n.aimodel", task: .detect) { result in
        _ = result
    }
    model = YOLO(
        url: URL(string: "https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/yolo26n.aimodel.zip")!,
        task: .detect
    ) { result in
        _ = result
    }
}

// Or load a model you've bundled into your app by resource name.
model = YOLO("yolo26n", task: .detect) { result in
    // handle result
    _ = result
}

// --- Inference ---
// Once the load completion has fired, call the model with any supported input type.
guard let model = model, let image = UIImage(named: "your_image_name") else { return }

let output: YOLOResult = model(image)   // UIImage overload; also accepts CIImage, CGImage,
                                        // a bundle resource name, or a local file path.

// Detection boxes (applies to .detect, .segment, .pose, and similar tasks).
for box in output.boxes {
    print("\(box.cls) — conf \(box.conf) at \(box.xywh)")
}

// Task-specific fields on YOLOResult:
//   .masks           — Segmenter  (combined mask CGImage + per-instance mask arrays)
//   .semanticMask    — SemanticSegmenter (dense class map + overlay CGImage)
//   .depthMap        — DepthEstimator (metric values + colorized CGImage)
//   .probs           — Classifier (top1 / top5 labels and scores)
//   .keypointsList   — PoseEstimator
//   .obb             — ObbDetector (oriented bounding boxes)
```

Depth estimation stretches the whole image to the model input, matching Ultralytics validation and calibration.
`DepthMap.width` and `height` are the model output dimensions (640×640 for official models); the full map covers the
original image without cropped padding. Scale it to the original image dimensions when mapping pixels to depth.

Annotations color each class from the model's optional `colors` metadata (one `#rrggbb` per class id), falling back to
the default Ultralytics palette, and label it in the system font (`DetectionLabelStyle`). Custom overlays get the same
colors from `classColor(box.index, colors: output.colors)`, whose `color` and `textColor` are resolved once per model,
or draw boxes with `BoundingBoxView(fontSize:)` (`addToLayer`, `show`, `hide`).

To run one function of a multifunction model, such as several input sizes merged into one package with coremltools'
`MultiFunctionDescriptor`, create the predictor with `functionName`. `nil` loads the default function (`main` for Core
AI). Core ML needs iOS 18 or later to select a function and fails with `PredictorError.functionNameUnavailable` on
earlier versions.

```swift
BasePredictor.create(for: .detect, modelURL: modelURL, functionName: "landscape") { result in
    guard case .success(let predictor) = result, let image = CIImage(image: uiImage) else { return }
    let output: YOLOResult = predictor.predictOnImage(image: image)
    print(output.boxes.count)
}
```

### YOLOCamera / YOLOView (Real-Time Camera Inference)

The package provides convenient SwiftUI (`YOLOCamera`) and UIKit (`YOLOView`) components for real-time inference using the device's camera stream. Add these views to your layout, and they handle the camera input and on-device model inference automatically.

**Note:** If you use the real-time camera feature, be sure to add "Privacy - Camera Usage Description" to your app's Info.plist.

#### SwiftUI Example

```swift
import UltralyticsYOLO
import SwiftUI

struct CameraView: View {
    var body: some View {
        // Real-time inference using a model bundled in the app (e.g. yolo26n-seg.mlpackage
        // added to the app target). To use an official hosted asset, download and unzip it
        // first (e.g. with `YOLOModelDownloader`) and pass its local path or file URL.
        YOLOCamera(
            modelPathOrName: "yolo26n-seg",
            task: .segment,
            cameraPosition: .back
        ) { result in
            // Called once per processed frame.
            print("Detected \(result.boxes.count) objects")
        }
        .edgesIgnoringSafeArea(.all)
    }
}

// Alternative: use your own custom model already included in the app bundle.
struct CameraViewWithBundledModel: View {
    var body: some View {
        YOLOCamera(
            modelPathOrName: "my-custom-yolo-seg",
            task: .segment,
            cameraPosition: .back
        )
        .edgesIgnoringSafeArea(.all)
    }
}
```

#### UIKit Example

```swift
import AVFoundation
import UIKit
import UltralyticsYOLO

class CameraViewController: UIViewController {
    var yoloView: YOLOView?

    override func viewDidLoad() {
        super.viewDidLoad()

        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            DispatchQueue.main.async {
                guard let self, granted else {
                    print("Camera permission denied")
                    return
                }
                let view = YOLOView(
                    frame: self.view.bounds,
                    modelPathOrName: "my-custom-yolo-seg", // Bundle resource name
                    task: .segment
                )
                view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
                view.onDetection = { result in
                    print("\(result.boxes.count) detections")
                }
                self.view.addSubview(view)
                self.yoloView = view
            }
        }
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        yoloView?.resume()
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        yoloView?.stop()
    }
}
```

With just a few lines of code, you can integrate real-time, YOLO-based inference into your application's camera feed. For more advanced use cases, explore the customization options available for these components.

`YOLOView.scanQRCode(completion:)` reads one QR value from the existing camera stream while model inference pauses. `cancelQRCodeScan()` completes with `nil`; both completion paths return the same preview to live inference, including when scanning started from a paused preview. The shared `QRCodeScan` decoder also serves the Flutter camera owner.

Buttons added to `YOLOView.toolbar` are laid out after Share; every button gets an equal slot, with Info last and play/pause sharing one slot.

A failed `YOLOView.setModel` keeps the current predictor, task, model name, and overlay configuration. Replacement state is committed only after the new predictor loads successfully.

## ⚙️ How to Obtain YOLO Core ML Models

You can use the official hosted assets, export the official matrix yourself, or load your own fine-tuned Core ML model.

### Official Hosted Assets

Official Core ML assets are hosted in [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0). They are int8 `.mlpackage.zip` archives named by model ID, for example `yolo26n.mlpackage.zip`, `yolo26n-seg.mlpackage.zip`, and `yolo26x-obb.mlpackage.zip`. Classification uses a fixed 224 × 224 input; every other task uses 640 × 640.

| Runtime asset                 | Used by                                      | Release                                                                                          |
| ----------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Core ML int8 `.mlpackage.zip` | iOS app, Swift package, Flutter on iOS/macOS | [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0)         |
| LiteRT int8 `.tflite`         | Flutter on Android                           | [yolo-flutter-app `v0.7.0`](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) |

URL patterns:

- Core ML: `https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/<model>.mlpackage.zip`
- LiteRT: `https://github.com/ultralytics/yolo-flutter-app/releases/download/v0.7.0/<model>_int8.tflite`

Core ML (`.mlpackage`) remains the default. Core AI (`.aimodel`) is an opt-in for iOS 27 and later devices: pass an `.aimodel` path or an `.aimodel.zip` URL. It is not available on earlier iOS versions or in the iOS Simulator. The official opt-in assets are INT8 `.aimodel.zip` archives with the same model IDs in the same `v8.3.0` release; both formats carry the same Ultralytics metadata, `BasePredictor.isCoreAIAvailable` tells you whether the current device can run them, and [docs/performance.md](../../docs/performance.md#-core-ai-backend) records the measured trade-offs.

The `YOLO` class can load a Core ML or Core AI release URL directly; it downloads once and caches the model locally (compiling Core ML models; Core AI models are specialized by the system on first load). If you download manually, unzip the `.mlpackage.zip` asset and add the `.mlpackage` to your app target's "Copy Bundle Resources" build phase.

The [repository root README](../../README.md#-official-model-assets) is the authoritative reference for official model properties, including `imgsz`, `quantize`, `nms`, graph metadata, calibration, postprocessing, and release hosting.

### Reproduce The Official Core ML And Core AI Assets

The published `v8.3.0` binary properties are recorded in the
[repository root README](../../README.md#-official-model-assets). The export workflow in
[`scripts/export-models.py`](../../scripts/export-models.py) defines the official task/size matrix, Core ML int8
and Core AI int8 settings, `.mlpackage.zip` and `.aimodel.zip` packaging, the optional local app-copy step, and optional GitHub release upload.

```bash
uv venv --python 3.13 .venv
uv pip install "ultralytics[export-coreml]>=8.4.142"
uv run python scripts/export-models.py
```

Use `--copy-to-app` to copy exported packages into `YOLOiOSApp/Models/<Task>/` for local app testing. Use
`--upload --repo ultralytics/yolo-ios-app --tag v8.3.0` to replace the generated archives in the existing release.

With `ultralytics>=8.4.142`, use `nms=False` to reproduce the shipped NMS-free Core ML assets, where detect, segment,
pose, and OBB use the one-to-one head. For the opt-in Core AI assets pass `--formats coreai` to the script, or export
with `format="coreai", quantize=8` and the task's calibration `data` (macOS 26 or later on Apple silicon, `ultralytics>=8.4.252`, `coreai-torch>=0.4.2`, `coreai-opt>=0.5.0`). Core AI assets keep the raw one-to-many head, which the SDK decodes with its existing Swift NMS and
which measured about twice as fast on device ([docs/performance.md](../../docs/performance.md#-core-ai-backend)).
Semantic, depth, and classification retain their native outputs. For Core ML, use `nms=None` for raw one-to-many
outputs with Swift-side NMS, or `nms=True` for embedded NMS on supported tasks. Core AI has no NMS operator, so
`nms=True` does not apply to it. With `useGpu: true` (hardware acceleration) Core AI prefers the Neural Engine, with
the GPU and CPU as fallbacks; `useGpu: false` pins it to the CPU. The predictors decode the actual Vision observations and tensor
layouts of either backend by shape, so existing YOLO11 and YOLO26 assets and both heads remain supported.

## 🤝 Contributing

Contributions are welcome! Whether it's bug reports, feature requests, or code contributions, please feel free to open an issue or submit a pull request on the [GitHub repository](https://github.com/ultralytics/yolo-ios-app). Check the [contributing guide](https://docs.ultralytics.com/help/contributing) for more details on how to get involved. We appreciate your help in making this package better! You can also join the conversation on [Discord](https://discord.com/invite/ultralytics).

## 📜 License

This project is licensed under the [AGPL-3.0 License](https://opensource.org/license/agpl-3.0). See the [LICENSE](https://github.com/ultralytics/yolo-ios-app/blob/main/LICENSE) file for details. For alternative licensing options, please visit [Ultralytics Licensing](https://www.ultralytics.com/license).

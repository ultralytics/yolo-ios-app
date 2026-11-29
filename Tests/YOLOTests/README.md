<a href="https://www.ultralytics.com"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# YOLO Test Guide

Welcome to the testing guide for the Ultralytics YOLO iOS application. This directory contains comprehensive tests designed to ensure the robustness and correctness of the [Ultralytics YOLO](https://docs.ultralytics.com) framework integration within the iOS environment. To execute model-backed tests successfully, run the repository model downloader first; it fetches the same seven nano Core ML assets that the main app bundles at build time.

## 🧪 Preparation Before Testing

Follow these steps to set up your testing environment.

### 1. Download the Required Nano Models

From the repository root, run:

```bash
bash scripts/download-models.sh
```

The script downloads the seven nano `.mlpackage` files into `Tests/YOLOTests/Resources/` and copies them into `YOLOiOSApp/Models/<Task>/` so the main app bundle uses the same assets. The `.mlpackage` directories are intentionally gitignored and are not committed to the repository. The tests run on the iOS Simulator, which does not ship Core AI, so they cover the Core ML backend and the shared decoders; the opt-in Core AI backend is validated on an iOS 27 device ([docs/performance.md](../../docs/performance.md#-core-ai-backend)).

### 2. Check the Test Resource Directory

Verify that the following directory exists within your project structure:

```
Tests/YOLOTests/Resources/
```

If this directory is missing, create it using the terminal:

```bash
mkdir -p Tests/YOLOTests/Resources/
```

### 3. Confirm the Required Model Files

The tests require specific [Core ML](https://developer.apple.com/documentation/coreml) model files (`.mlpackage`). Ensure you have the following files ready:

- `yolo26n.mlpackage`: Standard [object detection](https://docs.ultralytics.com/tasks/detect) model.
- `yolo26n-seg.mlpackage`: Model for [instance segmentation](https://docs.ultralytics.com/tasks/segment).
- `yolo26n-sem.mlpackage`: Model for [semantic segmentation](https://docs.ultralytics.com/tasks/semantic).
- `yolo26n-depth.mlpackage`: Model for monocular depth estimation.
- `yolo26n-cls.mlpackage`: Model for [image classification](https://docs.ultralytics.com/tasks/classify).
- `yolo26n-pose.mlpackage`: Model for [pose estimation](https://docs.ultralytics.com/tasks/pose).
- `yolo26n-obb.mlpackage`: Model for [oriented bounding box (OBB)](https://docs.ultralytics.com/tasks/obb) detection.

### 4. Alternative Manual Acquisition

The automated downloader is the recommended path. You can also obtain compatible `.mlpackage` files using one of the following manual methods:

#### Method 1: Download and Convert Official Models

1.  Download the base [PyTorch](https://pytorch.org/) (`.pt`) models from the [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics) releases or train your own.
2.  Convert these models to the Core ML format using the Ultralytics [`export` mode](https://docs.ultralytics.com/modes/export). You'll need a [Python](https://www.python.org/) environment with `ultralytics[export-coreml]>=8.4.142` installed (see the [Ultralytics Quickstart guide](https://docs.ultralytics.com/quickstart) for installation).

```python
from ultralytics import YOLO
from ultralytics.utils.downloads import zip_directory


def export_and_zip_yolo_models(
    model_types=("", "-seg", "-sem", "-depth", "-cls", "-pose", "-obb"),
    model_sizes=("n", "s", "m", "l", "x"),
):
    """Exports YOLO26 models to Core ML format and optionally zips the output packages."""
    for model_type in model_types:
        # Square exports are best when the same model is used for both portrait and landscape.
        # Ultralytics imgsz order is [height, width]; use [640, 384] for portrait-only or
        # [384, 640] for landscape-only. Use orientation-only shapes only when locked to that orientation.
        imgsz = 224 if "cls" in model_type else 640
        for size in model_sizes:
            model_name = f"yolo26{size}{model_type}"
            model = YOLO(f"{model_name}.pt")
            model.export(format="coreml", quantize=8, imgsz=[imgsz, imgsz], nms=False)
            zip_directory(f"{model_name}.mlpackage").rename(f"{model_name}.mlpackage.zip")


# Execute with default parameters
export_and_zip_yolo_models()
```

#### Method 2: Download Pre-Exported Core ML Models

Download pre-exported Core ML models from the [YOLO iOS App releases page](https://github.com/ultralytics/yolo-ios-app/releases). If you download zipped `.mlpackage` assets, unzip them before placing the model packages in `Tests/YOLOTests/Resources/`.

### 5. Place Manually Acquired Model Files

If you do not use `scripts/download-models.sh`, move or copy the manually acquired `.mlpackage` files into the designated resource directory:

```
Tests/YOLOTests/Resources/
```

Ensure the filenames match exactly those listed in step 3.

## ▶️ Running the Tests

With the model files correctly placed, run the test suite with [Xcode](https://developer.apple.com/xcode/) or `xcodebuild` against an iOS simulator. The package imports iOS-only frameworks such as `UIKit`, so `swift test` is not a reliable path for this target.

### Using Xcode

1.  Open the `Package.swift` file located in the root directory of the [yolo-ios-app repository](https://github.com/ultralytics/yolo-ios-app) using Xcode.
2.  Wait for Xcode to load the Swift package.
3.  Select **Product** > **Test** from the menu bar, or use the shortcut **⌘U**.

Xcode will build the package and execute all the tests defined in the `YOLOTests` target.

### Using xcodebuild

From the repository root, run the following, with a simulator UDID from `xcrun simctl list devices available`:

```bash
xcodebuild \
  -scheme UltralyticsYOLO \
  -sdk iphonesimulator \
  -destination "platform=iOS Simulator,id=<SIMULATOR_UDID>" \
  build test
```

## 🛠️ Troubleshooting

Encountering issues? Here are some common problems and solutions:

### "Test model file not found" Error

If you receive an error message indicating that a model file could not be found:

1.  **Verify Path:** Double-check that all required `.mlpackage` files are present directly inside the `Tests/YOLOTests/Resources/` directory.
2.  **Verify Filenames:** Ensure the filenames exactly match the required names (e.g., `yolo26n.mlpackage`, `yolo26n-seg.mlpackage`, etc.). Check for typos or incorrect extensions.
3.  **Check `Package.swift`:** Confirm that the `Resources` directory is correctly specified as a resource for the `YOLOTests` target in the `Package.swift` file. See the [Swift Package Manager documentation](https://developer.apple.com/documentation/xcode/bundling-resources-with-a-swift-package) for details on resource bundling.

### Other Issues

If tests fail or you encounter other problems:

1.  **Xcode Version:** Ensure your installed Xcode version supports Swift 5.10 and has an iOS 16 or later simulator runtime.
2.  **iOS Target:** The package's minimum deployment target is [iOS](https://www.apple.com/os/ios/) 13.0, and CI builds the test suite with `IPHONEOS_DEPLOYMENT_TARGET=16.0` and runs it on an iOS 27 simulator. Make sure your testing environment (simulator or device) runs iOS 16.0 or later.
3.  **Framework Availability:** Confirm that the [Core ML](https://developer.apple.com/documentation/coreml) and [Vision frameworks](https://developer.apple.com/documentation/vision) are available and correctly linked in your build settings.
4.  **Consult Logs:** Examine the detailed test logs in Xcode or the terminal output for specific error messages that can help pinpoint the issue.
5.  **Check Ultralytics Docs:** Refer to the [Ultralytics documentation](https://docs.ultralytics.com) or the [FAQ section](https://docs.ultralytics.com/help/FAQ) for potential solutions and common issues. You might also find relevant discussions on the [Ultralytics Community Forums](https://community.ultralytics.com).

## Contributing

Contributions to enhance the tests or improve the iOS application are welcome! Please see the [Ultralytics Contributing Guide](https://docs.ultralytics.com/help/contributing) for more information on how to get started. Thank you for helping improve Ultralytics YOLO!

<a href="https://www.ultralytics.com"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# YOLO Package Examples

Welcome! This directory contains example Xcode projects demonstrating how to integrate the Ultralytics YOLO Package into your iOS applications. Explore how to leverage [Core ML](https://developer.apple.com/documentation/coreml) models for various [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) tasks directly on Apple devices.

## 🚀 Examples

We provide several sample apps built with both [SwiftUI](https://developer.apple.com/xcode/swiftui/) and [UIKit](https://developer.apple.com/documentation/uikit) to illustrate different use cases:

### YOLOSingleImageSwiftUI

- A straightforward SwiftUI application demonstrating inference on a single image selected from the user's photo library using an [Ultralytics YOLO](https://docs.ultralytics.com/models) Core ML model.

### YOLOSingleImageUIKit

- A simple UIKit application showcasing inference on a single image chosen from the photo library, powered by an Ultralytics YOLO Core ML model.

### YOLORealTimeSwiftUI

- An example SwiftUI app performing real-time [object detection](https://www.ultralytics.com/glossary/object-detection), instance segmentation, semantic segmentation, classification, pose estimation, or OBB detection using the device's camera feed.

### YOLORealTimeUIKit

- An example UIKit app implementing real-time inference from the live camera stream.

## 🛠️ Usage

Follow these steps to get the examples up and running:

1.  **Clone the Repository:**

    ```bash
    git clone https://github.com/ultralytics/yolo-ios-app.git
    cd yolo-ios-app/ExampleApps
    ```

2.  **Open an Example Project:** Navigate to the desired example directory (e.g., `YOLORealTimeSwiftUI`) and open the `.xcodeproj` file in [Xcode](https://developer.apple.com/xcode/).

3.  **Add a YOLO Core ML Model:** Drag and drop your chosen `.mlpackage` or `.mlmodel` file into the Xcode project navigator. Ensure it's added to the target membership of the application.

    #### Obtaining YOLO Core ML Models

    You have two primary ways to get Ultralytics YOLO models in [Core ML format](https://docs.ultralytics.com/integrations/coreml):
    - **Download Pre-Exported Models:** Download optimized Core ML [INT8](https://www.ultralytics.com/glossary/model-quantization) models directly from the [YOLO iOS App releases](https://github.com/ultralytics/yolo-ios-app/releases). Unzip the downloaded `.mlpackage.zip` asset and place the model package into your Xcode project. Core ML (`.mlpackage`) remains the default. Core AI (`.aimodel`, exported with `format="coreai", quantize=8` and calibration `data`) is an opt-in for iOS 27 and later devices: pass an `.aimodel` path or an `.aimodel.zip` URL to the package. It is not available on earlier iOS versions or in the iOS Simulator; see [docs/performance.md](../docs/performance.md#-core-ai-backend) for the trade-offs.
    - **Export Your Own Models:** Use the [`ultralytics` Python package](https://docs.ultralytics.com/quickstart) to export models tailored to your needs. This offers flexibility in choosing model types and configurations.

    - Install the export dependencies:

      ```bash
      uv venv --python 3.13 .venv
      uv pip install "ultralytics[export-coreml]>=8.4.142"
      ```

    - Run a Python script to [export](https://docs.ultralytics.com/modes/export):

      ```python
      from ultralytics import YOLO
      from ultralytics.utils.downloads import zip_directory


      def export_and_zip_yolo_models(
          model_types=("", "-seg", "-sem", "-depth", "-cls", "-pose", "-obb"),
          model_sizes=("n", "s", "m", "l", "x"),
      ):
          """Exports YOLO26 models to Core ML format and optionally zips the output packages."""
          for model_type in model_types:
              imgsz = [224, 224] if "cls" in model_type else [640, 640]  # official mobile input sizes
              for size in model_sizes:
                  model_name = f"yolo26{size}{model_type}"
                  model = YOLO(f"{model_name}.pt")
                  model.export(format="coreml", quantize=8, imgsz=imgsz, nms=False)
                  zip_directory(f"{model_name}.mlpackage").rename(f"{model_name}.mlpackage.zip")


      # Execute with default parameters
      export_and_zip_yolo_models()
      ```

      - Locate the exported `.mlpackage` file in your working directory (or the directory specified in `export`) and add it to your Xcode project. Learn more about [PyTorch](https://pytorch.org/).

4.  **Configure Signing:** In the project settings under "Signing & Capabilities", select your development team.

5.  **Build and Run:** Select a connected physical iOS device (iPhone or iPad) and click the Run button (▶) in Xcode.

**Important Notes:**

- Real-time examples require a physical device with a camera; they **cannot** be run on the iOS Simulator.
- The examples use local Swift Package dependencies defined within the repository. Opening multiple example projects simultaneously might cause Xcode to have trouble resolving these packages. Please open and work with one example project at a time for the best experience.

## ✅ Testing

Each example app includes [unit tests](https://en.wikipedia.org/wiki/Unit_testing) to verify its core functionality. These tests are located within each example's test directory (e.g., `YOLOSingleImageSwiftUITests`).

### Running Tests

1.  Open the desired example project in Xcode.
2.  Select the Test navigator (diamond icon).
3.  Choose the test target (e.g., `YOLOSingleImageSwiftUITests`).
4.  Run tests using `Cmd+U` or by clicking the play button next to the test target or individual tests.

### Test Configuration

- **Without Models:** Some example test targets are configured to skip model-dependent checks when `SKIP_MODEL_TESTS = true`, while others currently run model checks by default. Review the specific test target and its local `README.md` before relying on a no-model run. When enabled, skipping model checks still verifies the basic UI and application logic without requiring large Core ML assets.
- **With Models:** To perform comprehensive testing including model inference:
  1.  Ensure the required Core ML model(s) are added to the main application target (refer to the specific `README.md` within each test directory for details on required models). You can obtain models as described in the [Usage section](#obtaining-yolo-core-ml-models).
  2.  Set `SKIP_MODEL_TESTS = false` within the relevant test file(s).
  3.  Run the tests again.

Please consult the `README.md` file inside each example's test directory for detailed instructions on required models, obtaining/exporting them, and the specific functionalities covered by the tests.

## 🤝 Contributing

Contributions to enhance these examples or add new ones are welcome! Please see the main [Ultralytics Contribution Guide](https://docs.ultralytics.com/help/contributing) for guidelines on how to contribute to our [open-source](https://opensource.org/osd) projects. Let's build amazing [vision AI](https://www.ultralytics.com/glossary/artificial-intelligence-ai) applications together!

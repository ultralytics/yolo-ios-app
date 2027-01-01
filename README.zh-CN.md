<a href="https://www.ultralytics.com"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

[English](README.md) | [简体中文](README.zh-CN.md)

# 🚀 适用于 Apple 平台的 Ultralytics YOLO：iOS、macOS 与 visionOS App 及 Swift Package

[![Ultralytics Actions](https://github.com/ultralytics/yolo-ios-app/actions/workflows/format.yml/badge.svg)](https://github.com/ultralytics/yolo-ios-app/actions/workflows/format.yml)
[![CI](https://github.com/ultralytics/yolo-ios-app/actions/workflows/ci.yml/badge.svg)](https://github.com/ultralytics/yolo-ios-app/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/ultralytics/yolo-ios-app/branch/main/graph/badge.svg)](https://app.codecov.io/github/ultralytics/yolo-ios-app)

[![Ultralytics Discord](https://img.shields.io/discord/1089800235347353640?logo=discord&logoColor=white&label=Discord&color=blue)](https://discord.com/invite/ultralytics)
[![Ultralytics Forums](https://img.shields.io/discourse/users?server=https%3A%2F%2Fcommunity.ultralytics.com&logo=discourse&label=Forums&color=blue)](https://community.ultralytics.com)
[![Ultralytics Reddit](https://img.shields.io/reddit/subreddit-subscribers/ultralytics?style=flat&logo=reddit&logoColor=white&label=Reddit&color=blue)](https://reddit.com/r/ultralytics)

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 面向 iOS、iPadOS、macOS 和 visionOS 提供设备端[实时推理](https://www.ultralytics.com/glossary/real-time-inference)，支持[目标检测](https://www.ultralytics.com/glossary/object-detection)、实例分割、语义分割、深度估计、图像分类、姿态估计以及旋转框检测。该 SDK 同时支持 [YOLO11](https://docs.ultralytics.com/models/yolo11)（使用 Core ML NMS）和 [YOLO26 模型](https://platform.ultralytics.com/ultralytics/yolo26)（官方资源使用 `nms=False` 实现无 NMS 推理）。你可以从 [App Store](https://apps.apple.com/cn/app/ultralytics-yolo/id1452689527) 下载适用于 iPhone、iPad、Mac 和 Apple Vision Pro 的通用应用，或将 Swift package 集成到你自己的应用中。

<div align="center">
  <br>
  <a href="https://apps.apple.com/cn/app/ultralytics-yolo/id1452689527" target="_blank"><img width="100%" src="https://cdn.ul.run/i/4d2098fa5d7bc0e5a5aa28660da41eb4.avif" alt="Ultralytics YOLO iOS App previews"></a>
  <br>
  <br>
  <a href="https://apps.apple.com/cn/app/ultralytics-yolo/id1452689527" style="text-decoration:none;">
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/app/app-store.svg" width="15%" alt="Apple App store"></a>
  &nbsp;&nbsp;
  <a href="https://play.google.com/store/apps/details?id=com.ultralytics.yolo" style="text-decoration:none;">
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/app/google-play.svg" width="15%" alt="Get it on Google Play"></a>
</div>

## ✨ 功能特性

- 全程使用 Swift、Core ML 与 Apple Core AI，在 iPhone、iPad、Mac 和 Apple Vision Pro 的 Apple Neural Engine 上运行
- 可在 iOS 27+ 和 macOS 27+ 真机上选择启用 Apple Core AI（`.aimodel`）模型（默认仍为 Core ML `.mlpackage`）；visionOS 27+ 真机原生使用 Core AI
- 在 Apple Vision Pro 上提供立体 3D 深度浮雕以及分层 3D 边界框、掩膜、OBB 与姿态骨架可视化
- 在最新款 iPhone 上达到相机帧率（约 30 FPS）的实时推理——设备端性能分析见 [docs/performance.md](docs/performance.md)
- 遵循 Apple 界面规范的原生 UI
- 同时支持 YOLO26 与 YOLO11 模型，包括无 NMS 和原始输出
- 无第三方依赖——纯 Swift，仅依赖 Apple 官方框架

| 功能                  | iOS / Mac | visionOS | 详细说明                         |
| --------------------- | --------- | -------- | -------------------------------- |
| 目标检测              | ✅        | ✅       | 边界框、类别标签和置信度分数     |
| 实例分割              | ✅        | ✅       | 实例掩膜、边界框和类别           |
| 语义分割              | ✅        | ✅       | 密集逐像素类别图                 |
| 深度估计              | ✅        | ✅       | 密集公制深度图（Vision 3D 浮雕） |
| 图像分类              | ✅        | ✅       | 最高类别预测和分数               |
| 姿态估计              | ✅        | ✅       | 关键点、边界框和置信度分数       |
| 定向边界框（OBB）检测 | ✅        | ✅       | 旋转框和多边形角点               |

## 📂 仓库内容

此仓库包含两个用于在 Apple 平台上运行 YOLO 模型（[边缘 AI](https://www.ultralytics.com/glossary/edge-ai)）的组件：

### [**Ultralytics YOLO App（iOS、macOS 与 visionOS）**](https://github.com/ultralytics/yolo-ios-app/tree/main/YOLOiOSApp)

单一多平台应用 target 原生支持 iPhone、iPad、Mac（Mac Catalyst）和 Apple Vision Pro（visionOS 27+，RealityKit 立体 3D 舞台）。发布版本打包全部七个官方 nano 模型（iOS/Mac 使用 Core ML，visionOS 27+ 真机使用 Core AI），更大变体按需下载，并支持从 Ultralytics Platform 导入自定义 [Core ML](https://developer.apple.com/documentation/coreml) 或 Core AI（`.aimodel`）模型。

### [**Swift Package（YOLO 库）**](https://github.com/ultralytics/yolo-ios-app/tree/main/Sources/UltralyticsYOLO)

这是一个面向 iOS、iPadOS、Mac（通过 [Mac Catalyst](https://developer.apple.com/mac-catalyst/)）和 visionOS 的轻量级 [Swift](https://developer.apple.com/swift/) package，负责 YOLO26 等 YOLO 模型在应用中的加载、推理与后处理，只需几行 [SwiftUI](https://developer.apple.com/xcode/swiftui/) 代码：

```swift
// 对 UIImage 执行推理
let result = model(uiImage)
```

```swift
// 使用内置相机视图，对应用内打包的模型进行实时推理
var body: some View {
    YOLOCamera(
        modelPathOrName: "yolo26n-seg",
        task: .segment,
        cameraPosition: .back
    )
    .ignoresSafeArea()
}
```

## 📦 官方模型资源

官方模型以 GitHub 发布（release）资源的形式提供，而不是提交到仓库中的大文件。主 iOS 应用会在构建时下载七个 nano Core ML 资源并打包进应用；更大的应用模型、Swift package 的 `YOLO(url:)` 加载方式以及 Flutter package 资源会在首次使用时下载官方模型并缓存到本地。

主应用 YOLOiOSApp 会将**全部七个 nano 模型**（每个任务一个：检测、分割、语义分割、深度、分类、姿态、OBB）打包进发布的应用中（包括 App Store/归档构建）。这些模型在构建时由运行 [`scripts/download-models.sh`](scripts/download-models.sh) 的 **Download YOLO Models** Xcode 构建阶段从 GitHub 发布资源下载——`.mlpackage` 文件**绝不会提交到仓库**（`*.mlpackage` 已被 gitignore 忽略）。该步骤是幂等的，在 GitHub Actions CI 上会被跳过，CI 会在单独的步骤中运行同一脚本。

| 运行时资源                    | 使用方                                          | 发布版本                                                                                         |
| ----------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Core ML int8 `.mlpackage.zip` | iOS 应用、Swift package、iOS/macOS 上的 Flutter | [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0)         |
| Core AI INT8 `.aimodel.zip`   | 可选启用：iOS 27+ 上的 iOS 应用、Swift package  | [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0)         |
| LiteRT int8 `.tflite`         | Android 上的 Flutter                            | [yolo-flutter-app `v0.7.0`](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) |

URL 模式：

- Core ML：`https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/<model>.mlpackage.zip`
- Core AI（可选启用）：`https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/<model>.aimodel.zip`
- LiteRT：`https://github.com/ultralytics/yolo-flutter-app/releases/download/v0.7.0/<model>_int8.tflite`

Core ML（`.mlpackage`）仍是默认格式。Core AI（`.aimodel`）是面向 iOS 27 及更高版本真机的可选功能：传入 `.aimodel` 路径或
`.aimodel.zip` URL 即可启用。更早的 iOS 版本和 iOS 模拟器不支持 Core AI。实测的取舍见
[docs/performance.md](docs/performance.md#-core-ai-backend)。在 iOS 应用中，打开**设置 → Ultralytics YOLO → Core AI Models (iOS 27+)**（默认关闭）并返回应用，应用随后会列出、下载并加载 Core AI 资源，而不是 Core ML 资源。

```swift
let local = YOLO("/path/to/yolo26n.aimodel", task: .detect)
let remote = YOLO(url: URL(string: "https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/yolo26n.aimodel.zip")!, task: .detect) { _ in }
```

iOS 应用的模型注册表是 [`RemoteModels.swift`](YOLOiOSApp/YOLOiOSApp/RemoteModels.swift)。它枚举了检测、分割、语义分割、深度、分类、姿态和 OBB 任务的 YOLO26 `n/s/m/l/x` 资源，并将每个模型 ID 指向 `v8.3.0` 发布版本。下表中的 Core ML 和 Core AI 列由本仓库维护；LiteRT 列概述了 Flutter 仓库的 Android 导出脚本及其发布资源。

| 属性             | Core ML                                 | Core AI                                 | LiteRT                                  |
| ---------------- | --------------------------------------- | --------------------------------------- | --------------------------------------- |
| 模型 ID          | `yolo26{n,s,m,l,x}`                     | `yolo26{n,s,m,l,x}`                     | `yolo26{n,s,m,l,x}`                     |
| 任务             | detect、seg、sem、depth、cls、pose、obb | detect、seg、sem、depth、cls、pose、obb | detect、seg、sem、depth、cls、pose、obb |
| 格式             | `.mlpackage.zip`                        | `.aimodel.zip`                          | `.tflite`                               |
| 运行环境         | iOS 13+、iOS 模拟器                     | iOS 27+ 真机                            | Android                                 |
| `quantize`       | `8`                                     | `8`                                     | `8`                                     |
| `imgsz`          | 分类 `224`；其余 `640`                  | 分类 `224`；其余 `640`                  | 分类 `224`；其余 `640`                  |
| `nms`            | `False`                                 | `None`                                  | `None`                                  |
| `end2end` 元数据 | sem/depth/cls 为 `False`；其余为 `True` | `False`                                 | `False`                                 |
| 校准             | 导出器默认值                            | 按任务校准数据集                        | 导出器默认值（按任务校准数据集）        |
| 预处理           | Vision                                  | Swift（letterbox、Accelerate）          | Android 原生                            |
| 后处理           | Swift                                   | Swift（含 NMS）                         | Android 原生                            |

导出脚本要求 `ultralytics>=8.4.142`，Core AI 要求 `>=8.4.252`。Core ML 使用 `nms=False` 为检测、实例分割、姿态和 OBB 选择无 NMS 头。
Core AI 资源保留包默认的原始头（`nms=None`），由 SDK 现有的 Swift NMS 解码：在 iPhone 17 Pro 上，其推理速度约为
Core AI 端到端头和 Core ML 资源的两倍（[docs/performance.md](docs/performance.md#-core-ai-backend)）。
当 `useGpu` 为 true（硬件加速）时，Core AI 会优先使用 Neural Engine，并以 GPU 和 CPU 作为后备；`useGpu` 为 false 时固定在 CPU 上运行，此时 Core ML 资源约快 3 倍。
Core AI 没有 NMS 算子，因此不存在 Core ML 那样的 NMS 流水线阶段。官方 Core AI 资源为 INT8（`quantize=8`，权重和激活，在各任务的数据集上校准），下载体积与 int8 Core ML 资源相近，除分类任务（W8A16 持平或快 0.05 ms）外，是 iPhone 和 Mac 上最快的 Core AI 精度。
SDK 以相同方式加载 FP16（`quantize=16`）和 W8A16（`quantize="w8a16"`）Core AI 模型。
在启用硬件加速的 iPhone 17 Pro 上，INT8 Core AI 资源在 YOLO26n 全部七个任务上的端到端速度都快于 Core ML 资源，
YOLO26s 至 x 检测快 1.3 至 1.5 倍（[docs/performance.md](docs/performance.md#ios-273-results)）。两种格式携带相同的 Ultralytics 元数据键
（`task`、`names`、`imgsz`、`stride`、`end2end` 等），SDK 根据输出形状解码任一种头；
语义分割、深度和分类保留原生输出。LiteRT 使用 `nms=None` 导出原始一对多输出，由 Android 端执行 NMS。
`nms=True` 在支持的格式中嵌入 NMS。`end2end` 元数据字段描述导出图；请使用 `nms` 配置导出。

### Core ML 与 Core AI 发布工作流

上表记录了已发布 `v8.3.0` 二进制文件的实际尺寸。[`scripts/export-models.py`](scripts/export-models.py)
定义官方导出、int8 Core ML 与 int8 Core AI 设置、`.mlpackage.zip` 和 `.aimodel.zip` 打包、可选的本地应用复制步骤以及可选的 GitHub 发布上传。
脚本默认只导出 Core ML；添加 `--formats coreai`（或 `--formats coreml coreai`）可导出可选的 Core AI 资源，这需要 Apple 芯片上的 macOS 26 或更高版本、`ultralytics>=8.4.252`、`coreai-torch>=0.4.2` 和 `coreai-opt>=0.5.0`。
如果其导出矩阵发生变化，应替换 `v8.3.0` 中生成的资源并同时更新此表。

```bash
uv venv --python 3.13 .venv
uv pip install "ultralytics[export-coreml]>=8.4.142"
uv run python scripts/export-models.py
```

常用变体：

```bash
# 仅导出 nano 任务模型用于本地验证，并将其复制到 YOLOiOSApp/Models/。
uv run python scripts/export-models.py --sizes n --copy-to-app

# 导出并替换现有 release 中的全部官方 Core ML 资产。
uv run python scripts/export-models.py --upload --repo ultralytics/yolo-ios-app --tag v8.3.0

# 导出并替换可选的 Core AI 资产（需要 Apple 芯片上的 macOS 26 或更高版本）。
uv run python scripts/export-models.py --formats coreai --upload --repo ultralytics/yolo-ios-app --tag v8.3.0
```

该脚本从名为 `yolo26<size><suffix>.pt` 的检查点导出，例如 `yolo26n.pt`、`yolo26s-seg.pt`、`yolo26m-sem.pt`、`yolo26l-pose.pt` 和 `yolo26x-obb.pt`。官方 Core ML 资源使用 `nms=False` 为检测、分割、姿态和 OBB 选择无 NMS 输出，Core AI 资源则保留原始头并由 SDK 执行 Swift NMS；深度任务保留原始稠密输出。Swift 侧后处理负责处理这些任务输出（分类和语义分割输出无需 NMS 解码）。

### Android LiteRT 对应资源

Flutter package 使用的 Android 资源在 Flutter 仓库中维护，而不在本 iOS 仓库中。其规范导出脚本是
`ultralytics/yolo-flutter-app` 仓库中的 `scripts/export-tflite-models.py`（需要 `ultralytics>=8.4.251`）；它将匹配的
YOLO26 任务/尺寸矩阵导出为静态 INT8（`quantize=8`）`.tflite` 资源（int8 权重与激活、FP32 头部输出），可在
Snapdragon 和 MediaTek Dimensity 9500 NPU 以及 LiteRT GPU 和 XNNPACK CPU 后端上完整编译运行，并发布在 `yolo-flutter-app`
`v0.7.0` 中。

## 🛠️ 快速开始

如果你刚接触移动端 YOLO，或想快速测试自己的模型，建议先从主应用 YOLOiOSApp 开始。七个 nano 任务模型会在构建时打包进应用，因此应用安装后即可离线运行；更大的模型尺寸可按需下载。

- [**Ultralytics YOLO iOS App（主应用）**](https://github.com/ultralytics/yolo-ios-app/tree/main/YOLOiOSApp)：在 iOS 上体验 YOLO 推理的最简单方式。

如果你已经准备好将 YOLO 集成到自己的项目中，可以继续查看 Swift Package 和示例应用。

- [**Swift Package（YOLO 库）**](https://github.com/ultralytics/yolo-ios-app/tree/main/Sources/UltralyticsYOLO)：将 YOLO 能力集成到你的 Swift 应用中。
- [**示例应用**](https://github.com/ultralytics/yolo-ios-app/tree/main/ExampleApps)：查看基于 YOLO Swift Package 的实际实现示例。

使用 Swift Package Manager 将 `UltralyticsYOLO` package 添加到你的应用：

```swift
.package(url: "https://github.com/ultralytics/yolo-ios-app.git", from: "8.9.28")
```

不再支持 CocoaPods：8.9.24 是 CocoaPods trunk 上的最后一个版本，`v8.9.25` 标签是最后一个包含 podspec 的版本。

然后 `import UltralyticsYOLO` 并使用 `YOLO` 类——完整用法请参阅 [Swift Package README](https://github.com/ultralytics/yolo-ios-app/tree/main/Sources/UltralyticsYOLO)。同一个 `UltralyticsYOLO` package 同时驱动本原生 iOS 应用和 [Ultralytics YOLO Flutter 插件](https://github.com/ultralytics/yolo-flutter-app)，在多个平台间保持单一事实来源。

## 从 Ultralytics Platform 导入自定义模型

在 Platform 中，点击已完成的 Core ML 或 Core AI 导出上的二维码按钮，然后打开 Ultralytics YOLO，点击底部工具栏中的二维码按钮，并将当前相机预览对准二维码。扫码时相机画面会在取景框外变暗；点击 **Cancel** 或再次点击二维码按钮即可恢复推理。确认模型名称、任务和下载大小后，应用会安装模型并将其添加到模型选择器的 **Custom** 分组。顶部在当前模型名称上方显示任务，并为导入模型标注 **Custom**；点击后可在同一列表中选择自定义导入模型或每个任务一行、按尺寸排列的任意官方模型。**Custom** 分组还提供 **Scan QR** 和打开 [Platform 导出指南](https://docs.ultralytics.com/platform/train/models#export-model)的帮助按钮。点击自定义模型旁的垃圾桶图标可将其删除。应用启动时会恢复上次选择的自定义模型，且支持离线使用。

导出必须使用 batch 1 和静态输入。Core AI 需要支持的 iOS 27 或更高版本设备；为兼容更多设备，请使用 Core ML。导入使用模型实际的格式，不受官方模型 Core AI 设置影响。链接在 24 小时内授权下载单个导出，任何获得链接的人都可以在有效期内下载。链接过期后，已安装的模型仍可使用；名称相同的不同导出也不会互相覆盖。

## 🧪 测试流程

此仓库为 YOLO Swift Package 和示例应用都提供了较完整的[单元测试](https://en.wikipedia.org/wiki/Unit_testing)，以确保代码的可靠性与稳定性。

### 运行测试

测试依赖 Core ML 模型文件（`.mlpackage`），但由于文件体积较大，仓库中不会提交这些模型。若要执行带模型校验的测试，请先在仓库根目录运行与 CI 和应用构建阶段相同的下载脚本：

```bash
bash scripts/download-models.sh
```

该脚本会将七个 nano Core ML package 下载到 `Tests/YOLOTests/Resources/`，并复制到 `YOLOiOSApp/Models/<Task>/`，供主应用在构建时打包进应用。测试在不包含 Core AI 的 iOS 模拟器上运行，因此验证的是 Core ML 后端；可选的 Core AI 后端需在 iOS 27 真机上验证（[docs/performance.md](docs/performance.md#-core-ai-backend)）。你也可以使用 [Ultralytics Python 库的导出功能](https://docs.ultralytics.com/modes/export) 导出或替换为自定义 Core ML 模型。如果某个测试 target 支持 `SKIP_MODEL_TESTS`，保持为 `true` 会跳过需要加载和运行模型的测试。

### 测试覆盖范围

- **YOLO Swift Package**：包含针对模型加载、预处理、推理以及不同任务后处理流程的核心功能测试。
- **示例应用**：`ExampleApps/` 中的每个应用都有针对其 UI 配置的单元测试和 UI 测试 target，需在该应用的 Xcode 项目中运行。CI 不运行这些测试；`SKIP_MODEL_TESTS` 为 `true` 时，依赖模型的用例会被跳过。

### 测试文档

每个测试目录（例如 `Tests/YOLOTests`）都可能包含一个 `README.md`，用于说明该组件的具体测试方法，内容通常包括：

- 所需模型文件及其获取方式。
- 模型转换与配置步骤。
- 测试策略概览。
- 关键测试用例说明。

## 💡 参与贡献

我们非常欢迎你为开源项目贡献力量！你的支持将帮助我们持续推动[人工智能（AI）](https://www.ultralytics.com/glossary/artificial-intelligence-ai)的发展边界。欢迎查阅[贡献指南](https://docs.ultralytics.com/help/contributing)，也可以通过我们的[问卷](https://www.ultralytics.com/survey?utm_source=github&utm_medium=social&utm_campaign=Survey)分享你的反馈。感谢所有贡献者的支持！🙏

[![Ultralytics open-source contributors](https://raw.githubusercontent.com/ultralytics/assets/main/im/image-contributors.png)](https://github.com/ultralytics/ultralytics/graphs/contributors)

## 📄 许可证

Ultralytics 提供两种许可证选项，以适配不同的使用场景：

- **AGPL-3.0 License**：这是一个经 [OSI 批准](https://opensource.org/license/agpl-3.0)的开源许可证，适用于学术研究、个人项目和实验用途。它鼓励开放协作与知识共享。完整许可证文本请参阅 [LICENSE](https://github.com/ultralytics/yolo-ios-app/blob/main/LICENSE) 文件。
- **Enterprise License**：面向商业应用场景，允许将 Ultralytics 软件和 AI 模型集成到商业产品与服务中，而无需遵循 AGPL-3.0 的开源要求。如果你的场景涉及商业用途，请通过 [Ultralytics Licensing](https://www.ultralytics.com/license) 与我们联系。

## 📮 联系我们

- 如需提交与该 iOS 项目相关的 bug 报告或功能请求，请使用 [GitHub Issues](https://github.com/ultralytics/yolo-ios-app/issues)。
- 如需咨询、讨论或获取与 Ultralytics 技术相关的支持，欢迎加入我们的 [Discord](https://discord.com/invite/ultralytics) 社区。

<br>
<div align="center">
  <a href="https://github.com/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-github.png" width="3%" alt="Ultralytics GitHub"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://www.linkedin.com/company/ultralytics/"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-linkedin.png" width="3%" alt="Ultralytics LinkedIn"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://twitter.com/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-twitter.png" width="3%" alt="Ultralytics Twitter"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://www.youtube.com/ultralytics?sub_confirmation=1"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-youtube.png" width="3%" alt="Ultralytics YouTube"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://www.tiktok.com/@ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-tiktok.png" width="3%" alt="Ultralytics TikTok"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://ultralytics.com/bilibili"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-bilibili.png" width="3%" alt="Ultralytics BiliBili"></a>
  <img src="https://github.com/ultralytics/assets/raw/main/social/logo-transparent.png" width="3%" alt="space">
  <a href="https://discord.com/invite/ultralytics"><img src="https://github.com/ultralytics/assets/raw/main/social/logo-social-discord.png" width="3%" alt="Ultralytics Discord"></a>
</div>

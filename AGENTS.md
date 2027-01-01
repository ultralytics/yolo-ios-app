# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
bash scripts/download-models.sh # nano .mlpackage test resources, needed even to build the test target
xcodebuild -scheme UltralyticsYOLO -sdk iphonesimulator -derivedDataPath Build/ \
  -destination "platform=iOS Simulator,id=<SIMULATOR_UDID>,arch=arm64" \
  IPHONEOS_DEPLOYMENT_TARGET=16.0 build test # -only-testing:YOLOTests/PlotTests for one class
```

The Mac and visionOS apps are the same target built for Mac Catalyst and visionOS:

- Mac: `xcodebuild -project YOLOiOSApp/YOLOiOSApp.xcodeproj -scheme YOLOiOSApp -destination "platform=macOS,variant=Mac Catalyst" build`
- visionOS: `xcodebuild -project YOLOiOSApp/YOLOiOSApp.xcodeproj -scheme YOLOiOSApp -destination "generic/platform=visionOS" CODE_SIGNING_ALLOWED=NO build`

`swift test` cannot build this UIKit package. CI (`ci.yml`) runs simulator tests and `generic/platform=iOS`, Mac Catalyst, and `generic/platform=visionOS` app builds on Xcode 27, and strict Periphery on SDK sources (unused internal code fails) on `macos-latest` (Xcode 26), so iOS 27 SDK APIs also need `#if compiler(>=6.4)`. Keep `swift-tools-version: 5.10` and iOS 13 compatibility in the SDK. Camera and Core AI changes need a physical device; tests never hit the network.

## Where to look

- SDK `Sources/UltralyticsYOLO/`: API → `YOLO.swift`, `YOLOCamera.swift`, `YOLOView.swift`; loading, compute units, thresholds → `BasePredictor.swift`; decoding → the task predictor and `NonMaxSuppression.swift`; Core AI → `CoreAIRequest.swift`; downloads and cache → `YOLOModelDownloader.swift`, `YOLOModelCache.swift`, `MiniZip.swift`.
- App `YOLOiOSApp/YOLOiOSApp/`: model registry & shared task catalog → `RemoteModels.swift`; iOS/Mac UI → `ViewController.swift`; visionOS spatial UI → `visionOS/YOLOVisionApp.swift`, `visionOS/SpatialStageView.swift`; downloads, imports, `ModelCacheManager` → `ModelDownloadManager.swift`.

## Conventions

- Releases: bump `MARKETING_VERSION` (both configurations in `project.pbxproj`) and the SPM `from:` version in `README.md`, `README.zh-CN.md`, and `Sources/UltralyticsYOLO/README.md` together. Merging a new version tags, releases, and force-pushes `testflight`, where the Xcode Cloud workflow archives and uploads the iOS, Mac, and visionOS apps; its actions are configured in App Store Connect, not in this repo. `publish.yml` then writes the "What's New" text from the GitHub release and, once the `app-store` environment is approved, submits the iOS, Mac, and visionOS (`ios`, `osx`, `xros`) TestFlight builds for App Store review. `CFBundleVersion` in `Info.plist` and `Info-visionOS.plist` is a placeholder Xcode Cloud replaces.
- `ultralytics/yolo-flutter-app` pins this package `< 9.0`, so a public API break is a `9.0` change. The package ships only through Swift Package Manager.
- `README.md` and `README.zh-CN.md` are translations: change both. `docs/performance.md` is the canonical profiling record.
- Task order everywhere (tables, `appTasks`, `remoteModelsInfo`, export matrix, download script): `detect, segment, semantic, depth, classify, pose, obb`.
- Official assets are `yolo26{n,s,m,l,x}{"",-seg,-sem,-depth,-cls,-pose,-obb}.{mlpackage,aimodel}.zip` in release `v8.3.0`, 224 for classify and 640 otherwise: Core ML int8 `nms=False`; Core AI int8 (`quantize=8`, calibrated) raw head (`nms=None`) decoded by Swift NMS.
- Core ML is the default on iOS and Mac. The SDK selects Core AI only by extension (`.aimodel` path or `.aimodel.zip` URL on iOS 27+ / visionOS 27+ devices), never by availability; the iOS/Mac app's opt-in is the Settings toggle `use_core_ai` (`preferredModelExtension` in `RemoteModels.swift`). On visionOS 27+ hardware, the app uses Core AI (`.aimodel`) exclusively and bundles the seven nano `.aimodel` assets via `scripts/download-models.sh aimodel`; in the visionOS Simulator (which lacks `CoreAI.framework`), it falls back to Core ML (`.mlpackage`).

## Pitfalls

- Neither simulator SDK (`iphonesimulator`, `xrsimulator`) ships `CoreAI.framework` (and `xrsimulator` also lacks `ScreenCaptureKit.framework`), so `CoreAIRequest.swift` compiles only in CI's device builds and no simulator test runs it. Keep its one evict-and-retry after `nilError` (stale iOS 27.0 specialization cache).
- `useGpu` is a misnomer kept for Flutter parity: for Core ML, `true` is `.cpuAndNeuralEngine` on iOS 16+ (GPU excluded on purpose; don't switch to `.all`) and `.all` on iOS 13–15; for Core AI, `true` prefers the Neural Engine with GPU and CPU still allowed (the default options pick the GPU on a Mac, 2-4x slower); `false` is CPU only for both.
- YOLO26 NMS-free models ignore `iouThreshold` (`requiresNMS` false), so IoU bugs reproduce only with YOLO11, `nms=None`, or Core AI assets. `confidenceThreshold` reaches Vision NMS only through `ThresholdProvider`; raw-tensor decoders filter in Swift.
- Two on-device caches, SDK `YOLOModelCache` and app `ModelCacheManager`: replacing release assets in place needs that format's revision bumped in both (`standardizedAssetRevision` and `assetRevision` for Core ML, `standardizedCoreAIAssetRevision` and `coreAIAssetRevision` for Core AI), or devices keep stale models.
- Mac Catalyst: cameras report `.front` or no position, never `.back`, and deliver landscape buffers whatever `videoOrientation` says (it stays `.portrait`). There is one layout for iPad and Mac, chosen by size class, not by platform. The package tests have no host app, so `YOLOView` tests fail on a Mac destination; CI only builds the Mac app.
- iOS 27 hides an external display unless `registerSceneAccessory(.externalNonInteractive(...))` runs (`ViewController+ExternalDisplay.swift`); the Info.plist role covers iOS 16–26.

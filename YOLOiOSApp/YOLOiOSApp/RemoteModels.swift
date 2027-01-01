// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO app and defines the registry of downloadable YOLO models.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  remoteModelsInfo maps task names (detection, segmentation, semantic segmentation, depth, classification, pose, OBB) to the
//  YOLO models available for download from the GitHub release. Entries listed here that are not already bundled locally
//  appear as downloadable options in the UI; ModelDownloadManager fetches and installs them on demand.

import Foundation
import UltralyticsYOLO

let appTasks: [(name: String, symbol: String, folder: String, yoloTask: YOLOTask)] = [
  ("Detect", "viewfinder", "Models/Detect", .detect),
  ("Segment", "lasso", "Models/Segment", .segment),
  ("Semantic", "square.3.layers.3d", "Models/Semantic", .semantic),
  ("Depth", "cube", "Models/Depth", .depth),
  ("Classify", "tag", "Models/Classify", .classify),
  ("Pose", "figure.run", "Models/Pose", .pose),
  ("OBB", "rotate.right", "Models/OBB", .obb),
]

let platformExportGuideURL = URL(
  string: "https://docs.ultralytics.com/platform/train/models#export-model")!

/// Maps a serialized `YOLOTask` string (e.g. `"segment"`) to its UI task name (e.g. `"Segment"`).
func taskName(for task: String?) -> String? {
  guard let task else { return nil }
  return appTasks.first { String(describing: $0.yoloTask) == task }?.name
}

/// The format the app loads and downloads: on visionOS 27+ devices, Core AI (`.aimodel`) exclusively, falling back to
/// Core ML (`.mlpackage`) in the visionOS Simulator where `CoreAI.framework` is absent; on iOS/Mac, Core ML unless
/// Settings → Ultralytics YOLO → Core AI Models is enabled on a Core AI-capable device.
var preferredModelExtension: String {
  #if os(visionOS)
    BasePredictor.isCoreAIAvailable ? "aimodel" : "mlpackage"
  #else
    UserDefaults.standard.bool(forKey: "use_core_ai") && BasePredictor.isCoreAIAvailable
      ? "aimodel" : "mlpackage"
  #endif
}

/// The official asset format the app lists, downloads and caches. It follows `preferredModelExtension` only when the
/// app relists its models (at launch, and on returning to the foreground with the setting changed), so a list, its
/// downloads and its cache paths always agree.
var remoteModelExtension = preferredModelExtension

/// Maps task names to the YOLO models available for download, with their archive URLs.
public var remoteModelsInfo: [String: [(modelName: String, downloadURL: URL)]] {
  let base = "https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0"
  let sizes = ["n", "s", "m", "l", "x"]
  let tasks = [
    ("Detect", ""), ("Segment", "-seg"), ("Semantic", "-sem"), ("Depth", "-depth"),
    ("Classify", "-cls"), ("Pose", "-pose"), ("OBB", "-obb"),
  ]
  return tasks.reduce(into: [:]) { result, task in
    result[task.0] = sizes.map { size in
      let model = "yolo26\(size)\(task.1)"
      return (model, URL(string: "\(base)/\(model).\(remoteModelExtension).zip")!)
    }
  }
}

/// Bundled model filenames matching the active `remoteModelExtension` inside `folderName`.
func bundledModelFiles(in folderName: String) -> [String] {
  guard let folderURL = Bundle.main.url(forResource: folderName, withExtension: nil),
    let fileURLs = try? FileManager.default.contentsOfDirectory(
      at: folderURL, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
  else { return [] }
  let allowed = remoteModelExtension == "aimodel" ? ["aimodel"] : ["mlmodel", "mlpackage"]
  return fileURLs.filter { allowed.contains($0.pathExtension) }.map(\.lastPathComponent).sorted()
}

/// Official + bundled model entries for `taskName` (bundled nano models preferred over remote copies).
func makeModelEntries(for taskName: String) -> [ModelEntry] {
  guard let taskInfo = appTasks.first(where: { $0.name == taskName }) else { return [] }
  let task = String(describing: taskInfo.yoloTask)
  let localEntries = bundledModelFiles(in: taskInfo.folder).map { fileName in
    ModelEntry(
      displayName: (fileName as NSString).deletingPathExtension,
      identifier: fileName, isLocalBundle: true, remoteURL: nil, task: task)
  }
  let officialEntries = (remoteModelsInfo[taskName] ?? []).map { modelName, url in
    localEntries.first { $0.displayName.lowercased() == modelName.lowercased() }
      ?? ModelEntry(
        displayName: modelName, identifier: modelName, isLocalBundle: false, remoteURL: url,
        task: task)
  }
  let officialNames = Set(officialEntries.map { $0.displayName.lowercased() })
  return officialEntries
    + localEntries.filter { !officialNames.contains($0.displayName.lowercased()) }
}

/// Official models grouped by task in canonical order (filtering out custom/extra bundled models).
func officialModelGroups() -> [(task: String, entries: [ModelEntry])] {
  appTasks.compactMap { task in
    let names = Set((remoteModelsInfo[task.name] ?? []).map { $0.modelName.lowercased() })
    let entries = makeModelEntries(for: task.name).filter {
      names.contains($0.displayName.lowercased())
    }
    return entries.isEmpty ? nil : (task: task.name, entries: entries)
  }
}

/// Local URL for a bundled or already-cached `ModelEntry` (`nil` if a remote model still needs downloading).
func localModelURL(for entry: ModelEntry, taskName: String) -> URL? {
  if let url = entry.installedURL { return url }
  if entry.isLocalBundle {
    guard let folder = appTasks.first(where: { $0.name == taskName })?.folder else { return nil }
    return Bundle.main.url(forResource: folder, withExtension: nil)?
      .appendingPathComponent(entry.identifier)
  }
  return ModelCacheManager.shared.isModelDownloaded(key: entry.identifier)
    ? ModelCacheManager.shared.modelURL(for: entry.identifier) : nil
}

extension ModelEntry {
  /// Short size letter (`n`, `s`, `m`, `l`, `x`) extracted from the model name (e.g. `"yolo26s-seg"` → `"s"`).
  var sizeTag: String { String(displayName.split(separator: "-")[0].suffix(1)) }

  /// Runtime tags (`" · Custom"`, `" · Core AI"`) shared by iOS, Mac, and visionOS labels.
  static func runtimeTags(for entry: ModelEntry?) -> String {
    let isCustom = entry?.installedExtension != nil
    let isCoreAI = (entry?.installedExtension ?? remoteModelExtension) == "aimodel"
    return (isCustom ? " · Custom" : "") + (isCoreAI ? " · Core AI" : "")
  }
}

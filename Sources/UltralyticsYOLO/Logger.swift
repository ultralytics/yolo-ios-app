// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import OSLog

/// Unified logger for the Ultralytics YOLO SDK.
///
/// Routes diagnostic output through Apple's unified logging system so messages appear in Console.app and can be
/// filtered by subsystem. Debug builds also echo to stdout.
enum YOLOLog {
  private static let log = OSLog(subsystem: "com.ultralytics.yolo", category: "YOLO")

  static func error(_ message: @autoclosure () -> String) { emit(message(), type: .error) }

  static func warning(_ message: @autoclosure () -> String) { emit(message(), type: .error) }

  static func info(_ message: @autoclosure () -> String) { emit(message(), type: .info) }

  private static func emit(_ text: String, type: OSLogType) {
    os_log("%{public}@", log: log, type: type, text)
    #if DEBUG
      print("[YOLO] \(text)")
    #endif
  }
}

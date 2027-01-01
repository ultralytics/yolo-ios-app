// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

#if !os(visionOS)
  import Foundation

  // Notification names used to coordinate the iPhone and external-display scenes.
  extension Notification.Name {
    static let externalDisplayConnected = Notification.Name("ExternalDisplayConnected")
    static let externalDisplayDisconnected = Notification.Name("ExternalDisplayDisconnected")
    static let externalDisplayReady = Notification.Name("ExternalDisplayReady")
    static let modelDidChange = Notification.Name("ModelDidChange")
    static let thresholdDidChange = Notification.Name("ThresholdDidChange")
  }
#endif

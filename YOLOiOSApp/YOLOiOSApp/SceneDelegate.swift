// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

#if !os(visionOS)
  import UIKit

  class SceneDelegate: UIResponder, UIWindowSceneDelegate {

    var window: UIWindow?

    func scene(
      _ scene: UIScene, willConnectTo session: UISceneSession,
      options connectionOptions: UIScene.ConnectionOptions
    ) {
      guard let windowScene = (scene as? UIWindowScene) else { return }
      #if targetEnvironment(macCatalyst)
        windowScene.sizeRestrictions?.minimumSize = CGSize(width: 480, height: 600)
        // The camera fills the window, so the title bar floats over it as the status bar does on iPhone.
        windowScene.titlebar?.titleVisibility = .hidden
        windowScene.titlebar?.toolbar = nil
      #endif

      window = UIWindow(windowScene: windowScene)

      let storyboard = UIStoryboard(name: "Main", bundle: nil)
      if let initialVC = storyboard.instantiateInitialViewController() {
        (initialVC as? ViewController)?.initialImportURL =
          connectionOptions.userActivities
          .first(where: { $0.activityType == NSUserActivityTypeBrowsingWeb })?.webpageURL
        window?.rootViewController = initialVC
      }

      window?.makeKeyAndVisible()
    }

    func scene(_ scene: UIScene, continue userActivity: NSUserActivity) {
      guard userActivity.activityType == NSUserActivityTypeBrowsingWeb,
        let url = userActivity.webpageURL
      else { return }
      (window?.rootViewController as? ViewController)?.importModel(from: url)
    }
  }
#endif

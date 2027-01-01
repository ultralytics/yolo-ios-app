// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  SpatialStageView renders YOLO inference results in a visionOS volumetric RealityView: a live 3D sculptural depth
//  relief mesh for depth estimation, and depth-separated 3D wireframes, floating mask planes, 3D pose skeletons, and
//  gaze-reactive glass label attachments for all other tasks. All meshes, textures, materials, and SwiftUI attachments
//  are pooled and updated in place so 30 FPS live streams incur minimal per-frame allocation.

#if os(visionOS)
  import CoreGraphics
  import Metal
  import Observation
  import RealityKit
  import SwiftUI
  import UltralyticsYOLO

  struct SpatialStageView: View {
    @Bindable var controller: VisionModelController

    @State private var yaw: Float = 0
    @State private var pitch: Float = 0
    @State private var dragStartAngles: (yaw: Float, pitch: Float)?
    @State private var zoom: Float = 1.0
    @State private var pinchStartZoom: Float?
    @State private var renderer = SpatialStageRenderer()

    var body: some View {
      RealityView { content in
        content.add(renderer.root)
      } update: { _ in
        renderer.root.transform.rotation =
          simd_quatf(angle: yaw, axis: [0, 1, 0]) * simd_quatf(angle: pitch, axis: [1, 0, 0])
        renderer.root.scale = SIMD3<Float>(repeating: zoom)
        renderer.update(
          image: controller.displayImage,
          frameVersion: controller.frameVersion,
          result: controller.latestResult,
          resultVersion: controller.resultVersion,
          task: controller.currentYOLOTask,
          confidenceThreshold: Float(controller.confidence),
          reliefDepth: Float(controller.reliefDepth),
          showDepthColormap: controller.showDepthColormap,
          selectedIndex: controller.selectedDetectionIndex,
          onSelect: { index in
            controller.selectedDetectionIndex =
              controller.selectedDetectionIndex == index ? nil : index
          }
        )
      }
      .gesture(
        DragGesture()
          .targetedToAnyEntity()
          .onChanged { value in
            if dragStartAngles == nil { dragStartAngles = (yaw, pitch) }
            guard let start = dragStartAngles else { return }
            yaw = max(-1.05, min(1.05, start.yaw + Float(value.translation.width) * 0.005))
            pitch = max(-0.65, min(0.65, start.pitch + Float(value.translation.height) * 0.005))
          }
          .onEnded { _ in dragStartAngles = nil }
      )
      .simultaneousGesture(
        MagnifyGesture()
          .targetedToAnyEntity()
          .onChanged { value in
            if pinchStartZoom == nil { pinchStartZoom = zoom }
            guard let start = pinchStartZoom else { return }
            zoom = max(0.65, min(1.6, start * Float(value.magnification)))
          }
          .onEnded { _ in pinchStartZoom = nil }
      )
      .simultaneousGesture(
        SpatialTapGesture(count: 2)
          .targetedToAnyEntity()
          .onEnded { _ in resetTransform() }
      )
      .onChange(of: controller.resetViewToken) { _, _ in resetTransform() }
      .onChange(of: controller.currentYOLOTask) { _, newTask in
        // Gently angle the 3D depth sculpture on first entry so its sculptural relief is immediately visible.
        if newTask == .depth, abs(yaw) < 0.05, abs(pitch) < 0.05 {
          yaw = -0.32
          pitch = 0.14
        } else if newTask != .depth, abs(yaw + 0.32) < 0.05, abs(pitch - 0.14) < 0.05 {
          resetTransform()
        }
      }
    }

    private func resetTransform() {
      yaw = 0
      pitch = 0
      zoom = 1.0
    }
  }

  /// Owns pooled RealityKit entities, meshes, textures, and reusable SwiftUI attachments for the spatial stage.
  @MainActor
  private final class SpatialStageRenderer {
    let root = Entity()
    private let slabEntity = ModelEntity()
    private let backingEntity = ModelEntity()
    private let hitEntity = Entity()
    private let maskEntity = ModelEntity()
    private let reliefEntity = ModelEntity()
    private let overlayRoot = Entity()

    // Pooled 3D primitives & material cache (zero per-frame mesh creation at 30 FPS).
    private let unitBoxMesh = MeshResource.generateBox(size: 1)
    private let unitSphereMesh = MeshResource.generateSphere(radius: 1)
    private var barPool = [ModelEntity]()
    private var jointPool = [ModelEntity]()
    private var activeBars = 0
    private var activeJoints = 0
    private var materialCache = [UInt64: UnlitMaterial]()

    // Reusable SwiftUI attachment slots (created at most once, updated reactively via @Observable).
    private static let maxPills = 12
    private var pillSlots = [(entity: Entity, state: DetectionPillState)]()
    private let depthBadgeState = DepthBadgeState()
    private let depthBadgeEntity = Entity()
    private let classifyCardState = ClassificationCardState()
    private let classifyCardEntity = Entity()

    // Reusable textures & LowLevelMesh (mutated in place across frames).
    private var slabTexture: TextureResource?
    private var slabTextureDims: (Int, Int) = (0, 0)
    private var slabUploadTask: Task<Void, Never>?
    private var maskTexture: TextureResource?
    private var maskTextureDims: (Int, Int) = (0, 0)
    private var maskUploadTask: Task<Void, Never>?
    private var reliefTexture: TextureResource?
    private var reliefTextureDims: (Int, Int) = (0, 0)
    private var reliefUploadTask: Task<Void, Never>?
    private var reliefMesh: LowLevelMesh?
    private var reliefMeshResource: MeshResource?

    private var lastStageSize: SIMD2<Float> = .zero
    private var lastFrameVersion: UInt64 = .max
    private var lastMaskResultVersion: UInt64 = .max
    private var lastOverlayKey = ""
    private var lastReliefKey = ""

    private static let stageMaxWidth: Float = 0.94
    private static let stageMaxHeight: Float = 0.62
    private static let slabThickness: Float = 0.008
    private static let reliefCols = 96
    private static let reliefRows = 72

    private struct ReliefVertex {
      var position: SIMD3<Float>
      var normal: SIMD3<Float>
      var uv: SIMD2<Float>
    }

    init() {
      root.addChild(hitEntity)
      root.addChild(backingEntity)
      root.addChild(slabEntity)
      root.addChild(maskEntity)
      root.addChild(reliefEntity)
      root.addChild(overlayRoot)

      depthBadgeEntity.components.set(
        ViewAttachmentComponent(rootView: DepthRangePill(state: depthBadgeState)))
      depthBadgeEntity.isEnabled = false
      root.addChild(depthBadgeEntity)

      classifyCardEntity.components.set(
        ViewAttachmentComponent(rootView: ClassificationGlassCard(state: classifyCardState)))
      classifyCardEntity.isEnabled = false
      root.addChild(classifyCardEntity)

      hitEntity.components.set(InputTargetComponent())
      maskEntity.isEnabled = false
      reliefEntity.isEnabled = false
    }

    func update(
      image: CGImage?,
      frameVersion: UInt64,
      result: YOLOResult?,
      resultVersion: UInt64,
      task: YOLOTask,
      confidenceThreshold: Float,
      reliefDepth: Float,
      showDepthColormap: Bool,
      selectedIndex: Int?,
      onSelect: @escaping (Int) -> Void
    ) {
      guard let image else {
        slabEntity.isEnabled = false
        backingEntity.isEnabled = false
        hitEntity.isEnabled = false
        maskEntity.isEnabled = false
        reliefEntity.isEnabled = false
        depthBadgeEntity.isEnabled = false
        classifyCardEntity.isEnabled = false
        hideAllOverlays()
        lastFrameVersion = .max
        lastMaskResultVersion = .max
        lastOverlayKey = ""
        lastReliefKey = ""
        return
      }

      let stageSize = fittedSize(for: CGSize(width: image.width, height: image.height))
      if stageSize != lastStageSize {
        lastStageSize = stageSize
        rebuildStageGeometry(size: stageSize)
      }
      hitEntity.isEnabled = true

      // Volumetric 3D depth relief mode when a depth map is available.
      if task == .depth, let depthMap = result?.depthMap {
        slabEntity.isEnabled = false
        backingEntity.isEnabled = false
        maskEntity.isEnabled = false
        classifyCardEntity.isEnabled = false
        hideAllOverlays()
        lastOverlayKey = ""
        updateDepthRelief(
          image: image, frameVersion: frameVersion, depthMap: depthMap,
          resultVersion: resultVersion, stageSize: stageSize,
          reliefDepth: reliefDepth, showColormap: showDepthColormap)
        return
      }

      reliefEntity.isEnabled = false
      depthBadgeEntity.isEnabled = false
      lastReliefKey = ""
      slabEntity.isEnabled = true
      backingEntity.isEnabled = true

      // Update RGB canvas texture in place when a new frame arrives.
      if frameVersion != lastFrameVersion {
        lastFrameVersion = frameVersion
        updateTexture(
          cgImage: image, slot: &slabTexture, dims: &slabTextureDims, task: &slabUploadTask
        ) { [weak self] texture in
          var material = UnlitMaterial()
          material.color = .init(texture: .init(texture))
          self?.slabEntity.model?.materials = [material]
        }
      }

      // Floating segmentation / semantic mask plane separated in Z-space.
      let maskImage: CGImage? =
        task == .segment
        ? result?.masks?.combinedMask
        : task == .semantic ? result?.semanticMask?.maskImage : nil
      if let maskImage {
        if resultVersion != lastMaskResultVersion || !maskEntity.isEnabled {
          lastMaskResultVersion = resultVersion
          updateTexture(
            cgImage: maskImage, slot: &maskTexture, dims: &maskTextureDims, task: &maskUploadTask
          ) { [weak self] texture in
            var material = UnlitMaterial()
            material.color = .init(texture: .init(texture))
            material.blending = .transparent(opacity: .init(floatLiteral: 0.55))
            self?.maskEntity.model?.materials = [material]
          }
        }
        maskEntity.position = [0, 0, 0.014]
        maskEntity.isEnabled = true
      } else {
        maskEntity.isEnabled = false
        lastMaskResultVersion = .max
      }

      guard let result else {
        classifyCardEntity.isEnabled = false
        hideAllOverlays()
        lastOverlayKey = ""
        return
      }

      // Clamp stale selection indices so detections never stay dimmed with no matching pill.
      let activeSelection: Int?
      switch task {
      case .detect, .segment, .pose:
        activeSelection = selectedIndex.flatMap { $0 < result.boxes.count ? $0 : nil }
      case .obb:
        activeSelection = selectedIndex.flatMap { $0 < result.obb.count ? $0 : nil }
      default:
        activeSelection = nil
      }

      let key = "\(task):\(resultVersion):\(activeSelection ?? -1):\(stageSize.x):\(stageSize.y)"
      guard key != lastOverlayKey else { return }
      lastOverlayKey = key

      activeBars = 0
      activeJoints = 0
      var activePills = 0
      classifyCardEntity.isEnabled = false

      switch task {
      case .detect, .segment:
        renderBoxes(
          result.boxes, colors: result.colors, stageSize: stageSize,
          selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
      case .obb:
        renderOBBs(
          result.obb, imageSize: result.orig_shape, colors: result.colors, stageSize: stageSize,
          selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
      case .pose:
        renderBoxes(
          result.boxes, colors: result.colors, stageSize: stageSize,
          selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
        renderPose(
          result.keypointsList, boxes: result.boxes, confThreshold: max(confidenceThreshold, 0.25),
          stageSize: stageSize)
      case .classify:
        if let probs = result.probs {
          let entries = Array(zip(probs.top5, probs.top5Confs))
          if !entries.isEmpty {
            classifyCardState.entries = entries
            classifyCardEntity.position = [stageSize.x * 0.28, stageSize.y * 0.28, 0.042]
            classifyCardEntity.isEnabled = true
          }
        }
      case .semantic, .depth:
        break
      }

      hideUnusedOverlays(usedBars: activeBars, usedJoints: activeJoints, usedPills: activePills)
    }

    private func hideAllOverlays() {
      hideUnusedOverlays(usedBars: 0, usedJoints: 0, usedPills: 0)
    }

    private func hideUnusedOverlays(usedBars: Int, usedJoints: Int, usedPills: Int) {
      for i in usedBars..<barPool.count { barPool[i].isEnabled = false }
      for i in usedJoints..<jointPool.count { jointPool[i].isEnabled = false }
      for i in usedPills..<pillSlots.count { pillSlots[i].entity.isEnabled = false }
    }

    private func fittedSize(for size: CGSize) -> SIMD2<Float> {
      guard size.width > 0, size.height > 0 else {
        return [Self.stageMaxWidth, Self.stageMaxHeight]
      }
      let aspect = Float(size.width / size.height)
      if aspect >= Self.stageMaxWidth / Self.stageMaxHeight {
        return [Self.stageMaxWidth, Self.stageMaxWidth / aspect]
      }
      return [Self.stageMaxHeight * aspect, Self.stageMaxHeight]
    }

    private func rebuildStageGeometry(size: SIMD2<Float>) {
      let plane = MeshResource.generatePlane(width: size.x, height: size.y, cornerRadius: 0.016)
      slabEntity.model = ModelComponent(
        mesh: plane, materials: slabEntity.model?.materials ?? [UnlitMaterial()])
      maskEntity.model = ModelComponent(
        mesh: plane, materials: maskEntity.model?.materials ?? [UnlitMaterial()])

      var backingMaterial = SimpleMaterial()
      backingMaterial.color = .init(tint: UIColor(white: 0.08, alpha: 0.92))
      backingMaterial.roughness = 0.25
      backingMaterial.metallic = 0.1
      backingEntity.model = ModelComponent(
        mesh: .generateBox(
          width: size.x + 0.016, height: size.y + 0.016, depth: Self.slabThickness,
          cornerRadius: 0.004),
        materials: [backingMaterial])
      backingEntity.position = [0, 0, -Self.slabThickness / 2 - 0.001]

      // Stage-sized collider behind label pills so orbit/zoom/double-tap hit cleanly without stealing pill taps.
      hitEntity.components.set(
        CollisionComponent(shapes: [.generateBox(width: size.x, height: size.y, depth: 0.02)]))
      hitEntity.position = [0, 0, -0.015]
    }

    /// Reuses an existing `TextureResource` via `replace(using:)` when image dimensions match, recreating only on resize.
    private func updateTexture(
      cgImage: CGImage,
      slot: inout TextureResource?,
      dims: inout (Int, Int),
      task: inout Task<Void, Never>?,
      applyMaterial: @escaping (TextureResource) -> Void
    ) {
      let newDims = (cgImage.width, cgImage.height)
      if let existing = slot, dims == newDims {
        task?.cancel()
        task = Task {
          try? await existing.replace(using: cgImage, options: .init(semantic: .color))
        }
        applyMaterial(existing)
        return
      }
      task?.cancel()
      task = nil
      guard let created = try? TextureResource(image: cgImage, options: .init(semantic: .color))
      else { return }
      slot = created
      dims = newDims
      applyMaterial(created)
    }

    // MARK: - 3D Volumetric Depth Relief

    private func updateDepthRelief(
      image: CGImage,
      frameVersion: UInt64,
      depthMap: DepthMap,
      resultVersion: UInt64,
      stageSize: SIMD2<Float>,
      reliefDepth: Float,
      showColormap: Bool
    ) {
      let cols = Self.reliefCols
      let rows = Self.reliefRows
      let key = "\(frameVersion):\(resultVersion):\(reliefDepth):\(showColormap):\(stageSize.x)"
      guard key != lastReliefKey else {
        // Keep relief and badge visible across orbit/zoom redraws.
        reliefEntity.isEnabled = true
        depthBadgeEntity.isEnabled = true
        return
      }
      lastReliefKey = key

      // Build reusable LowLevelMesh and MeshResource once, then mutate vertices in place.
      let mesh: LowLevelMesh
      let resource: MeshResource
      if let existingMesh = reliefMesh, let existingResource = reliefMeshResource {
        mesh = existingMesh
        resource = existingResource
      } else {
        var descriptor = LowLevelMesh.Descriptor()
        descriptor.vertexCapacity = cols * rows
        descriptor.indexCapacity = (cols - 1) * (rows - 1) * 6
        descriptor.indexType = .uint32
        descriptor.vertexAttributes = [
          .init(
            semantic: .position, format: .float3,
            offset: MemoryLayout<ReliefVertex>.offset(of: \.position)!),
          .init(
            semantic: .normal, format: .float3,
            offset: MemoryLayout<ReliefVertex>.offset(of: \.normal)!),
          .init(
            semantic: .uv0, format: .float2,
            offset: MemoryLayout<ReliefVertex>.offset(of: \.uv)!),
        ]
        descriptor.vertexLayouts = [
          .init(bufferIndex: 0, bufferStride: MemoryLayout<ReliefVertex>.stride)
        ]
        guard let created = try? LowLevelMesh(descriptor: descriptor) else { return }
        created.withUnsafeMutableIndices { raw in
          let idx = raw.bindMemory(to: UInt32.self)
          var k = 0
          for r in 0..<(rows - 1) {
            for c in 0..<(cols - 1) {
              let tl = UInt32(r * cols + c)
              let tr = tl + 1
              let bl = tl + UInt32(cols)
              let br = bl + 1
              idx[k] = tl
              idx[k + 1] = bl
              idx[k + 2] = tr
              idx[k + 3] = tr
              idx[k + 4] = bl
              idx[k + 5] = br
              k += 6
            }
          }
        }
        created.parts.replaceAll([
          LowLevelMesh.Part(
            indexOffset: 0,
            indexCount: (cols - 1) * (rows - 1) * 6,
            topology: .triangle,
            materialIndex: 0,
            bounds: BoundingBox(
              min: SIMD3<Float>(-Self.stageMaxWidth / 2, -Self.stageMaxHeight / 2, -0.25),
              max: SIMD3<Float>(Self.stageMaxWidth / 2, Self.stageMaxHeight / 2, 0.25)))
        ])
        guard let createdResource = try? MeshResource(from: created) else { return }
        reliefMesh = created
        reliefMeshResource = createdResource
        reliefEntity.model = ModelComponent(mesh: createdResource, materials: [SimpleMaterial()])
        mesh = created
        resource = createdResource
      }

      // Reuse vDSP-computed 2nd/98th percentile disparities from DepthEstimator (fallback if unset).
      let low =
        depthMap.highDisparity > depthMap.lowDisparity
        ? depthMap.lowDisparity : 1.0 / max(depthMap.maxDepth, 1e-4)
      let high =
        depthMap.highDisparity > depthMap.lowDisparity
        ? depthMap.highDisparity : 1.0 / max(depthMap.minDepth, 1e-4)
      let invSpan = 1.0 / max(high - low, 1e-6)

      let dw = depthMap.width
      let dh = depthMap.height
      guard dw > 0, dh > 0, depthMap.values.count >= dw * dh else { return }

      // Invalid pixels sit at the back plane (-0.5 * reliefDepth) instead of mid-plane.
      var heights = [Float](repeating: -0.5 * reliefDepth, count: cols * rows)
      for r in 0..<rows {
        let sy = min(dh - 1, Int(Float(r) / Float(rows - 1) * Float(dh - 1)))
        let rowOffset = sy * dw
        for c in 0..<cols {
          let sx = min(dw - 1, Int(Float(c) / Float(cols - 1) * Float(dw - 1)))
          let d = depthMap.values[rowOffset + sx]
          if d.isFinite && d > 1e-4 {
            let t = max(0, min(1, (1.0 / d - low) * invSpan))
            heights[r * cols + c] = (t - 0.5) * reliefDepth
          }
        }
      }

      let dx = stageSize.x / Float(cols - 1)
      let dy = stageSize.y / Float(rows - 1)
      mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
        let verts = raw.bindMemory(to: ReliefVertex.self)
        for r in 0..<rows {
          let vNorm = Float(r) / Float(rows - 1)
          let y = (0.5 - vNorm) * stageSize.y
          for c in 0..<cols {
            let uNorm = Float(c) / Float(cols - 1)
            let x = (uNorm - 0.5) * stageSize.x
            let z = heights[r * cols + c]
            let zL = heights[r * cols + max(0, c - 1)]
            let zR = heights[r * cols + min(cols - 1, c + 1)]
            let zU = heights[max(0, r - 1) * cols + c]
            let zD = heights[min(rows - 1, r + 1) * cols + c]
            let n = simd_normalize(SIMD3<Float>((zL - zR) / (2 * dx), (zD - zU) / (2 * dy), 1))
            verts[r * cols + c] = ReliefVertex(
              position: SIMD3<Float>(x, y, z),
              normal: n,
              uv: SIMD2<Float>(uNorm, 1.0 - vNorm))
          }
        }
      }
      mesh.parts.replaceAll([
        LowLevelMesh.Part(
          indexOffset: 0,
          indexCount: (cols - 1) * (rows - 1) * 6,
          topology: .triangle,
          materialIndex: 0,
          bounds: BoundingBox(
            min: SIMD3<Float>(-stageSize.x / 2, -stageSize.y / 2, -reliefDepth / 2),
            max: SIMD3<Float>(stageSize.x / 2, stageSize.y / 2, reliefDepth / 2)))
      ])

      let textureImage = (showColormap ? depthMap.image : nil) ?? image
      updateTexture(
        cgImage: textureImage, slot: &reliefTexture, dims: &reliefTextureDims,
        task: &reliefUploadTask
      ) { [weak self] texture in
        var material = SimpleMaterial()
        material.color = .init(texture: .init(texture))
        material.roughness = 0.65
        material.metallic = 0.0
        self?.reliefEntity.model = ModelComponent(mesh: resource, materials: [material])
      }
      reliefEntity.isEnabled = true

      depthBadgeState.minMeters = depthMap.minDepth
      depthBadgeState.maxMeters = depthMap.maxDepth
      depthBadgeEntity.position = [0, -stageSize.y / 2 - 0.045, reliefDepth * 0.25]
      depthBadgeEntity.isEnabled = true
    }

    // MARK: - Pooled 3D Boxes, OBBs, Pose & Labels

    private func renderBoxes(
      _ boxes: [Box],
      colors: [ClassColor],
      stageSize: SIMD2<Float>,
      selectedIndex: Int?,
      activePills: inout Int,
      onSelect: @escaping (Int) -> Void
    ) {
      for (index, box) in boxes.enumerated() {
        let color = classColor(box.index, colors: colors)
        let isSelected = selectedIndex == index
        let dimmed = selectedIndex != nil && !isSelected
        let z = 0.024 + Float(min(index, 12)) * 0.0028 + (isSelected ? 0.022 : 0)

        let minX = (Float(box.xywhn.minX) - 0.5) * stageSize.x
        let maxX = (Float(box.xywhn.maxX) - 0.5) * stageSize.x
        let topY = (0.5 - Float(box.xywhn.minY)) * stageSize.y
        let botY = (0.5 - Float(box.xywhn.maxY)) * stageSize.y

        addWireframe(
          corners: [
            SIMD3<Float>(minX, topY, z),
            SIMD3<Float>(maxX, topY, z),
            SIMD3<Float>(maxX, botY, z),
            SIMD3<Float>(minX, botY, z),
          ],
          color: color.color, thickness: isSelected ? 0.0055 : 0.0036, dimmed: dimmed)

        if activePills < Self.maxPills || isSelected {
          let label = DetectionLabelStyle.text(className: box.cls, confidence: CGFloat(box.conf))
          let clampedX = max(-stageSize.x * 0.42, min(stageSize.x * 0.42, (minX + maxX) * 0.5))
          placePill(
            slot: &activePills, text: label, color: color,
            position: [clampedX, topY + 0.02, z + 0.012],
            isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
        }
      }
    }

    private func renderOBBs(
      _ obbs: [OBBResult],
      imageSize: CGSize,
      colors: [ClassColor],
      stageSize: SIMD2<Float>,
      selectedIndex: Int?,
      activePills: inout Int,
      onSelect: @escaping (Int) -> Void
    ) {
      let maxOBBPills = 10
      for (index, item) in obbs.enumerated() {
        let color = classColor(item.index, colors: colors)
        let isSelected = selectedIndex == index
        let dimmed = selectedIndex != nil && !isSelected
        let z = 0.024 + Float(min(index, 12)) * 0.0022 + (isSelected ? 0.022 : 0)
        let poly = item.box.toPolygon(in: imageSize)
        guard poly.count == 4 else { continue }
        let corners = poly.map { pt in
          SIMD3<Float>((Float(pt.x) - 0.5) * stageSize.x, (0.5 - Float(pt.y)) * stageSize.y, z)
        }
        addWireframe(
          corners: corners, color: color.color, thickness: isSelected ? 0.005 : 0.003,
          dimmed: dimmed)

        if activePills < maxOBBPills || isSelected {
          let topPoint = corners.max(by: { $0.y < $1.y }) ?? corners[0]
          let clampedX = max(-stageSize.x * 0.42, min(stageSize.x * 0.42, topPoint.x))
          let label = DetectionLabelStyle.text(
            className: item.cls, confidence: CGFloat(item.confidence))
          placePill(
            slot: &activePills, text: label, color: color,
            position: [clampedX, topPoint.y + 0.018, z + 0.012],
            isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
        }
      }
    }

    private func renderPose(
      _ keypointsList: [Keypoints], boxes: [Box], confThreshold: Float, stageSize: SIMD2<Float>
    ) {
      let z: Float = 0.036
      for (personIdx, person) in keypointsList.enumerated() {
        let box = personIdx < boxes.count ? boxes[personIdx].xywhn : nil
        let count = person.xyn.count
        var points = [SIMD3<Float>?](repeating: nil, count: count)
        for i in 0..<count {
          guard i < person.conf.count, person.conf[i] >= confThreshold else { continue }
          let pt = person.xyn[i]
          guard pt.x > 0 || pt.y > 0 else { continue }
          if let box, !box.contains(CGPoint(x: CGFloat(pt.x), y: CGFloat(pt.y))) { continue }
          let pos = SIMD3<Float>((pt.x - 0.5) * stageSize.x, (0.5 - pt.y) * stageSize.y, z)
          points[i] = pos
          placeJoint(at: pos, radius: 0.0055, color: Keypoints.keypointColor(at: i, count: count))
        }
        guard count == 17 else { continue }
        for (limbIndex, bone) in Keypoints.skeleton.enumerated() {
          let a = bone[0] - 1
          let b = bone[1] - 1
          guard a < count, b < count, let start = points[a], let end = points[b] else { continue }
          placeBar(
            from: start, to: end, radius: 0.0028, color: Keypoints.limbColor(at: limbIndex),
            dimmed: false)
        }
      }
    }

    private func addWireframe(
      corners: [SIMD3<Float>], color: UIColor, thickness: Float, dimmed: Bool
    ) {
      for i in 0..<corners.count {
        placeBar(
          from: corners[i], to: corners[(i + 1) % corners.count], radius: thickness * 0.5,
          color: color, dimmed: dimmed)
      }
    }

    private func cachedMaterial(for color: UIColor, dimmed: Bool) -> UnlitMaterial {
      var r: CGFloat = 0
      var g: CGFloat = 0
      var b: CGFloat = 0
      var a: CGFloat = 0
      color.getRed(&r, green: &g, blue: &b, alpha: &a)
      let key =
        (UInt64(UInt8(clamping: Int(r * 255))) << 24)
        | (UInt64(UInt8(clamping: Int(g * 255))) << 16)
        | (UInt64(UInt8(clamping: Int(b * 255))) << 8)
        | (dimmed ? 1 : 0)
      if let cached = materialCache[key] { return cached }
      var material = UnlitMaterial(color: color)
      material.blending = .transparent(opacity: .init(floatLiteral: dimmed ? 0.22 : 0.95))
      materialCache[key] = material
      return material
    }

    private func placeBar(
      from a: SIMD3<Float>, to b: SIMD3<Float>, radius: Float, color: UIColor, dimmed: Bool
    ) {
      let delta = b - a
      let length = simd_length(delta)
      guard length > 0.0005 else { return }
      let bar: ModelEntity
      if activeBars < barPool.count {
        bar = barPool[activeBars]
      } else {
        bar = ModelEntity(mesh: unitBoxMesh, materials: [])
        overlayRoot.addChild(bar)
        barPool.append(bar)
      }
      activeBars += 1
      bar.model?.materials = [cachedMaterial(for: color, dimmed: dimmed)]
      bar.position = (a + b) * 0.5
      bar.scale = SIMD3<Float>(radius * 2, length, radius * 2)
      bar.orientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: delta / length)
      bar.isEnabled = true
    }

    private func placeJoint(at position: SIMD3<Float>, radius: Float, color: UIColor) {
      let joint: ModelEntity
      if activeJoints < jointPool.count {
        joint = jointPool[activeJoints]
      } else {
        joint = ModelEntity(mesh: unitSphereMesh, materials: [])
        overlayRoot.addChild(joint)
        jointPool.append(joint)
      }
      activeJoints += 1
      joint.model?.materials = [cachedMaterial(for: color, dimmed: false)]
      joint.position = position
      joint.scale = SIMD3<Float>(repeating: radius)
      joint.isEnabled = true
    }

    private func placePill(
      slot: inout Int,
      text: String,
      color: ClassColor,
      position: SIMD3<Float>,
      isSelected: Bool,
      dimmed: Bool,
      onTap: @escaping () -> Void
    ) {
      let index = min(slot, Self.maxPills - 1)
      if slot < Self.maxPills { slot += 1 }
      while pillSlots.count <= index {
        let state = DetectionPillState()
        let entity = Entity()
        entity.components.set(ViewAttachmentComponent(rootView: DetectionGlassPill(state: state)))
        entity.isEnabled = false
        root.addChild(entity)
        pillSlots.append((entity, state))
      }
      let entry = pillSlots[index]
      entry.state.text = text
      entry.state.color = color
      entry.state.isSelected = isSelected
      entry.state.dimmed = dimmed
      entry.state.onTap = onTap
      entry.entity.position = position
      entry.entity.isEnabled = true
    }
  }

  // MARK: - Reusable @Observable Attachment States & Views

  @Observable
  @MainActor
  private final class DetectionPillState {
    var text = ""
    var color = classColor(0)
    var isSelected = false
    var dimmed = false
    var onTap: () -> Void = {}
  }

  private struct DetectionGlassPill: View {
    let state: DetectionPillState

    var body: some View {
      Button(action: { state.onTap() }) {
        HStack(spacing: 6) {
          Circle()
            .fill(Color(uiColor: state.color.color))
            .frame(width: 8, height: 8)
          Text(state.text)
            .font(.system(size: 15, weight: .semibold))
            .lineLimit(1)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
      }
      .buttonStyle(.plain)
      .background(
        state.isSelected
          ? Color(uiColor: state.color.color).opacity(0.85) : Color.black.opacity(0.55),
        in: Capsule()
      )
      .foregroundStyle(state.isSelected ? Color(uiColor: state.color.textColor) : .white)
      .overlay(
        Capsule().strokeBorder(
          Color(uiColor: state.color.color).opacity(0.9), lineWidth: state.isSelected ? 2 : 1)
      )
      .opacity(state.dimmed ? 0.35 : 1.0)
      .hoverEffect()
    }
  }

  @Observable
  @MainActor
  private final class DepthBadgeState {
    var minMeters: Float = 0
    var maxMeters: Float = 0
  }

  private struct DepthRangePill: View {
    let state: DepthBadgeState

    var body: some View {
      Label(
        String(format: "Metric Depth  %.1fm – %.1fm", state.minMeters, state.maxMeters),
        systemImage: "cube.transparent"
      )
      .font(.system(size: 13, weight: .semibold))
      .padding(.horizontal, 14)
      .padding(.vertical, 7)
      .glassBackgroundEffect()
    }
  }

  @Observable
  @MainActor
  private final class ClassificationCardState {
    var entries: [(String, Float)] = []
  }

  private struct ClassificationGlassCard: View {
    let state: ClassificationCardState

    var body: some View {
      VStack(alignment: .leading, spacing: 6) {
        Text("TOP PREDICTIONS")
          .font(.system(size: 10, weight: .bold))
          .foregroundStyle(.secondary)
          .tracking(1)
        ForEach(Array(state.entries.enumerated()), id: \.offset) { idx, item in
          HStack(spacing: 8) {
            Text(item.0)
              .font(.system(size: 13, weight: idx == 0 ? .bold : .medium))
              .lineLimit(1)
            Spacer(minLength: 8)
            Text(String(format: "%.1f%%", item.1 * 100))
              .font(.system(size: 12, weight: idx == 0 ? .bold : .semibold).monospacedDigit())
              .foregroundStyle(idx == 0 ? .white : .secondary)
          }
          ProgressView(value: Double(item.1))
            .tint(idx == 0 ? .cyan : .secondary)
        }
      }
      .padding(14)
      .frame(width: 240)
      .glassBackgroundEffect()
    }
  }
#endif

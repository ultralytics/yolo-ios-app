// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  SpatialStageView renders YOLO inference results in a visionOS volumetric RealityView: a live 3D sculptural depth
//  relief mesh for depth estimation, and depth-separated 3D wireframes, floating mask planes, 3D pose skeletons, and
//  gaze-reactive glass label attachments for all other tasks.

#if os(visionOS)
  import CoreGraphics
  import Metal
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
          result: controller.latestResult,
          task: controller.currentYOLOTask,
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
          .onChanged { value in
            if pinchStartZoom == nil { pinchStartZoom = zoom }
            guard let start = pinchStartZoom else { return }
            zoom = max(0.65, min(1.6, start * Float(value.magnification)))
          }
          .onEnded { _ in pinchStartZoom = nil }
      )
      .onTapGesture(count: 2) { resetTransform() }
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

  /// Owns the RealityKit entities for the spatial stage and updates them cleanly across static and live frames.
  @MainActor
  private final class SpatialStageRenderer {
    let root = Entity()
    private let slabEntity = ModelEntity()
    private let frameEntity = Entity()
    private let maskEntity = ModelEntity()
    private let reliefEntity = ModelEntity()
    private let overlayRoot = Entity()
    private let attachmentRoot = Entity()

    private var reliefMesh: LowLevelMesh?
    private var lastFrameID: ObjectIdentifier?
    private var lastMaskID: ObjectIdentifier?
    private var lastRenderKey = ""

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
      root.addChild(slabEntity)
      root.addChild(frameEntity)
      root.addChild(maskEntity)
      root.addChild(reliefEntity)
      root.addChild(overlayRoot)
      root.addChild(attachmentRoot)
      maskEntity.isEnabled = false
      reliefEntity.isEnabled = false
    }

    func update(
      image: CGImage?,
      result: YOLOResult?,
      task: YOLOTask,
      reliefDepth: Float,
      showDepthColormap: Bool,
      selectedIndex: Int?,
      onSelect: @escaping (Int) -> Void
    ) {
      guard let image else {
        slabEntity.isEnabled = false
        frameEntity.isEnabled = false
        maskEntity.isEnabled = false
        reliefEntity.isEnabled = false
        clearOverlays()
        return
      }

      let stageSize = fittedSize(for: CGSize(width: image.width, height: image.height))

      // Volumetric 3D depth relief mode when depth map is available.
      if task == .depth, let depthMap = result?.depthMap {
        slabEntity.isEnabled = false
        frameEntity.isEnabled = false
        maskEntity.isEnabled = false
        clearOverlays()
        updateDepthRelief(
          image: image, depthMap: depthMap, stageSize: stageSize,
          reliefDepth: reliefDepth, showColormap: showDepthColormap)
        return
      }

      reliefEntity.isEnabled = false
      slabEntity.isEnabled = true
      frameEntity.isEnabled = true

      // Update RGB canvas texture only when the CGImage instance changes.
      let imageID = ObjectIdentifier(image)
      if imageID != lastFrameID {
        lastFrameID = imageID
        slabEntity.model = ModelComponent(
          mesh: .generatePlane(width: stageSize.x, height: stageSize.y, cornerRadius: 0.016),
          materials: [makeUnlitMaterial(from: image)])
        rebuildFrame(size: stageSize)
      }

      // Floating segmentation / semantic mask plane separated in Z-space.
      let maskImage: CGImage? =
        task == .segment
        ? result?.masks?.combinedMask
        : task == .semantic ? result?.semanticMask?.maskImage : nil
      if let maskImage {
        let maskID = ObjectIdentifier(maskImage)
        if maskID != lastMaskID || !maskEntity.isEnabled {
          lastMaskID = maskID
          var material = makeUnlitMaterial(from: maskImage)
          material.blending = .transparent(opacity: .init(floatLiteral: 0.55))
          maskEntity.model = ModelComponent(
            mesh: .generatePlane(width: stageSize.x, height: stageSize.y, cornerRadius: 0.016),
            materials: [material])
        }
        maskEntity.position = [0, 0, 0.014]
        maskEntity.isEnabled = true
      } else {
        maskEntity.isEnabled = false
        lastMaskID = nil
      }

      guard let result else {
        clearOverlays()
        return
      }

      // Skip rebuilding 3D overlays if the inference output and selection haven't changed.
      let key = renderKey(
        for: result, task: task, selectedIndex: selectedIndex, stageSize: stageSize)
      guard key != lastRenderKey else { return }
      lastRenderKey = key
      clearOverlays()

      switch task {
      case .detect, .segment:
        renderBoxes(
          result.boxes, colors: result.colors, stageSize: stageSize,
          selectedIndex: selectedIndex, onSelect: onSelect)
      case .obb:
        renderOBBs(
          result.obb, imageSize: result.orig_shape, colors: result.colors, stageSize: stageSize,
          selectedIndex: selectedIndex, onSelect: onSelect)
      case .pose:
        renderBoxes(
          result.boxes, colors: result.colors, stageSize: stageSize,
          selectedIndex: selectedIndex, onSelect: onSelect)
        renderPose(result.keypointsList, stageSize: stageSize)
      case .classify:
        if let probs = result.probs {
          renderClassificationCard(probs: probs, stageSize: stageSize)
        }
      case .semantic, .depth:
        break
      }
    }

    private func clearOverlays() {
      overlayRoot.children.removeAll()
      attachmentRoot.children.removeAll()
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

    private func makeUnlitMaterial(from cgImage: CGImage) -> UnlitMaterial {
      var material = UnlitMaterial()
      if let texture = try? TextureResource(image: cgImage, options: .init(semantic: .color)) {
        material.color = .init(texture: .init(texture))
      }
      return material
    }

    private func rebuildFrame(size: SIMD2<Float>) {
      frameEntity.children.removeAll()
      var backingMaterial = SimpleMaterial()
      backingMaterial.color = .init(tint: UIColor(white: 0.08, alpha: 0.92))
      backingMaterial.roughness = 0.25
      backingMaterial.metallic = 0.1
      let backing = ModelEntity(
        mesh: .generateBox(
          width: size.x + 0.016, height: size.y + 0.016, depth: Self.slabThickness,
          cornerRadius: 0.004),
        materials: [backingMaterial])
      backing.position = [0, 0, -Self.slabThickness / 2 - 0.001]
      frameEntity.addChild(backing)
    }

    // MARK: - 3D Volumetric Depth Relief

    private func updateDepthRelief(
      image: CGImage,
      depthMap: DepthMap,
      stageSize: SIMD2<Float>,
      reliefDepth: Float,
      showColormap: Bool
    ) {
      let cols = Self.reliefCols
      let rows = Self.reliefRows
      let key =
        "depth:\(ObjectIdentifier(image)):\(depthMap.minDepth):\(depthMap.maxDepth):\(reliefDepth):\(showColormap)"
      guard key != lastRenderKey else { return }
      lastRenderKey = key

      // Build reusable LowLevelMesh once.
      let mesh: LowLevelMesh
      if let existing = reliefMesh {
        mesh = existing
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
            semantic: .uv0, format: .float2, offset: MemoryLayout<ReliefVertex>.offset(of: \.uv)!),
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
        reliefMesh = created
        mesh = created
      }

      // Sample inverse disparity (1/d) onto the grid and clamp to 2nd/98th percentiles (same curve as DepthEstimator).
      var grid = [Float](repeating: 0, count: cols * rows)
      var valid = [Float]()
      valid.reserveCapacity(cols * rows)
      let dw = depthMap.width
      let dh = depthMap.height
      for r in 0..<rows {
        let sy = min(dh - 1, Int(Float(r) / Float(rows - 1) * Float(dh - 1)))
        let rowOffset = sy * dw
        for c in 0..<cols {
          let sx = min(dw - 1, Int(Float(c) / Float(cols - 1) * Float(dw - 1)))
          let d = depthMap.values[rowOffset + sx]
          if d.isFinite && d > 1e-4 {
            let disp = 1.0 / d
            grid[r * cols + c] = disp
            valid.append(disp)
          }
        }
      }
      guard !valid.isEmpty else { return }
      valid.sort()
      let low = valid[Int(Float(valid.count - 1) * 0.02)]
      let high = valid[Int(Float(valid.count - 1) * 0.98)]
      let invSpan = 1.0 / max(high - low, 1e-6)

      var heights = [Float](repeating: 0, count: cols * rows)
      for i in 0..<grid.count where grid[i] > 0 {
        let t = max(0, min(1, (grid[i] - low) * invSpan))
        heights[i] = (t - 0.5) * reliefDepth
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

      guard let resource = try? MeshResource(from: mesh) else { return }
      let textureImage = (showColormap ? depthMap.image : nil) ?? image
      var material = SimpleMaterial()
      if let texture = try? TextureResource(image: textureImage, options: .init(semantic: .color)) {
        material.color = .init(texture: .init(texture))
      }
      material.roughness = 0.65
      material.metallic = 0.0
      reliefEntity.model = ModelComponent(mesh: resource, materials: [material])
      reliefEntity.isEnabled = true

      // Floating metric range badge below the 3D relief sculpture.
      let badge = Entity()
      badge.components.set(
        ViewAttachmentComponent(
          rootView: DepthRangePill(minMeters: depthMap.minDepth, maxMeters: depthMap.maxDepth)))
      badge.position = [0, -stageSize.y / 2 - 0.045, reliefDepth * 0.25]
      attachmentRoot.addChild(badge)
    }

    // MARK: - 3D Pop-Out Boxes, OBBs, Pose & Classification

    private func renderBoxes(
      _ boxes: [Box],
      colors: [ClassColor],
      stageSize: SIMD2<Float>,
      selectedIndex: Int?,
      onSelect: @escaping (Int) -> Void
    ) {
      let maxLabeled = 12
      for (index, box) in boxes.enumerated() {
        let color = classColor(box.index, colors: colors)
        let isSelected = selectedIndex == index
        let dimmed = selectedIndex != nil && !isSelected
        let z = 0.024 + Float(min(index, 12)) * 0.0028 + (isSelected ? 0.022 : 0)

        let minX = (Float(box.xywhn.minX) - 0.5) * stageSize.x
        let maxX = (Float(box.xywhn.maxX) - 0.5) * stageSize.x
        let topY = (0.5 - Float(box.xywhn.minY)) * stageSize.y
        let botY = (0.5 - Float(box.xywhn.maxY)) * stageSize.y

        let corners = [
          SIMD3<Float>(minX, topY, z),
          SIMD3<Float>(maxX, topY, z),
          SIMD3<Float>(maxX, botY, z),
          SIMD3<Float>(minX, botY, z),
        ]
        addWireframe(
          corners: corners, color: color.color, thickness: isSelected ? 0.0055 : 0.0036,
          opacity: dimmed ? 0.22 : 0.95)

        if index < maxLabeled || isSelected {
          let label = DetectionLabelStyle.text(className: box.cls, confidence: CGFloat(box.conf))
          let clampedX = max(-stageSize.x * 0.42, min(stageSize.x * 0.42, (minX + maxX) * 0.5))
          addLabelAttachment(
            text: label, color: color, position: [clampedX, topY + 0.02, z + 0.012],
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
      onSelect: @escaping (Int) -> Void
    ) {
      let maxLabeled = 10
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
          opacity: dimmed ? 0.22 : 0.95)

        if index < maxLabeled || isSelected {
          let topPoint = corners.max(by: { $0.y < $1.y }) ?? corners[0]
          let clampedX = max(-stageSize.x * 0.42, min(stageSize.x * 0.42, topPoint.x))
          let label = DetectionLabelStyle.text(
            className: item.cls, confidence: CGFloat(item.confidence))
          addLabelAttachment(
            text: label, color: color, position: [clampedX, topPoint.y + 0.018, z + 0.012],
            isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
        }
      }
    }

    private func renderPose(_ keypointsList: [Keypoints], stageSize: SIMD2<Float>) {
      let z: Float = 0.036
      let sphereMesh = MeshResource.generateSphere(radius: 0.0055)
      for person in keypointsList {
        let count = person.xyn.count
        var points = [SIMD3<Float>?](repeating: nil, count: count)
        for i in 0..<count {
          guard i < person.conf.count, person.conf[i] > 0.5 else { continue }
          let pt = person.xyn[i]
          guard pt.x > 0 || pt.y > 0 else { continue }
          let pos = SIMD3<Float>((pt.x - 0.5) * stageSize.x, (0.5 - pt.y) * stageSize.y, z)
          points[i] = pos
          let material = UnlitMaterial(color: Keypoints.keypointColor(at: i, count: count))
          let joint = ModelEntity(mesh: sphereMesh, materials: [material])
          joint.position = pos
          overlayRoot.addChild(joint)
        }
        guard count == 17 else { continue }
        for (limbIndex, bone) in Keypoints.skeleton.enumerated() {
          let a = bone[0] - 1
          let b = bone[1] - 1
          guard a < count, b < count, let start = points[a], let end = points[b] else { continue }
          addSegment(
            from: start, to: end, radius: 0.0028, color: Keypoints.limbColor(at: limbIndex),
            opacity: 0.95)
        }
      }
    }

    private func renderClassificationCard(probs: Probs, stageSize: SIMD2<Float>) {
      let entries = Array(zip(probs.top5, probs.top5Confs))
      guard !entries.isEmpty else { return }
      let entity = Entity()
      entity.components.set(
        ViewAttachmentComponent(rootView: ClassificationGlassCard(entries: entries)))
      entity.position = [stageSize.x * 0.28, stageSize.y * 0.28, 0.042]
      attachmentRoot.addChild(entity)
    }

    private func addWireframe(
      corners: [SIMD3<Float>], color: UIColor, thickness: Float, opacity: Float
    ) {
      for i in 0..<corners.count {
        addSegment(
          from: corners[i], to: corners[(i + 1) % corners.count], radius: thickness * 0.5,
          color: color, opacity: opacity)
      }
    }

    private func addSegment(
      from a: SIMD3<Float>, to b: SIMD3<Float>, radius: Float, color: UIColor, opacity: Float
    ) {
      let delta = b - a
      let length = simd_length(delta)
      guard length > 0.0005 else { return }
      var material = UnlitMaterial(color: color)
      if opacity < 0.99 { material.blending = .transparent(opacity: .init(floatLiteral: opacity)) }
      let bar = ModelEntity(
        mesh: .generateBox(
          width: radius * 2, height: length, depth: radius * 2, cornerRadius: radius * 0.4),
        materials: [material])
      bar.position = (a + b) * 0.5
      let dir = delta / length
      bar.orientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: dir)
      overlayRoot.addChild(bar)
    }

    private func addLabelAttachment(
      text: String,
      color: ClassColor,
      position: SIMD3<Float>,
      isSelected: Bool,
      dimmed: Bool,
      onTap: @escaping () -> Void
    ) {
      let entity = Entity()
      entity.components.set(
        ViewAttachmentComponent(
          rootView: DetectionGlassPill(
            text: text, color: color, isSelected: isSelected, dimmed: dimmed, onTap: onTap)))
      entity.position = position
      attachmentRoot.addChild(entity)
    }

    private func renderKey(
      for result: YOLOResult, task: YOLOTask, selectedIndex: Int?, stageSize: SIMD2<Float>
    ) -> String {
      let count: Int
      switch task {
      case .detect, .segment: count = result.boxes.count
      case .obb: count = result.obb.count
      case .pose: count = result.keypointsList.count
      case .classify: count = result.probs?.top5.count ?? 0
      case .semantic, .depth: count = 0
      }
      return "\(task):\(count):\(result.speed):\(selectedIndex ?? -1):\(stageSize.x):\(stageSize.y)"
    }
  }

  private struct DetectionGlassPill: View {
    let text: String
    let color: ClassColor
    let isSelected: Bool
    let dimmed: Bool
    let onTap: () -> Void

    var body: some View {
      Button(action: onTap) {
        HStack(spacing: 6) {
          Circle()
            .fill(Color(uiColor: color.color))
            .frame(width: 8, height: 8)
          Text(text)
            .font(.system(size: 15, weight: .semibold))
            .lineLimit(1)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
      }
      .buttonStyle(.plain)
      .background(
        isSelected ? Color(uiColor: color.color).opacity(0.85) : Color.black.opacity(0.55),
        in: Capsule()
      )
      .foregroundStyle(isSelected ? Color(uiColor: color.textColor) : .white)
      .overlay(
        Capsule().strokeBorder(
          Color(uiColor: color.color).opacity(0.9), lineWidth: isSelected ? 2 : 1)
      )
      .opacity(dimmed ? 0.35 : 1.0)
      .hoverEffect()
    }
  }

  private struct DepthRangePill: View {
    let minMeters: Float
    let maxMeters: Float

    var body: some View {
      Label(
        String(format: "Metric Depth  %.1fm – %.1fm", minMeters, maxMeters),
        systemImage: "cube.transparent"
      )
      .font(.system(size: 13, weight: .semibold))
      .padding(.horizontal, 14)
      .padding(.vertical, 7)
      .glassBackgroundEffect()
    }
  }

  private struct ClassificationGlassCard: View {
    let entries: [(String, Float)]

    var body: some View {
      VStack(alignment: .leading, spacing: 6) {
        Text("TOP PREDICTIONS")
          .font(.system(size: 10, weight: .bold))
          .foregroundStyle(.secondary)
          .tracking(1)
        ForEach(Array(entries.enumerated()), id: \.offset) { idx, item in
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

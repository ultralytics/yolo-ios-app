// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  SpatialStageView renders YOLO inference results in a visionOS volumetric RealityView: a frameless 16:9 spatial
//  canvas where each task's output lifts off the glass — staggered 3D detection frames, 3D pose skeletons, lifted
//  segmentation masks, sculpted LowLevelMesh metric depth relief with surface distance pins, and a drafting-table
//  OBB view with extruded translucent glass walls. All meshes, textures, materials, and SwiftUI attachments are
//  pooled and updated in place for smooth live streams.

import CoreGraphics
import CoreImage
import Metal
import Observation
import RealityKit
import SwiftUI
import UltralyticsYOLO

struct SpatialStageView: View {
  @Bindable var controller: VisionModelController

  @State private var yaw: Float = 0
  @State private var pitch: Float = 0
  @State private var dragStart: (yaw: Float, pitch: Float)?
  @State private var zoom: Float = 1.0
  @State private var pinchStart: Float?
  @State private var renderer = SpatialStageRenderer()

  var body: some View {
    RealityView { content in
      content.add(renderer.root)
    } update: { _ in
      renderer.root.transform.rotation =
        simd_quatf(angle: yaw, axis: [0, 1, 0]) * simd_quatf(angle: pitch, axis: [1, 0, 0])
      renderer.root.scale = SIMD3<Float>(repeating: zoom)
      renderer.update(
        image: controller.displayImage, frameVersion: controller.frameVersion,
        result: controller.latestResult, resultVersion: controller.resultVersion,
        task: controller.currentYOLOTask, reliefDepth: Float(controller.reliefDepth),
        showDepthColormap: controller.showDepthColormap,
        selectedIndex: controller.selectedDetectionIndex
      ) { index in
        controller.selectedDetectionIndex =
          controller.selectedDetectionIndex == index ? nil : index
      }
    }
    .gesture(
      DragGesture().targetedToAnyEntity()
        .onChanged { value in
          let start = dragStart ?? (yaw, pitch)
          dragStart = start
          yaw = max(-0.16, min(0.16, start.yaw + Float(value.translation.width) * 0.004))
          pitch = max(-0.20, min(0.20, start.pitch + Float(value.translation.height) * 0.004))
        }
        .onEnded { _ in dragStart = nil }
    )
    .simultaneousGesture(
      MagnifyGesture().targetedToAnyEntity()
        .onChanged { value in
          let start = pinchStart ?? zoom
          pinchStart = start
          zoom = max(0.65, min(1.04, start * Float(value.magnification)))
        }
        .onEnded { _ in pinchStart = nil }
    )
    .simultaneousGesture(
      SpatialTapGesture(count: 2).targetedToAnyEntity()
        .onEnded { _ in resetTransform(for: controller.currentYOLOTask) }
    )
    .onChange(of: controller.resetViewToken) { _, _ in
      resetTransform(for: controller.currentYOLOTask)
    }
    .onChange(of: controller.currentYOLOTask) { _, task in resetTransform(for: task) }
  }

  private func resetTransform(for task: YOLOTask) {
    (yaw, pitch) =
      switch task {
      case .depth: (0.08, 0)
      case .obb: (0, -0.18)
      default: (0, 0)
      }
    zoom = 1.0
  }
}

/// Owns pooled RealityKit entities, meshes, textures, and reusable SwiftUI attachments for the spatial stage.
@MainActor
private final class SpatialStageRenderer {
  private struct ReliefVertex {
    var position: SIMD3<Float>
    var uv: SIMD2<Float>
  }

  @MainActor
  private final class TextureSlot {
    private var resource: TextureResource?
    private var dims = (0, 0)
    private var pending: CGImage?
    private var uploading = false

    func update(cgImage: CGImage, apply: @escaping (TextureResource) -> Void) {
      let newDims = (cgImage.width, cgImage.height)
      if let existing = resource, dims == newDims {
        pending = cgImage
        apply(existing)
        guard !uploading else { return }
        uploading = true
        Task { [weak self] in
          while let self, self.resource === existing, let next = self.pending {
            self.pending = nil
            try? await existing.replace(using: next, options: .init(semantic: .color))
          }
          if let self, self.resource === existing { self.uploading = false }
        }
        return
      }
      pending = nil
      uploading = false
      guard let created = try? TextureResource(image: cgImage, options: .init(semantic: .color))
      else { return }
      (resource, dims) = (created, newDims)
      apply(created)
    }
  }

  @MainActor
  private struct EntityPool {
    let mesh: MeshResource
    var entities = [ModelEntity]()
    var active = 0

    mutating func borrow(in parent: Entity) -> ModelEntity {
      defer { active += 1 }
      if active < entities.count { return entities[active] }
      let entity = ModelEntity(mesh: mesh, materials: [])
      parent.addChild(entity)
      entities.append(entity)
      return entity
    }

    mutating func hideUnused(all: Bool = false) {
      let start = all ? 0 : active
      for i in start..<entities.count { entities[i].isEnabled = false }
      active = 0
    }
  }

  let root = Entity()
  private let slabEntity = ModelEntity()
  private let hitEntity = Entity()
  private let maskEntity = ModelEntity()
  private let reliefEntity = ModelEntity()
  private let overlayRoot = Entity()

  private var barPool = EntityPool(mesh: .generateBox(size: 1))
  private var rodPool = EntityPool(mesh: .generateCylinder(height: 1, radius: 1))
  private var jointPool = EntityPool(mesh: .generateSphere(radius: 1))
  private var unlitCache = [UIColor: [UInt8: UnlitMaterial]]()

  private static let maxPills = 12
  private var pillSlots = [(entity: Entity, state: DetectionPillState)]()
  private var depthPinSlots = [(entity: Entity, state: DepthPinState)]()
  private let classifyCardState = ClassificationCardState()
  private let classifyCardEntity = Entity()

  private let slabTexture = TextureSlot()
  private let maskTexture = TextureSlot()
  private let reliefTexture = TextureSlot()
  private var reliefMesh: LowLevelMesh?
  private var reliefMeshResource: MeshResource?

  private var lastStageSize: SIMD2<Float> = .zero
  private var lastFrameVersion: UInt64 = .max
  private var lastMaskResultVersion: UInt64 = .max
  private var lastOverlayKey = ""
  private var lastReliefKey = ""
  private var lastReliefTextureKey = ""

  private static let stageMaxWidth: Float = 1.40
  private static let stageMaxHeight: Float = 0.788
  private static let reliefCols = 96
  private static let reliefRows = 72

  init() {
    [hitEntity, slabEntity, maskEntity, reliefEntity, overlayRoot, classifyCardEntity].forEach {
      root.addChild($0)
    }
    classifyCardEntity.components.set(
      ViewAttachmentComponent(rootView: ClassificationGlassCard(state: classifyCardState)))
    classifyCardEntity.components.set(BillboardComponent())
    hitEntity.components.set(InputTargetComponent())
    [maskEntity, reliefEntity, classifyCardEntity].forEach { $0.isEnabled = false }
  }

  func update(
    image: CGImage?, frameVersion: UInt64, result: YOLOResult?, resultVersion: UInt64,
    task: YOLOTask, reliefDepth: Float, showDepthColormap: Bool, selectedIndex: Int?,
    onSelect: @escaping (Int) -> Void
  ) {
    guard let image else {
      [slabEntity, hitEntity, maskEntity, reliefEntity, classifyCardEntity].forEach {
        $0.isEnabled = false
      }
      hideOverlays(pins: true)
      lastFrameVersion = .max
      lastMaskResultVersion = .max
      lastOverlayKey = ""
      lastReliefKey = ""
      lastReliefTextureKey = ""
      return
    }

    let stageSize = fittedSize(for: CGSize(width: image.width, height: image.height))
    if stageSize != lastStageSize {
      lastStageSize = stageSize
      let plane = MeshResource.generatePlane(
        width: stageSize.x, height: stageSize.y, cornerRadius: 0.024)
      let defaultMat = UnlitMaterial(applyPostProcessToneMap: false)
      slabEntity.model = ModelComponent(
        mesh: plane, materials: slabEntity.model?.materials ?? [defaultMat])
      maskEntity.model = ModelComponent(
        mesh: plane, materials: maskEntity.model?.materials ?? [defaultMat])
      hitEntity.components.set(
        CollisionComponent(
          shapes: [.generateBox(width: stageSize.x, height: stageSize.y, depth: 0.02)]))
      hitEntity.position = [0, 0, -0.015]
    }
    hitEntity.isEnabled = true

    if task == .depth, let depthMap = result?.depthMap {
      [slabEntity, maskEntity, classifyCardEntity].forEach { $0.isEnabled = false }
      hideOverlays()
      lastOverlayKey = ""
      updateDepthRelief(
        image: image, frameVersion: frameVersion, depthMap: depthMap, resultVersion: resultVersion,
        stageSize: stageSize, reliefDepth: reliefDepth, showColormap: showDepthColormap)
      return
    }

    reliefEntity.isEnabled = false
    for slot in depthPinSlots { slot.entity.isEnabled = false }
    lastReliefKey = ""
    lastReliefTextureKey = ""
    slabEntity.isEnabled = true

    if frameVersion != lastFrameVersion {
      lastFrameVersion = frameVersion
      slabTexture.update(cgImage: image) { [weak self] texture in
        var material = UnlitMaterial(applyPostProcessToneMap: false)
        material.color = .init(texture: .init(texture))
        self?.slabEntity.model?.materials = [material]
      }
    }

    let maskImage =
      task == .segment
      ? result?.masks?.combinedMask
      : task == .semantic ? result?.semanticMask?.maskImage : nil
    if let maskImage {
      if resultVersion != lastMaskResultVersion || !maskEntity.isEnabled {
        lastMaskResultVersion = resultVersion
        maskTexture.update(cgImage: maskImage) { [weak self] texture in
          var material = UnlitMaterial(applyPostProcessToneMap: false)
          material.color = .init(texture: .init(texture))
          material.blending = .transparent(opacity: .init(floatLiteral: 0.65))
          self?.maskEntity.model?.materials = [material]
        }
      }
      maskEntity.position = [0, 0, task == .segment ? 0.024 : 0.020]
      maskEntity.isEnabled = true
    } else {
      maskEntity.isEnabled = false
      lastMaskResultVersion = .max
    }

    guard let result else {
      classifyCardEntity.isEnabled = false
      hideOverlays()
      lastOverlayKey = ""
      return
    }

    let count =
      task == .obb
      ? result.obb.count : (task == .detect || task == .segment ? result.boxes.count : 0)
    let activeSelection = selectedIndex.flatMap { $0 < count ? $0 : nil }
    let key = "\(task):\(resultVersion):\(activeSelection ?? -1):\(stageSize.x):\(stageSize.y)"
    guard key != lastOverlayKey else { return }
    lastOverlayKey = key

    var activePills = 0
    classifyCardEntity.isEnabled = false

    switch task {
    case .detect, .segment:
      renderBoxes(
        result.boxes, colors: result.colors, stageSize: stageSize, drawFrames: task == .detect,
        selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
    case .obb:
      renderOBBs(
        result.obb, imageSize: result.orig_shape, colors: result.colors, stageSize: stageSize,
        selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
    case .pose:
      renderPose(result.keypointsList, boxes: result.boxes, stageSize: stageSize)
    case .classify:
      if let probs = result.probs, !probs.top5.isEmpty {
        classifyCardState.entries = Array(zip(probs.top5, probs.top5Confs))
        classifyCardEntity.position = [stageSize.x * 0.28, stageSize.y * 0.24, 0.05]
        classifyCardEntity.isEnabled = true
      }
    case .semantic, .depth:
      break
    }

    barPool.hideUnused()
    rodPool.hideUnused()
    jointPool.hideUnused()
    for i in activePills..<pillSlots.count { pillSlots[i].entity.isEnabled = false }
  }

  private func hideOverlays(pins: Bool = false) {
    barPool.hideUnused(all: true)
    rodPool.hideUnused(all: true)
    jointPool.hideUnused(all: true)
    for slot in pillSlots { slot.entity.isEnabled = false }
    if pins { for slot in depthPinSlots { slot.entity.isEnabled = false } }
  }

  private func fittedSize(for size: CGSize) -> SIMD2<Float> {
    guard size.width > 0, size.height > 0 else { return [Self.stageMaxWidth, Self.stageMaxHeight] }
    let aspect = Float(size.width / size.height)
    return aspect >= Self.stageMaxWidth / Self.stageMaxHeight
      ? [Self.stageMaxWidth, Self.stageMaxWidth / aspect]
      : [Self.stageMaxHeight * aspect, Self.stageMaxHeight]
  }

  // MARK: - 3D Volumetric Depth Relief & Surface Distance Pins

  private func updateDepthRelief(
    image: CGImage, frameVersion: UInt64, depthMap: DepthMap, resultVersion: UInt64,
    stageSize: SIMD2<Float>, reliefDepth: Float, showColormap: Bool
  ) {
    let (cols, rows) = (Self.reliefCols, Self.reliefRows)
    let key = "\(frameVersion):\(resultVersion):\(reliefDepth):\(showColormap):\(stageSize.x)"
    guard key != lastReliefKey else {
      reliefEntity.isEnabled = true
      return
    }
    lastReliefKey = key

    let indexCount = (cols - 1) * (rows - 1) * 6
    let (mesh, resource): (LowLevelMesh, MeshResource)
    if let existingMesh = reliefMesh, let existingResource = reliefMeshResource {
      (mesh, resource) = (existingMesh, existingResource)
    } else {
      var desc = LowLevelMesh.Descriptor()
      desc.vertexCapacity = cols * rows
      desc.indexCapacity = indexCount
      desc.indexType = .uint32
      desc.vertexAttributes = [
        .init(
          semantic: .position, format: .float3,
          offset: MemoryLayout<ReliefVertex>.offset(of: \.position)!),
        .init(
          semantic: .uv0, format: .float2, offset: MemoryLayout<ReliefVertex>.offset(of: \.uv)!),
      ]
      desc.vertexLayouts = [.init(bufferIndex: 0, bufferStride: MemoryLayout<ReliefVertex>.stride)]
      guard let created = try? LowLevelMesh(descriptor: desc) else { return }
      created.withUnsafeMutableIndices { raw in
        let idx = raw.bindMemory(to: UInt32.self)
        var k = 0
        for r in 0..<(rows - 1) {
          for c in 0..<(cols - 1) {
            let tl = UInt32(r * cols + c)
            let (tr, bl, br) = (tl + 1, tl + UInt32(cols), tl + UInt32(cols) + 1)
            (idx[k], idx[k + 1], idx[k + 2], idx[k + 3], idx[k + 4], idx[k + 5]) = (
              tl, bl, tr, tr, bl, br
            )
            k += 6
          }
        }
      }
      created.parts.replaceAll([
        LowLevelMesh.Part(
          indexOffset: 0, indexCount: indexCount, topology: .triangle, materialIndex: 0,
          bounds: BoundingBox(
            min: SIMD3<Float>(-Self.stageMaxWidth / 2, -Self.stageMaxHeight / 2, -0.25),
            max: SIMD3<Float>(Self.stageMaxWidth / 2, Self.stageMaxHeight / 2, 0.25)))
      ])
      guard let createdResource = try? MeshResource(from: created) else { return }
      (reliefMesh, reliefMeshResource) = (created, createdResource)
      reliefEntity.model = ModelComponent(
        mesh: createdResource, materials: [UnlitMaterial(applyPostProcessToneMap: false)])
      (mesh, resource) = (created, createdResource)
    }

    let (dw, dh, low) = (depthMap.width, depthMap.height, depthMap.lowDisparity)
    let invSpan = 1.0 / max(depthMap.highDisparity - low, 1e-6)
    guard dw > 0, dh > 0, depthMap.values.count >= dw * dh else { return }

    // Feather heights smoothly to 0 along the perimeter so the 3D relief stays cleanly framed.
    var heights = [Float](repeating: 0, count: cols * rows)
    var sampledDepths = [Float](repeating: 0, count: cols * rows)
    mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
      let verts = raw.bindMemory(to: ReliefVertex.self)
      for r in 0..<rows {
        let vNorm = Float(r) / Float(rows - 1)
        let y = (0.5 - vNorm) * stageSize.y
        let rowOffset = min(dh - 1, Int(vNorm * Float(dh - 1))) * dw
        let edgeY = min(1, Float(min(r, rows - 1 - r)) / 4.0)
        for c in 0..<cols {
          let uNorm = Float(c) / Float(cols - 1)
          let edge = min(edgeY, min(1, Float(min(c, cols - 1 - c)) / 4.0))
          let smooth = edge * edge * (3 - 2 * edge)
          let d = depthMap.values[rowOffset + min(dw - 1, Int(uNorm * Float(dw - 1)))]
          let z: Float
          if d.isFinite && d > 1e-4 {
            sampledDepths[r * cols + c] = d
            z = (max(0, min(1, (1.0 / d - low) * invSpan)) - 0.5) * reliefDepth * smooth
          } else {
            z = -0.5 * reliefDepth * smooth
          }
          heights[r * cols + c] = z
          verts[r * cols + c] = ReliefVertex(
            position: [(uNorm - 0.5) * stageSize.x, y, z], uv: [uNorm, 1.0 - vNorm])
        }
      }
    }
    mesh.parts.replaceAll([
      LowLevelMesh.Part(
        indexOffset: 0, indexCount: indexCount, topology: .triangle, materialIndex: 0,
        bounds: BoundingBox(
          min: [-stageSize.x / 2, -stageSize.y / 2, -reliefDepth / 2],
          max: [stageSize.x / 2, stageSize.y / 2, reliefDepth / 2]))
    ])

    let textureKey = "\(frameVersion):\(resultVersion):\(showColormap)"
    if textureKey != lastReliefTextureKey {
      lastReliefTextureKey = textureKey
      let textureImage =
        showColormap
        ? depthMap.image.map { shadedDepthImage(colormap: $0, photo: image) } ?? image : image
      reliefTexture.update(cgImage: textureImage) { [weak self] texture in
        var material = UnlitMaterial(applyPostProcessToneMap: false)
        material.color = .init(texture: .init(texture))
        self?.reliefEntity.model = ModelComponent(mesh: resource, materials: [material])
      }
    }
    reliefEntity.isEnabled = true
    placeDepthPins(
      heights: heights, depths: sampledDepths, cols: cols, rows: rows, stageSize: stageSize)
  }

  /// Preserves crisp photographic surface detail through the vibrant jet metric depth colormap.
  private func shadedDepthImage(colormap: CGImage, photo: CGImage) -> CGImage {
    let (depthCI, photoCI) = (CIImage(cgImage: colormap), CIImage(cgImage: photo))
    let scaledDepth = depthCI.transformed(
      by: CGAffineTransform(
        scaleX: photoCI.extent.width / max(depthCI.extent.width, 1),
        y: photoCI.extent.height / max(depthCI.extent.height, 1)))
    let luminance = photoCI.applyingFilter(
      "CIColorControls",
      parameters: [
        kCIInputSaturationKey: 0.0, kCIInputBrightnessKey: 0.08, kCIInputContrastKey: 1.15,
      ])
    let blended = luminance.applyingFilter(
      "CISoftLightBlendMode", parameters: [kCIInputBackgroundImageKey: scaledDepth])
    return visionCIContext.createCGImage(blended, from: photoCI.extent) ?? colormap
  }

  private func placeDepthPins(
    heights: [Float], depths: [Float], cols: Int, rows: Int, stageSize: SIMD2<Float>
  ) {
    let regions: [(ClosedRange<Float>, ClosedRange<Float>, Bool)] = [
      (0.55...0.82, 0.14...0.42, false),
      (0.54...0.78, 0.48...0.78, false),
      (0.38...0.56, 0.24...0.52, false),
      (0.18...0.44, 0.56...0.84, true),
    ]
    var used = 0
    for (rRange, cRange, preferFar) in regions {
      var (bestR, bestC, bestDepth) = (-1, -1, preferFar ? Float(0) : Float.greatestFiniteMagnitude)
      for r in stride(
        from: Int(rRange.lowerBound * Float(rows - 1)),
        through: Int(rRange.upperBound * Float(rows - 1)), by: 2)
      {
        for c in stride(
          from: Int(cRange.lowerBound * Float(cols - 1)),
          through: Int(cRange.upperBound * Float(cols - 1)), by: 2)
        {
          let d = depths[r * cols + c]
          guard d > 1e-4, preferFar ? d > bestDepth : d < bestDepth else { continue }
          (bestR, bestC, bestDepth) = (r, c, d)
        }
      }
      guard bestR >= 0 else { continue }
      while depthPinSlots.count <= used {
        let state = DepthPinState()
        let entity = Entity()
        entity.components.set(ViewAttachmentComponent(rootView: DepthSurfacePin(state: state)))
        entity.components.set(BillboardComponent())
        entity.isEnabled = false
        root.addChild(entity)
        depthPinSlots.append((entity, state))
      }
      let slot = depthPinSlots[used]
      slot.state.text = String(format: bestDepth >= 10 ? "%.1f m" : "%.2f m", bestDepth)
      slot.entity.position = [
        (Float(bestC) / Float(cols - 1) - 0.5) * stageSize.x,
        (0.5 - Float(bestR) / Float(rows - 1)) * stageSize.y + 0.056,
        heights[bestR * cols + bestC] + 0.016,
      ]
      slot.entity.isEnabled = true
      used += 1
    }
    for i in used..<depthPinSlots.count { depthPinSlots[i].entity.isEnabled = false }
  }

  // MARK: - Pooled 3D Boxes, OBB Glass Walls & 3D Pose

  private func renderBoxes(
    _ boxes: [Box], colors: [ClassColor], stageSize: SIMD2<Float>, drawFrames: Bool,
    selectedIndex: Int?, activePills: inout Int, onSelect: @escaping (Int) -> Void
  ) {
    for (index, box) in boxes.enumerated() {
      let color = classColor(box.index, colors: colors)
      let isSelected = selectedIndex == index
      let dimmed = selectedIndex != nil && !isSelected
      let minX = (Float(box.xywhn.minX) - 0.5) * stageSize.x
      let maxX = (Float(box.xywhn.maxX) - 0.5) * stageSize.x
      let topY = (0.5 - Float(box.xywhn.minY)) * stageSize.y
      let pillZ: Float
      if drawFrames {
        let z = 0.018 + Float(box.xywhn.maxY) * 0.036 + (isSelected ? 0.024 : 0)
        let botY = (0.5 - Float(box.xywhn.maxY)) * stageSize.y
        addWireframe(
          corners: [[minX, topY, z], [maxX, topY, z], [maxX, botY, z], [minX, botY, z]],
          color: color.color, thickness: isSelected ? 0.0076 : 0.0052, dimmed: dimmed)
        pillZ = z + 0.014
      } else {
        pillZ = 0.044 + (isSelected ? 0.018 : 0)
      }
      if activePills < Self.maxPills {
        let clampedX = max(-stageSize.x * 0.44, min(stageSize.x * 0.44, (minX + maxX) * 0.5))
        placePill(
          slot: &activePills,
          text: DetectionLabelStyle.text(className: box.cls, confidence: CGFloat(box.conf)),
          color: color, position: [clampedX, topY + (drawFrames ? 0.032 : 0.030), pillZ],
          isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
      }
    }
  }

  private func renderOBBs(
    _ obbs: [OBBResult], imageSize: CGSize, colors: [ClassColor], stageSize: SIMD2<Float>,
    selectedIndex: Int?, activePills: inout Int, onSelect: @escaping (Int) -> Void
  ) {
    for (index, item) in obbs.enumerated() {
      let poly = item.box.toPolygon(in: imageSize)
      guard poly.count == 4 else { continue }
      let color = classColor(item.index, colors: colors)
      let isSelected = selectedIndex == index
      let dimmed = selectedIndex != nil && !isSelected
      let base = poly.map {
        SIMD3<Float>((Float($0.x) - 0.5) * stageSize.x, (0.5 - Float($0.y)) * stageSize.y, 0.002)
      }
      let span = simd_length(base[1] - base[0]) + simd_length(base[2] - base[1])
      let wallHeight: Float = min(0.036, 0.014 + span * 0.04) + (isSelected ? 0.012 : 0)
      let top = base.map { SIMD3<Float>($0.x, $0.y, $0.z + wallHeight) }
      for i in 0..<4 {
        placeWall(
          from: base[i], to: base[(i + 1) % 4], height: wallHeight, color: color.color,
          dimmed: dimmed)
      }
      addWireframe(
        corners: top, color: color.color, thickness: isSelected ? 0.0068 : 0.0046, dimmed: dimmed)
      if activePills < Self.maxPills, let topPt = top.max(by: { $0.y < $1.y }) {
        let clampedX = max(-stageSize.x * 0.44, min(stageSize.x * 0.44, topPt.x))
        placePill(
          slot: &activePills,
          text: DetectionLabelStyle.text(className: item.cls, confidence: CGFloat(item.confidence)),
          color: color, position: [clampedX, topPt.y + 0.030, topPt.z + 0.016],
          isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
      }
    }
  }

  private func renderPose(_ keypointsList: [Keypoints], boxes: [Box], stageSize: SIMD2<Float>) {
    for (personIdx, person) in keypointsList.enumerated() {
      let box = personIdx < boxes.count ? boxes[personIdx].xywhn : nil
      let z: Float = 0.032 + Float(box?.maxY ?? 0.5) * 0.024
      let count = person.xyn.count
      var points = [SIMD3<Float>?](repeating: nil, count: count)
      for i in 0..<count where i < person.conf.count && person.conf[i] >= 0.25 {
        let pt = person.xyn[i]
        guard pt.x > 0 || pt.y > 0 else { continue }
        if let box, !box.contains(CGPoint(x: CGFloat(pt.x), y: CGFloat(pt.y))) { continue }
        let pos = SIMD3<Float>((pt.x - 0.5) * stageSize.x, (0.5 - pt.y) * stageSize.y, z)
        points[i] = pos
        let joint = jointPool.borrow(in: overlayRoot)
        joint.model?.materials = [
          cachedUnlit(for: Keypoints.keypointColor(at: i, count: count), opacity: 1)
        ]
        joint.position = pos
        joint.scale = SIMD3<Float>(repeating: 0.0072)
        joint.isEnabled = true
      }
      guard count == 17 else { continue }
      for (limbIdx, bone) in Keypoints.skeleton.enumerated() {
        guard let start = points[bone[0] - 1], let end = points[bone[1] - 1] else { continue }
        placeSegment(
          from: start, to: end, radius: 0.0042, isBox: false, pool: &rodPool,
          color: Keypoints.limbColor(at: limbIdx), opacity: 1)
      }
    }
  }

  private func addWireframe(corners: [SIMD3<Float>], color: UIColor, thickness: Float, dimmed: Bool)
  {
    let opacity: Float = dimmed ? 0.22 : 0.96
    for i in 0..<corners.count {
      placeSegment(
        from: corners[i], to: corners[(i + 1) % corners.count], radius: thickness * 0.5,
        isBox: true, pool: &barPool, color: color, opacity: opacity)
    }
  }

  private func cachedUnlit(for color: UIColor, opacity: Float) -> UnlitMaterial {
    let alpha = UInt8(clamping: Int(opacity * 255))
    if let cached = unlitCache[color]?[alpha] { return cached }
    var material = UnlitMaterial(applyPostProcessToneMap: false)
    material.color = .init(tint: color)
    if opacity < 0.999 { material.blending = .transparent(opacity: .init(floatLiteral: opacity)) }
    unlitCache[color, default: [:]][alpha] = material
    return material
  }

  private func placeSegment(
    from a: SIMD3<Float>, to b: SIMD3<Float>, radius: Float, isBox: Bool,
    pool: inout EntityPool, color: UIColor, opacity: Float
  ) {
    let delta = b - a
    let length = simd_length(delta)
    guard length > 0.0005 else { return }
    let entity = pool.borrow(in: overlayRoot)
    let r = isBox ? radius * 2 : radius
    entity.model?.materials = [cachedUnlit(for: color, opacity: opacity)]
    entity.position = (a + b) * 0.5
    entity.scale = [r, length, r]
    entity.orientation = simd_quatf(from: [0, 1, 0], to: delta / length)
    entity.isEnabled = true
  }

  private func placeWall(
    from a: SIMD3<Float>, to b: SIMD3<Float>, height: Float, color: UIColor, dimmed: Bool
  ) {
    let delta = b - a
    let length = simd_length(delta)
    guard length > 0.001 else { return }
    let wall = barPool.borrow(in: overlayRoot)
    wall.model?.materials = [cachedUnlit(for: color, opacity: dimmed ? 0.06 : 0.24)]
    wall.position = [(a.x + b.x) * 0.5, (a.y + b.y) * 0.5, a.z + height * 0.5]
    wall.scale = [length, 0.0014, height]
    wall.orientation = simd_quatf(angle: atan2(delta.y, delta.x), axis: [0, 0, 1])
    wall.isEnabled = true
  }

  private func placePill(
    slot: inout Int, text: String, color: ClassColor, position: SIMD3<Float>,
    isSelected: Bool, dimmed: Bool, onTap: @escaping () -> Void
  ) {
    let index = slot
    slot += 1
    while pillSlots.count <= index {
      let state = DetectionPillState()
      let entity = Entity()
      entity.components.set(ViewAttachmentComponent(rootView: DetectionGlassPill(state: state)))
      entity.components.set(BillboardComponent())
      entity.isEnabled = false
      root.addChild(entity)
      pillSlots.append((entity, state))
    }
    let entry = pillSlots[index]
    (
      entry.state.text, entry.state.color, entry.state.isSelected, entry.state.dimmed,
      entry.state.onTap
    ) =
      (text, color, isSelected, dimmed, onTap)
    entry.entity.position = position
    entry.entity.isEnabled = true
  }
}

// MARK: - Reusable @Observable Attachment States & Views

@Observable @MainActor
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
      Text(state.text).font(.system(size: 22, weight: .semibold)).lineLimit(1)
        .padding(.horizontal, 16).padding(.vertical, 8)
    }
    .buttonStyle(.plain)
    .background(
      state.isSelected
        ? Color(uiColor: state.color.color).opacity(0.92) : Color.black.opacity(0.72),
      in: Capsule()
    )
    .foregroundStyle(state.isSelected ? Color(uiColor: state.color.textColor) : .white)
    .overlay(
      Capsule().strokeBorder(
        Color(uiColor: state.color.color).opacity(0.95), lineWidth: state.isSelected ? 2.6 : 1.8)
    )
    .opacity(state.dimmed ? 0.35 : 1.0)
    .hoverEffect()
  }
}

@Observable @MainActor
private final class DepthPinState { var text = "" }

private struct DepthSurfacePin: View {
  let state: DepthPinState

  var body: some View {
    VStack(spacing: 0) {
      Text(state.text).font(.system(size: 22, weight: .semibold).monospacedDigit())
        .foregroundStyle(.white).padding(.horizontal, 14).padding(.vertical, 7)
        .background(Color.black.opacity(0.72), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.white.opacity(0.55), lineWidth: 1.5))
      Rectangle().fill(Color.white.opacity(0.90)).frame(width: 2.2, height: 26)
      Circle().fill(.white).frame(width: 8, height: 8)
    }
  }
}

@Observable @MainActor
private final class ClassificationCardState { var entries: [(String, Float)] = [] }

private struct ClassificationGlassCard: View {
  let state: ClassificationCardState

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text("Top predictions").font(.system(size: 12, weight: .semibold)).foregroundStyle(.secondary)
      ForEach(Array(state.entries.enumerated()), id: \.offset) { idx, item in
        HStack(spacing: 8) {
          Text(item.0).font(.system(size: 14, weight: idx == 0 ? .bold : .medium)).lineLimit(1)
          Spacer(minLength: 8)
          Text(String(format: "%.1f%%", item.1 * 100))
            .font(.system(size: 13, weight: idx == 0 ? .bold : .semibold).monospacedDigit())
            .foregroundStyle(idx == 0 ? .white : .secondary)
        }
        ProgressView(value: Double(item.1)).tint(idx == 0 ? .white : .secondary)
      }
    }
    .padding(14).frame(width: 240).glassBackgroundEffect()
  }
}

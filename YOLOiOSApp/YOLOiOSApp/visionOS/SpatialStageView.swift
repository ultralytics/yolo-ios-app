// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  SpatialStageView renders YOLO inference results in a visionOS volumetric RealityView: a frameless 16:9 spatial
//  canvas where each task's output physically leaves the glass — staggered 3D detection frames, glossy cylindrical 3D
//  pose skeletons, lifted segmentation masks, sculpted LowLevelMesh 3D metric depth relief with surface distance pins,
//  and a drafting-table OBB view with extruded translucent glass walls. All meshes, textures, materials, and SwiftUI
//  attachments are pooled and updated in place for smooth live streams.

import CoreGraphics
import CoreImage
import Metal
import Observation
import RealityKit
import SwiftUI
import UltralyticsYOLO

struct SpatialStageView: View {
  @Bindable var controller: VisionModelController

  @State private var yaw: Float = 0.14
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
          yaw = max(-0.55, min(0.55, start.yaw + Float(value.translation.width) * 0.005))
          pitch = max(-0.52, min(0.45, start.pitch + Float(value.translation.height) * 0.005))
        }
        .onEnded { _ in dragStartAngles = nil }
    )
    .simultaneousGesture(
      MagnifyGesture()
        .targetedToAnyEntity()
        .onChanged { value in
          if pinchStartZoom == nil { pinchStartZoom = zoom }
          guard let start = pinchStartZoom else { return }
          zoom = max(0.65, min(1.25, start * Float(value.magnification)))
        }
        .onEnded { _ in pinchStartZoom = nil }
    )
    .simultaneousGesture(
      SpatialTapGesture(count: 2)
        .targetedToAnyEntity()
        .onEnded { _ in resetTransform(for: controller.currentYOLOTask) }
    )
    .onChange(of: controller.resetViewToken) { _, _ in
      resetTransform(for: controller.currentYOLOTask)
    }
    .onChange(of: controller.currentYOLOTask) { _, newTask in
      resetTransform(for: newTask)
    }
  }

  private static func restingAngles(for task: YOLOTask) -> (yaw: Float, pitch: Float) {
    switch task {
    case .depth: (0.26, 0)  // stronger left-near angle to show sculpted relief profile
    case .obb: (0.08, -0.38)  // tilted back ~22° like an architectural drafting table
    default: (0.14, 0)  // subtle left-near angle so Z-parallax reads immediately
    }
  }

  private func resetTransform(for task: YOLOTask) {
    let resting = Self.restingAngles(for: task)
    yaw = resting.yaw
    pitch = resting.pitch
    zoom = 1.0
  }
}

/// Owns pooled RealityKit entities, meshes, textures, and reusable SwiftUI attachments for the spatial stage.
@MainActor
private final class SpatialStageRenderer {
  let root = Entity()
  private let slabEntity = ModelEntity()
  private let hitEntity = Entity()
  private let maskEntity = ModelEntity()
  private let reliefEntity = ModelEntity()
  private let overlayRoot = Entity()

  // Pooled 3D primitives & material caches (zero per-frame mesh creation at 30 FPS).
  private let unitBoxMesh = MeshResource.generateBox(size: 1)
  private let unitCylinderMesh = MeshResource.generateCylinder(height: 1, radius: 1)
  private let unitSphereMesh = MeshResource.generateSphere(radius: 1)
  private var barPool = [ModelEntity]()
  private var rodPool = [ModelEntity]()
  private var jointPool = [ModelEntity]()
  private var activeBars = 0
  private var activeRods = 0
  private var activeJoints = 0
  private var unlitCache = [UInt64: UnlitMaterial]()
  private var glossyCache = [UInt64: SimpleMaterial]()

  // Reusable SwiftUI attachment slots (created at most once, updated reactively via @Observable).
  private static let maxPills = 12
  private var pillSlots = [(entity: Entity, state: DetectionPillState)]()
  private var depthPinSlots = [(entity: Entity, state: DepthPinState)]()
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
  private var lastReliefTextureKey = ""

  private static let ciContext = CIContext()
  private static let stageMaxWidth: Float = 1.40
  private static let stageMaxHeight: Float = 0.788
  private static let reliefCols = 96
  private static let reliefRows = 72

  private struct ReliefVertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
    var uv: SIMD2<Float>
  }

  init() {
    root.addChild(hitEntity)
    root.addChild(slabEntity)
    root.addChild(maskEntity)
    root.addChild(reliefEntity)
    root.addChild(overlayRoot)

    classifyCardEntity.components.set(
      ViewAttachmentComponent(rootView: ClassificationGlassCard(state: classifyCardState)))
    classifyCardEntity.components.set(BillboardComponent())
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
      hitEntity.isEnabled = false
      maskEntity.isEnabled = false
      reliefEntity.isEnabled = false
      classifyCardEntity.isEnabled = false
      hideAllOverlays()
      hideDepthPins(from: 0)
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
      rebuildStageGeometry(size: stageSize)
    }
    hitEntity.isEnabled = true

    // Volumetric 3D depth relief mode when a depth map is available.
    if task == .depth, let depthMap = result?.depthMap {
      slabEntity.isEnabled = false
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
    hideDepthPins(from: 0)
    lastReliefKey = ""
    lastReliefTextureKey = ""
    slabEntity.isEnabled = true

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
          material.blending = .transparent(opacity: .init(floatLiteral: 0.62))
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
      hideAllOverlays()
      lastOverlayKey = ""
      return
    }

    // Clamp stale selection indices so detections never stay dimmed with no matching pill.
    let activeSelection: Int?
    switch task {
    case .detect, .segment:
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
    activeRods = 0
    activeJoints = 0
    var activePills = 0
    classifyCardEntity.isEnabled = false

    switch task {
    case .detect:
      renderBoxes(
        result.boxes, colors: result.colors, stageSize: stageSize,
        selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
    case .segment:
      renderSegmentPills(
        result.boxes, colors: result.colors, stageSize: stageSize,
        selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
    case .obb:
      renderOBBs(
        result.obb, imageSize: result.orig_shape, colors: result.colors, stageSize: stageSize,
        selectedIndex: activeSelection, activePills: &activePills, onSelect: onSelect)
    case .pose:
      renderPose(
        result.keypointsList, boxes: result.boxes, confThreshold: max(confidenceThreshold, 0.25),
        stageSize: stageSize)
    case .classify:
      if let probs = result.probs {
        let entries = Array(zip(probs.top5, probs.top5Confs))
        if !entries.isEmpty {
          classifyCardState.entries = entries
          classifyCardEntity.position = [stageSize.x * 0.28, stageSize.y * 0.24, 0.05]
          classifyCardEntity.isEnabled = true
        }
      }
    case .semantic, .depth:
      break
    }

    hideUnusedOverlays(
      usedBars: activeBars, usedRods: activeRods, usedJoints: activeJoints, usedPills: activePills)
  }

  private func hideAllOverlays() {
    hideUnusedOverlays(usedBars: 0, usedRods: 0, usedJoints: 0, usedPills: 0)
  }

  private func hideUnusedOverlays(usedBars: Int, usedRods: Int, usedJoints: Int, usedPills: Int) {
    for i in usedBars..<barPool.count { barPool[i].isEnabled = false }
    for i in usedRods..<rodPool.count { rodPool[i].isEnabled = false }
    for i in usedJoints..<jointPool.count { jointPool[i].isEnabled = false }
    for i in usedPills..<pillSlots.count { pillSlots[i].entity.isEnabled = false }
  }

  private func hideDepthPins(from index: Int) {
    for i in index..<depthPinSlots.count { depthPinSlots[i].entity.isEnabled = false }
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
    let plane = MeshResource.generatePlane(width: size.x, height: size.y, cornerRadius: 0.024)
    slabEntity.model = ModelComponent(
      mesh: plane, materials: slabEntity.model?.materials ?? [UnlitMaterial()])
    maskEntity.model = ModelComponent(
      mesh: plane, materials: maskEntity.model?.materials ?? [UnlitMaterial()])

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

  // MARK: - 3D Volumetric Depth Relief & Surface Distance Pins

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
      reliefEntity.isEnabled = true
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

    let low = depthMap.lowDisparity
    let invSpan = 1.0 / max(depthMap.highDisparity - low, 1e-6)

    let dw = depthMap.width
    let dh = depthMap.height
    guard dw > 0, dh > 0, depthMap.values.count >= dw * dh else { return }

    // Invalid pixels sit at the back plane (-0.5 * reliefDepth) instead of mid-plane.
    var heights = [Float](repeating: -0.5 * reliefDepth, count: cols * rows)
    var sampledDepths = [Float](repeating: 0, count: cols * rows)
    for r in 0..<rows {
      let sy = min(dh - 1, Int(Float(r) / Float(rows - 1) * Float(dh - 1)))
      let rowOffset = sy * dw
      for c in 0..<cols {
        let sx = min(dw - 1, Int(Float(c) / Float(cols - 1) * Float(dw - 1)))
        let d = depthMap.values[rowOffset + sx]
        if d.isFinite && d > 1e-4 {
          sampledDepths[r * cols + c] = d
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

    let textureKey = "\(frameVersion):\(resultVersion):\(showColormap)"
    if textureKey != lastReliefTextureKey {
      lastReliefTextureKey = textureKey
      let textureImage =
        showColormap
        ? depthMap.image.map { shadedDepthImage(colormap: $0, photo: image) } ?? image
        : image
      updateTexture(
        cgImage: textureImage, slot: &reliefTexture, dims: &reliefTextureDims,
        task: &reliefUploadTask
      ) { [weak self] texture in
        var material = SimpleMaterial()
        material.color = .init(texture: .init(texture))
        material.roughness = 0.55
        material.metallic = 0.0
        self?.reliefEntity.model = ModelComponent(mesh: resource, materials: [material])
      }
    }
    reliefEntity.isEnabled = true

    placeDepthPins(
      heights: heights, depths: sampledDepths, cols: cols, rows: rows, stageSize: stageSize)
  }

  /// Preserves crisp photographic surface highlights and shadows through the jet metric depth colormap.
  private func shadedDepthImage(colormap: CGImage, photo: CGImage) -> CGImage {
    let depthCI = CIImage(cgImage: colormap)
    let photoCI = CIImage(cgImage: photo)
    let sx = photoCI.extent.width / max(depthCI.extent.width, 1)
    let sy = photoCI.extent.height / max(depthCI.extent.height, 1)
    let scaledDepth = depthCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
    let luminance = photoCI.applyingFilter(
      "CIColorControls",
      parameters: [kCIInputSaturationKey: 0.0, kCIInputContrastKey: 1.25])
    let blended = luminance.applyingFilter(
      "CIOverlayBlendMode",
      parameters: [kCIInputBackgroundImageKey: scaledDepth])
    return Self.ciContext.createCGImage(blended, from: photoCI.extent) ?? colormap
  }

  /// Places four pooled metric distance pins touching the real relief surface across distinct scene zones.
  private func placeDepthPins(
    heights: [Float], depths: [Float], cols: Int, rows: Int, stageSize: SIMD2<Float>
  ) {
    // Four non-overlapping regions: near foreground left, mid-foreground right, mid-room left, far background right.
    let regions: [(rRange: ClosedRange<Float>, cRange: ClosedRange<Float>, preferFar: Bool)] = [
      (0.55...0.82, 0.14...0.42, false),
      (0.54...0.78, 0.48...0.78, false),
      (0.38...0.56, 0.24...0.52, false),
      (0.18...0.44, 0.56...0.84, true),
    ]
    var used = 0
    for region in regions {
      let rMin = Int(region.rRange.lowerBound * Float(rows - 1))
      let rMax = Int(region.rRange.upperBound * Float(rows - 1))
      let cMin = Int(region.cRange.lowerBound * Float(cols - 1))
      let cMax = Int(region.cRange.upperBound * Float(cols - 1))
      var bestR = -1
      var bestC = -1
      var bestDepth: Float = region.preferFar ? 0 : .greatestFiniteMagnitude
      for r in stride(from: rMin, through: rMax, by: 2) {
        for c in stride(from: cMin, through: cMax, by: 2) {
          let d = depths[r * cols + c]
          guard d > 1e-4 else { continue }
          if region.preferFar ? d > bestDepth : d < bestDepth {
            bestDepth = d
            bestR = r
            bestC = c
          }
        }
      }
      guard bestR >= 0 else { continue }
      let uNorm = Float(bestC) / Float(cols - 1)
      let vNorm = Float(bestR) / Float(rows - 1)
      let x = (uNorm - 0.5) * stageSize.x
      let y = (0.5 - vNorm) * stageSize.y
      let z = heights[bestR * cols + bestC]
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
      slot.state.text =
        bestDepth >= 10
        ? String(format: "%.1f m", bestDepth) : String(format: "%.2f m", bestDepth)
      slot.entity.position = [x, y + 0.056, z + 0.016]
      slot.entity.isEnabled = true
      used += 1
    }
    hideDepthPins(from: used)
  }

  // MARK: - Pooled 3D Boxes, Segment Pills, OBB Glass Walls & Glossy 3D Pose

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
      // Ground-plane heuristic: boxes lower in the frame step closer toward the viewer without flickering.
      let z = 0.018 + Float(box.xywhn.maxY) * 0.036 + (isSelected ? 0.024 : 0)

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
        color: color.color, thickness: isSelected ? 0.0076 : 0.0052, dimmed: dimmed)

      if activePills < Self.maxPills {
        let label = DetectionLabelStyle.text(className: box.cls, confidence: CGFloat(box.conf))
        let clampedX = max(-stageSize.x * 0.44, min(stageSize.x * 0.44, (minX + maxX) * 0.5))
        placePill(
          slot: &activePills, text: label, color: color,
          position: [clampedX, topY + 0.032, z + 0.014],
          isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
      }
    }
  }

  private func renderSegmentPills(
    _ boxes: [Box],
    colors: [ClassColor],
    stageSize: SIMD2<Float>,
    selectedIndex: Int?,
    activePills: inout Int,
    onSelect: @escaping (Int) -> Void
  ) {
    for (index, box) in boxes.enumerated() where activePills < Self.maxPills {
      let color = classColor(box.index, colors: colors)
      let isSelected = selectedIndex == index
      let dimmed = selectedIndex != nil && !isSelected
      let cx = (Float(box.xywhn.midX) - 0.5) * stageSize.x
      let topY = (0.5 - Float(box.xywhn.minY)) * stageSize.y
      let clampedX = max(-stageSize.x * 0.44, min(stageSize.x * 0.44, cx))
      let label = DetectionLabelStyle.text(className: box.cls, confidence: CGFloat(box.conf))
      placePill(
        slot: &activePills, text: label, color: color,
        position: [clampedX, topY + 0.030, 0.044 + (isSelected ? 0.018 : 0)],
        isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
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
      let poly = item.box.toPolygon(in: imageSize)
      guard poly.count == 4 else { continue }
      let baseCorners = poly.map { pt in
        SIMD3<Float>(
          (Float(pt.x) - 0.5) * stageSize.x, (0.5 - Float(pt.y)) * stageSize.y, 0.002)
      }
      // Larger oriented objects rise into taller translucent glass walls like an architect's model.
      let span =
        simd_length(baseCorners[1] - baseCorners[0]) + simd_length(baseCorners[2] - baseCorners[1])
      let wallHeight: Float = min(0.052, 0.020 + span * 0.06) + (isSelected ? 0.016 : 0)
      let topCorners = baseCorners.map { SIMD3<Float>($0.x, $0.y, $0.z + wallHeight) }

      for i in 0..<4 {
        let a = baseCorners[i]
        let b = baseCorners[(i + 1) % 4]
        placeWall(from: a, to: b, height: wallHeight, color: color.color, dimmed: dimmed)
      }
      addWireframe(
        corners: topCorners, color: color.color, thickness: isSelected ? 0.0068 : 0.0046,
        dimmed: dimmed)

      if activePills < maxOBBPills {
        let topPoint = topCorners.max(by: { $0.y < $1.y }) ?? topCorners[0]
        let clampedX = max(-stageSize.x * 0.44, min(stageSize.x * 0.44, topPoint.x))
        let label = DetectionLabelStyle.text(
          className: item.cls, confidence: CGFloat(item.confidence))
        placePill(
          slot: &activePills, text: label, color: color,
          position: [clampedX, topPoint.y + 0.030, topPoint.z + 0.016],
          isSelected: isSelected, dimmed: dimmed, onTap: { onSelect(index) })
      }
    }
  }

  private func renderPose(
    _ keypointsList: [Keypoints], boxes: [Box], confThreshold: Float, stageSize: SIMD2<Float>
  ) {
    for (personIdx, person) in keypointsList.enumerated() {
      let box = personIdx < boxes.count ? boxes[personIdx].xywhn : nil
      let z: Float = 0.032 + Float(box?.maxY ?? 0.5) * 0.024
      let count = person.xyn.count
      var points = [SIMD3<Float>?](repeating: nil, count: count)
      for i in 0..<count {
        guard i < person.conf.count, person.conf[i] >= confThreshold else { continue }
        let pt = person.xyn[i]
        guard pt.x > 0 || pt.y > 0 else { continue }
        if let box, !box.contains(CGPoint(x: CGFloat(pt.x), y: CGFloat(pt.y))) { continue }
        let pos = SIMD3<Float>((pt.x - 0.5) * stageSize.x, (0.5 - pt.y) * stageSize.y, z)
        points[i] = pos
        placeJoint(at: pos, radius: 0.010, color: Keypoints.keypointColor(at: i, count: count))
      }
      guard count == 17 else { continue }
      for (limbIndex, bone) in Keypoints.skeleton.enumerated() {
        let a = bone[0] - 1
        let b = bone[1] - 1
        guard a < count, b < count, let start = points[a], let end = points[b] else { continue }
        placeRod(from: start, to: end, radius: 0.0054, color: Keypoints.limbColor(at: limbIndex))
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

  private func colorKey(_ color: UIColor, tag: UInt64) -> UInt64 {
    var r: CGFloat = 0
    var g: CGFloat = 0
    var b: CGFloat = 0
    var a: CGFloat = 0
    color.getRed(&r, green: &g, blue: &b, alpha: &a)
    return (UInt64(UInt8(clamping: Int(r * 255))) << 24)
      | (UInt64(UInt8(clamping: Int(g * 255))) << 16)
      | (UInt64(UInt8(clamping: Int(b * 255))) << 8)
      | tag
  }

  private func cachedUnlit(for color: UIColor, opacity: Float) -> UnlitMaterial {
    let key = colorKey(color, tag: UInt64(UInt8(clamping: Int(opacity * 255))))
    if let cached = unlitCache[key] { return cached }
    var material = UnlitMaterial(color: color)
    material.blending = .transparent(opacity: .init(floatLiteral: opacity))
    unlitCache[key] = material
    return material
  }

  private func cachedGlossy(for color: UIColor) -> SimpleMaterial {
    let key = colorKey(color, tag: 1)
    if let cached = glossyCache[key] { return cached }
    var material = SimpleMaterial(color: color, roughness: 0.18, isMetallic: false)
    material.metallic = 0.15
    glossyCache[key] = material
    return material
  }

  private func borrowBar() -> ModelEntity {
    if activeBars < barPool.count {
      defer { activeBars += 1 }
      return barPool[activeBars]
    }
    let bar = ModelEntity(mesh: unitBoxMesh, materials: [])
    overlayRoot.addChild(bar)
    barPool.append(bar)
    activeBars += 1
    return bar
  }

  private func placeBar(
    from a: SIMD3<Float>, to b: SIMD3<Float>, radius: Float, color: UIColor, dimmed: Bool
  ) {
    let delta = b - a
    let length = simd_length(delta)
    guard length > 0.0005 else { return }
    let bar = borrowBar()
    bar.model?.materials = [cachedUnlit(for: color, opacity: dimmed ? 0.22 : 0.96)]
    bar.position = (a + b) * 0.5
    bar.scale = SIMD3<Float>(radius * 2, length, radius * 2)
    bar.orientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: delta / length)
    bar.isEnabled = true
  }

  /// Extrudes a translucent glass wall perpendicular to the canvas along segment `a`→`b`.
  private func placeWall(
    from a: SIMD3<Float>, to b: SIMD3<Float>, height: Float, color: UIColor, dimmed: Bool
  ) {
    let delta = b - a
    let length = simd_length(delta)
    guard length > 0.001 else { return }
    let wall = borrowBar()
    wall.model?.materials = [cachedUnlit(for: color, opacity: dimmed ? 0.08 : 0.30)]
    wall.position = SIMD3<Float>((a.x + b.x) * 0.5, (a.y + b.y) * 0.5, a.z + height * 0.5)
    wall.scale = SIMD3<Float>(length, 0.0014, height)
    wall.orientation = simd_quatf(angle: atan2(delta.y, delta.x), axis: [0, 0, 1])
    wall.isEnabled = true
  }

  private func placeRod(from a: SIMD3<Float>, to b: SIMD3<Float>, radius: Float, color: UIColor) {
    let delta = b - a
    let length = simd_length(delta)
    guard length > 0.0005 else { return }
    let rod: ModelEntity
    if activeRods < rodPool.count {
      rod = rodPool[activeRods]
    } else {
      rod = ModelEntity(mesh: unitCylinderMesh, materials: [])
      overlayRoot.addChild(rod)
      rodPool.append(rod)
    }
    activeRods += 1
    rod.model?.materials = [cachedGlossy(for: color)]
    rod.position = (a + b) * 0.5
    rod.scale = SIMD3<Float>(radius, length, radius)
    rod.orientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: delta / length)
    rod.isEnabled = true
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
    joint.model?.materials = [cachedGlossy(for: color)]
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
      Text(state.text)
        .font(.system(size: 22, weight: .semibold))
        .lineLimit(1)
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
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

@Observable
@MainActor
private final class DepthPinState {
  var text = ""
}

private struct DepthSurfacePin: View {
  let state: DepthPinState

  var body: some View {
    VStack(spacing: 0) {
      Text(state.text)
        .font(.system(size: 22, weight: .semibold).monospacedDigit())
        .foregroundStyle(.white)
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(Color.black.opacity(0.72), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.white.opacity(0.55), lineWidth: 1.5))
      Rectangle()
        .fill(Color.white.opacity(0.90))
        .frame(width: 2.2, height: 26)
      Circle()
        .fill(.white)
        .frame(width: 8, height: 8)
    }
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
      Text("Top predictions")
        .font(.system(size: 12, weight: .semibold))
        .foregroundStyle(.secondary)
      ForEach(Array(state.entries.enumerated()), id: \.offset) { idx, item in
        HStack(spacing: 8) {
          Text(item.0)
            .font(.system(size: 14, weight: idx == 0 ? .bold : .medium))
            .lineLimit(1)
          Spacer(minLength: 8)
          Text(String(format: "%.1f%%", item.1 * 100))
            .font(.system(size: 13, weight: idx == 0 ? .bold : .semibold).monospacedDigit())
            .foregroundStyle(idx == 0 ? .white : .secondary)
        }
        ProgressView(value: Double(item.1))
          .tint(idx == 0 ? .white : .secondary)
      }
    }
    .padding(14)
    .frame(width: 240)
    .glassBackgroundEffect()
  }
}

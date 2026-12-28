import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import QuartzCore

/// Single tracked obstacle produced by Layer 2 (Dual-Model Local CoreML Engine: YOLO11s COCO + YOLOv8s-OIV7 601-class).
struct YoloObstacle: Sendable {
    let trackId: Int
    /// Model tag: "c" = YOLO11s COCO-80, "o" = YOLOv8s-OIV7 (601 classes)
    let sourceTag: String
    let className: String
    let labelSv: String
    let isMovingClass: Bool
    let isVehicle: Bool
    let isStaticFurniture: Bool
    /// True raw YOLO detection confidence [0.0 ... 1.0] decoded directly from nms=False CoreML tensor.
    let confidence: Float
    /// Normalized upright portrait bounding box in Vision bottom-left coordinates (x=0 left..1 right, y=0 floor..1 ceiling).
    let boundingBox: CGRect
    let consecutiveFrames: Int
    let estimatedDistanceM: Double
    /// Apparent linear scale s = max(bh, sqrt(area)) for scale-invariant optical Tau-margin TTC.
    let scale: Double
    /// Smoothed optical expansion rate (ds/dt) / s in 1/seconds (= 1 / opticalTTC).
    let opticalExpansionRatePerSec: Double
    /// Total area growth since track started (area / firstArea).
    let totalGrowth: Double
    let timestamp: Double

    /// Horizontal center in portrait image (0 = far left, 0.5 = straight ahead, 1 = far right).
    var centerX: Double { Double(boundingBox.midX) }
    /// Vertical center in portrait image (0 = bottom/floor, 1 = top/ceiling).
    var centerY: Double { Double(boundingBox.midY) }
}

/// Lightweight 48x36 visual motion & close flat wall/door metrics computed locally at ~5 Hz (<0.3 ms).
struct VisualFrameMetrics: Sendable {
    let visualMotionPercent: Double
    let centerEdgeEnergy: Double
    let centerLumaStd: Double
    let centerMeanLuma: Double
    let isDarkOrBlocked: Bool
    let timestamp: Double
}

/// Real-time performance snapshot from Layer 2 for telemetry & thermal benchmarking.
struct YoloPerformanceStats: Sendable {
    let modelName: String
    let isLoaded: Bool
    let loadMs: Int
    let warmupMs: Int
    let yoloFps: Double
    let avgInferenceMs: Double
    let worstInferenceMs: Double
    let droppedFrames: Int
}

/// Layer 2 ("Vakten"): 100% offline Dual-Model CoreML detector running interleaved on Apple Neural Engine:
/// - Even frames (~15 Hz): YOLO11s (COCO-80, 416px, raw nms=False) — sharp on people, vehicles, pets, chairs, tables, sofas.
/// - Odd frames (~15 Hz): YOLOv8s-OIV7 (Open Images V7 601 classes, 416px, raw nms=False) — doors, stairs, wardrobes,
///   chests of drawers, cabinets, bookcases, shelves, countertops, appliances, radiators, trash cans, railings.
/// Decodes raw MLMultiArray tensors directly in Swift so true raw confidence [0..1] is NEVER corrupted by Apple Vision NMS!
final class YoloCoreMLDetector {
    private struct ClassProfile {
        let canonicalKey: String
        let labelSv: String
        let nominalHeightM: Double
        let minConfidence: Float
        let minNamedConfidence: Float
        let isMovingActor: Bool
        let isVehicle: Bool
        let isStaticFurniture: Bool
        /// 3 = architectural/safety (Door, Stairs, Person, Vehicle), 2 = specific furniture/appliance, 1 = generic furniture
        let specificity: Int
    }

    private struct LoadedModel {
        let tag: String // "c" or "o"
        let displayName: String
        let mlModel: MLModel
        let inputName: String
        let outputName: String
        let classNames: [String]
        let classProfiles: [ClassProfile?]
        let relevantIndices: [Int]
    }

    private struct RawDetection {
        let sourceTag: String
        let rawName: String
        let profile: ClassProfile
        let confidence: Float
        let box: CGRect // Vision bottom-left upright portrait [0..1, 0..1]
    }

    private struct TrackState {
        let id: Int
        var sourceTag: String
        var className: String
        var profile: ClassProfile
        var lastBox: CGRect
        var firstArea: Double
        var area: Double
        var scale: Double
        var emaExpansionRatePerSec: Double
        var smoothedDistanceM: Double
        var confidence: Float
        var consecutiveFrames: Int
        var lastSeenTime: Double
    }

    /// Calibrated wide-angle vertical focal factor for iPhone 13 mini main camera (matches Safari WIDE_FOCAL_FACTOR = 0.68).
    private static let normalizedVerticalFocal: Double = 0.68
    private static let modelInputSize: Int = 416
    private static let nmsIouThreshold: CGFloat = 0.45
    private static let maxDetectionsPerFrame: Int = 16
    /// Standard YOLO neutral gray letterbox padding (114/255).
    private static let letterboxGray = CIImage(color: CIColor(red: 114.0 / 255.0, green: 114.0 / 255.0, blue: 114.0 / 255.0, alpha: 1.0))
        .cropped(to: CGRect(x: 0, y: 0, width: 416, height: 416))
    private static let deviceRgbSpace = CGColorSpaceCreateDeviceRGB()

    // Lightweight 48x36 grayscale barrier/motion analyzer state (runs on inferenceQueue every 6th frame ~5 Hz)
    private static let gridW = 48
    private static let gridH = 36
    private var prevLumaGrid: [UInt8]?
    private var barrierRgbaScratch = [UInt8](repeating: 0, count: 48 * 36 * 4)
    private var frameCounter = 0

    private let inferenceQueue = DispatchQueue(label: "se.ledsagare.yolo.coreml", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let busyLock = NSLock()
    private var isInferring = false
    private var droppedFramesCount = 0

    private var cocoModel: LoadedModel?
    private var oiv7Model: LoadedModel?
    private var runOiv7Next = false
    private var loggedTensorTags = Set<String>()
    private var letterboxBuffer: CVPixelBuffer?
    private var modelName = "ej laddad"
    private var loadMs = 0
    private var warmupMs = 0

    private var tracks: [TrackState] = []
    private var nextTrackId = 1
    private var inferCountWindow = 0
    private var inferSumMsWindow = 0.0
    private var inferWorstMsWindow = 0.0
    private var lastStatsTime = CACurrentMediaTime()

    private var currentYoloFps = 0.0
    private var currentAvgInferMs = 0.0
    private var currentWorstInferMs = 0.0

    var onDetections: (([YoloObstacle], VisualFrameMetrics?, YoloPerformanceStats) -> Void)?
    var onDiagnostic: ((String, String) -> Void)?

    /// Loads compiled CoreML YOLO11s (COCO-80) + YOLOv8s-OIV7 (601 classes) and warms up Apple Neural Engine.
    func loadModelAsync(completion: @escaping (Result<YoloPerformanceStats, Error>) -> Void) {
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            if self.cocoModel != nil || self.oiv7Model != nil {
                completion(.success(self.snapshotStats()))
                return
            }

            let tLoadStart = CACurrentMediaTime()
            var loadNotes: [String] = []

            if let loadedCoco = self.loadSingleModel(
                resourceName: "yolo11s",
                classesJsonName: "yolo11s_classes",
                tag: "c",
                displayName: "yolo11s",
                isOiv7: false,
                fallbackClasses: Self.defaultCoco80Classes
            ) {
                self.cocoModel = loadedCoco
                loadNotes.append("coco:\(loadedCoco.relevantIndices.count)/\(loadedCoco.classNames.count)")
            }

            if let loadedOiv = self.loadSingleModel(
                resourceName: "yolov8s_oiv7",
                classesJsonName: "oiv7_classes",
                tag: "o",
                displayName: "oiv7",
                isOiv7: true,
                fallbackClasses: []
            ) {
                self.oiv7Model = loadedOiv
                loadNotes.append("oiv7:\(loadedOiv.relevantIndices.count)/\(loadedOiv.classNames.count)")
            }

            guard self.cocoModel != nil || self.oiv7Model != nil else {
                let err = NSError(
                    domain: "se.ledsagare.yolo",
                    code: 404,
                    userInfo: [NSLocalizedDescriptionKey: "Inga CoreML YOLO-modeller hittades i app-paketet."]
                )
                self.onDiagnostic?("yolo_missing", "no_mlmodelc_in_bundle")
                completion(.failure(err))
                return
            }

            if self.cocoModel != nil && self.oiv7Model != nil {
                self.modelName = "yolo11s+oiv7-416"
            } else if self.oiv7Model != nil {
                self.modelName = "oiv7-416"
            } else {
                self.modelName = "yolo11s-416"
            }
            self.loadMs = Int(((CACurrentMediaTime() - tLoadStart) * 1000.0).rounded())

            self.ensureLetterboxBuffer()

            let tWarm = CACurrentMediaTime()
            if let cm = self.cocoModel { self.runWarmup(model: cm) }
            if let om = self.oiv7Model { self.runWarmup(model: om) }
            self.warmupMs = Int(((CACurrentMediaTime() - tWarm) * 1000.0).rounded())

            self.lastStatsTime = CACurrentMediaTime()
            let detail = "\(self.modelName) raw-nms \(loadNotes.joined(separator: " ")) load=\(self.loadMs)ms warm=\(self.warmupMs)ms"
            self.onDiagnostic?("yolo_ready", detail)
            completion(.success(self.snapshotStats()))
        }
    }

    func resetTracking() {
        busyLock.lock()
        droppedFramesCount = 0
        busyLock.unlock()

        inferenceQueue.async { [weak self] in
            self?.tracks.removeAll(keepingCapacity: true)
            self?.nextTrackId = 1
            self?.prevLumaGrid = nil
            self?.frameCounter = 0
            self?.runOiv7Next = false
            self?.loggedTensorTags.removeAll(keepingCapacity: true)
            self?.inferCountWindow = 0
            self?.inferSumMsWindow = 0
            self?.inferWorstMsWindow = 0
            self?.lastStatsTime = CACurrentMediaTime()
        }
    }

    /// Processes a live camera frame on the CoreML queue with exact aspect-preserving #727272 416x416 letterbox.
    /// Alternates YOLO11s (COCO) and YOLOv8s-OIV7 (601 classes) on consecutive frames for 25-30 FPS full coverage.
    func processFrame(_ pixelBuffer: CVPixelBuffer, timestamp: Double) {
        busyLock.lock()
        if isInferring {
            droppedFramesCount += 1
            busyLock.unlock()
            return
        }
        isInferring = true
        busyLock.unlock()

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.busyLock.lock()
                self.isInferring = false
                self.busyLock.unlock()
            }

            // Pick active model for this frame (interleaved 15 Hz COCO + 15 Hz OIV7)
            let activeModel: LoadedModel?
            if let cm = self.cocoModel, let om = self.oiv7Model {
                activeModel = self.runOiv7Next ? om : cm
                self.runOiv7Next.toggle()
            } else {
                activeModel = self.cocoModel ?? self.oiv7Model
            }
            guard let model = activeModel else { return }

            self.ensureLetterboxBuffer()
            guard let targetBuf = self.letterboxBuffer else { return }

            let t0 = CACurrentMediaTime()

            // 1. Rotate raw landscape-right back camera frame upright (.right) and normalize origin to (0, 0)
            let rawOriented = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let extent = rawOriented.extent
            guard extent.width > 0, extent.height > 0 else { return }
            let upright = (extent.origin.x != 0 || extent.origin.y != 0)
                ? rawOriented.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
                : rawOriented

            // 2. Exact aspect-preserving #727272 gray letterbox into 416x416 (zero aspect distortion!)
            let canvasDim = CGFloat(Self.modelInputSize)
            let scale = min(canvasDim / extent.width, canvasDim / extent.height)
            let drawW = extent.width * scale
            let drawH = extent.height * scale
            let padX = ((canvasDim - drawW) * 0.5).rounded(.down)
            let padY = ((canvasDim - drawH) * 0.5).rounded(.down)

            let scaledImg = upright.transformed(
                by: CGAffineTransform(scaleX: scale, y: scale)
                    .concatenating(CGAffineTransform(translationX: padX, y: padY))
            )
            let composited = scaledImg.composited(over: Self.letterboxGray)
            self.ciContext.render(
                composited,
                to: targetBuf,
                bounds: CGRect(x: 0, y: 0, width: canvasDim, height: canvasDim),
                colorSpace: Self.deviceRgbSpace
            )

            // 3. Run CoreML directly (NO Apple Vision NMS!) to obtain true raw [1, 4+C, N] confidences
            let padXNorm = Double(padX / canvasDim)
            let padYNorm = Double(padY / canvasDim)
            let drawWNorm = max(0.05, Double(drawW / canvasDim))
            let drawHNorm = max(0.05, Double(drawH / canvasDim))

            let rawDetections = self.predictAndDecode(
                model: model,
                pixelBuffer: targetBuf,
                padXNorm: padXNorm,
                padYNorm: padYNorm,
                drawWNorm: drawWNorm,
                drawHNorm: drawHNorm
            )

            let inferMs = (CACurrentMediaTime() - t0) * 1000.0
            self.updatePerfWindow(inferMs: inferMs)

            // 4. Fuse & track across both COCO and OIV7 models smoothly at 30 Hz
            let obstacles = self.fuseAndTrack(
                detections: rawDetections,
                activeModelTag: model.tag,
                timestamp: timestamp
            )

            // 5. Every 6th frame (~5 Hz = 200 ms, exact match to Safari RoomChangeDetector cadence),
            // compute lightweight 48x36 visual motion + close flat wall/door metrics
            self.frameCounter += 1
            let visualMetrics: VisualFrameMetrics? = (self.frameCounter % 6 == 0)
                ? self.computeVisualFrameMetrics(upright: upright, srcW: extent.width, srcH: extent.height, timestamp: timestamp)
                : nil

            self.onDetections?(obstacles, visualMetrics, self.snapshotStats())
        }
    }

    // MARK: - Model Loading & Direct CoreML Raw Decoding (nms=False)

    private func loadSingleModel(
        resourceName: String,
        classesJsonName: String,
        tag: String,
        displayName: String,
        isOiv7: Bool,
        fallbackClasses: [String]
    ) -> LoadedModel? {
        guard let modelUrl = Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc") else {
            return nil
        }
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let mlModel = try MLModel(contentsOf: modelUrl, configuration: config)

            let inputName = mlModel.modelDescription.inputDescriptionsByName.keys.first ?? "image"
            let outputName = mlModel.modelDescription.outputDescriptionsByName.keys.first ?? "var_0"

            var classNames = fallbackClasses
            if let jsonUrl = Bundle.main.url(forResource: classesJsonName, withExtension: "json"),
               let data = try? Data(contentsOf: jsonUrl),
               let parsed = try? JSONDecoder().decode([String].self, from: data),
               !parsed.isEmpty {
                classNames = parsed
            }

            var profiles: [ClassProfile?] = []
            profiles.reserveCapacity(classNames.count)
            var relevant: [Int] = []
            for (idx, rawName) in classNames.enumerated() {
                let prof = Self.profileFor(className: rawName, isOiv7: isOiv7)
                profiles.append(prof)
                if prof != nil {
                    relevant.append(idx)
                }
            }

            return LoadedModel(
                tag: tag,
                displayName: displayName,
                mlModel: mlModel,
                inputName: inputName,
                outputName: outputName,
                classNames: classNames,
                classProfiles: profiles,
                relevantIndices: relevant
            )
        } catch {
            onDiagnostic?("yolo_load_err", "\(resourceName): \(error.localizedDescription)")
            return nil
        }
    }

    private func predictAndDecode(
        model: LoadedModel,
        pixelBuffer: CVPixelBuffer,
        padXNorm: Double,
        padYNorm: Double,
        drawWNorm: Double,
        drawHNorm: Double
    ) -> [RawDetection] {
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            model.inputName: MLFeatureValue(pixelBuffer: pixelBuffer)
        ]) else { return [] }

        guard let outFeatures = try? model.mlModel.prediction(from: provider),
              let multiArray = outFeatures.featureValue(for: model.outputName)?.multiArrayValue
        else { return [] }

        let shape = multiArray.shape.map { $0.intValue }
        let strides = multiArray.strides.map { $0.intValue }
        let expectedChannels = 4 + model.classNames.count

        // Determine layout: standard [1, 4+C, N], 2D [4+C, N], or transposed [1, N, 4+C]
        let channelStride: Int
        let anchorStride: Int
        let numAnchors: Int
        let numChannels: Int

        if shape.count == 3 {
            if shape[1] == expectedChannels || (shape[1] < shape[2] && shape[1] >= 84) {
                numChannels = shape[1]
                numAnchors = shape[2]
                channelStride = strides[1]
                anchorStride = strides[2]
            } else {
                numAnchors = shape[1]
                numChannels = shape[2]
                anchorStride = strides[1]
                channelStride = strides[2]
            }
        } else if shape.count == 2 {
            if shape[0] == expectedChannels || shape[0] < shape[1] {
                numChannels = shape[0]
                numAnchors = shape[1]
                channelStride = strides[0]
                anchorStride = strides[1]
            } else {
                numAnchors = shape[0]
                numChannels = shape[1]
                anchorStride = strides[0]
                channelStride = strides[1]
            }
        } else {
            return []
        }

        let maxClassCount = min(model.classProfiles.count, numChannels - 4)
        guard maxClassCount > 0, numAnchors > 0 else { return [] }

        if !loggedTensorTags.contains(model.tag) {
            loggedTensorTags.insert(model.tag)
            onDiagnostic?("yolo_tensor", "\(model.tag) shape=\(shape) dt=\(multiArray.dataType.rawValue) rel=\(model.relevantIndices.count)")
        }

        let maxClassIdx = model.relevantIndices.filter { $0 < maxClassCount }.max() ?? 0
        let maxNeededElement = (4 + maxClassIdx) * channelStride + (numAnchors - 1) * anchorStride
        let invInput = 1.0 / Double(Self.modelInputSize)
        var candidates: [RawDetection] = []
        candidates.reserveCapacity(32)

        // Use iOS 16+ ANE-safe withUnsafeBytes (locks IOSurface/CVPixelBuffer backing for coherent CPU reads)
        multiArray.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress else { return }

            let readVal: (Int) -> Float
            switch multiArray.dataType {
            case .float32:
                guard (maxNeededElement + 1) * MemoryLayout<Float>.stride <= rawBuf.count else { return }
                let ptr = basePtr.assumingMemoryBound(to: Float.self)
                readVal = { idx in ptr[idx] }
            case .float16:
                guard (maxNeededElement + 1) * MemoryLayout<UInt16>.stride <= rawBuf.count else { return }
                #if arch(arm64)
                let ptr = basePtr.assumingMemoryBound(to: Float16.self)
                readVal = { idx in Float(ptr[idx]) }
                #else
                let ptr = basePtr.assumingMemoryBound(to: UInt16.self)
                readVal = { idx in Self.halfBitsToFloat(ptr[idx]) }
                #endif
            case .double:
                guard (maxNeededElement + 1) * MemoryLayout<Double>.stride <= rawBuf.count else { return }
                let ptr = basePtr.assumingMemoryBound(to: Double.self)
                readVal = { idx in Float(ptr[idx]) }
            default:
                return
            }

            // Scan ONLY navigation-relevant class rows (28 for COCO, ~78 for OIV7 -> <0.4 ms!)
            for a in 0..<numAnchors {
                let aBase = a * anchorStride
                var bestClassIdx = -1
                var bestScore: Float = 0.0
                var bestProfile: ClassProfile?

                for cIdx in model.relevantIndices where cIdx < maxClassCount {
                    let score = readVal((4 + cIdx) * channelStride + aBase)
                    if score > bestScore, let prof = model.classProfiles[cIdx], score >= prof.minConfidence {
                        bestScore = score
                        bestClassIdx = cIdx
                        bestProfile = prof
                    }
                }

                guard bestClassIdx >= 0, let profile = bestProfile else { continue }

                let rawCx = Double(readVal(0 * channelStride + aBase))
                let rawCy = Double(readVal(1 * channelStride + aBase))
                let rawW = Double(readVal(2 * channelStride + aBase))
                let rawH = Double(readVal(3 * channelStride + aBase))

                // Auto-handle both pixel space [0..416] and normalized space [0..1]
                let isPixelSpace = (rawCx > 2.0 || rawCy > 2.0 || rawW > 2.0 || rawH > 2.0)
                let cx = isPixelSpace ? rawCx * invInput : rawCx
                let cy = isPixelSpace ? rawCy * invInput : rawCy
                let w = isPixelSpace ? rawW * invInput : rawW
                let h = isPixelSpace ? rawH * invInput : rawH

                guard w > 0.01, h > 0.01 else { continue }

                // Letterbox top-down [0..1] -> un-mapped upright portrait top-down [0..1]
                let x1 = max(0.0, min(1.0, ((cx - w * 0.5) - padXNorm) / drawWNorm))
                let x2 = max(0.0, min(1.0, ((cx + w * 0.5) - padXNorm) / drawWNorm))
                let yTop = max(0.0, min(1.0, ((cy - h * 0.5) - padYNorm) / drawHNorm))
                let yBot = max(0.0, min(1.0, ((cy + h * 0.5) - padYNorm) / drawHNorm))

                let bw = x2 - x1
                let bh = yBot - yTop
                guard bw >= 0.035, bh >= 0.05 else { continue }

                // Convert top-down (0=ceiling, 1=floor) to Vision bottom-left (0=floor, 1=ceiling)
                let y1 = 1.0 - yBot // minY (bottom edge near floor)
                let y2 = 1.0 - yTop // maxY (top edge near ceiling)

                // Reject objects sitting purely high up near the ceiling (top 34% of portrait view)
                if !profile.isMovingActor && y1 > 0.66 {
                    continue
                }

                let box = CGRect(x: x1, y: y1, width: bw, height: bh)

                // Anti-ghost filter for "person": reject own sleeve/arm/lap along bottom/side edge or full-frame shadow
                if profile.canonicalKey == "person" {
                    let area = bw * bh
                    let aspectHOverW = bh / max(0.01, bw)
                    let looksLikeOwnLapOrBottomArm = y1 <= 0.06 && y2 <= 0.62 && aspectHOverW < 1.05
                    let looksLikeOutstretchedEdgeArm = y2 <= 0.72 && (x2 >= 0.97 || x1 <= 0.03) && aspectHOverW < 1.15 && bw >= 0.35
                    let looksLikeFullFrameShadow = area > 0.82 && bestScore < 0.86
                    if looksLikeOwnLapOrBottomArm || looksLikeOutstretchedEdgeArm || looksLikeFullFrameShadow {
                        continue
                    }
                }

                candidates.append(
                    RawDetection(
                        sourceTag: model.tag,
                        rawName: model.classNames[bestClassIdx].lowercased(),
                        profile: profile,
                        confidence: min(1.0, max(0.0, bestScore)),
                        box: box
                    )
                )
            }
        }

        // Fast NMS: prioritize higher specificity on heavily overlapping static objects, then highest confidence
        candidates.sort { a, b in
            if a.profile.specificity != b.profile.specificity && abs(a.confidence - b.confidence) < 0.14 {
                return a.profile.specificity > b.profile.specificity
            }
            return a.confidence > b.confidence
        }

        var kept: [RawDetection] = []
        kept.reserveCapacity(min(candidates.count, Self.maxDetectionsPerFrame))

        for cand in candidates {
            var suppressed = false
            for existing in kept {
                let overlap = Self.iou(cand.box, existing.box)
                if cand.profile.canonicalKey == existing.profile.canonicalKey && overlap > Self.nmsIouThreshold {
                    suppressed = true
                    break
                }
                // Drop duplicate overlapping static/generic labels on the exact same physical object in one frame
                if cand.profile.isStaticFurniture && existing.profile.isStaticFurniture && overlap > 0.55 {
                    suppressed = true
                    break
                }
            }
            if !suppressed {
                kept.append(cand)
                if kept.count >= Self.maxDetectionsPerFrame {
                    break
                }
            }
        }

        return kept
    }

    // MARK: - Unified Cross-Model Tracking & Semantic Fusion

    private func fuseAndTrack(
        detections: [RawDetection],
        activeModelTag: String,
        timestamp: Double
    ) -> [YoloObstacle] {
        // Expire stale tracks unseen for > 1.0s
        tracks.removeAll { timestamp - $0.lastSeenTime > 1.0 }

        var matchedTrackIndices = Set<Int>()

        for det in detections {
            let box = det.box
            let rawDist = Self.estimateDistanceMeters(box: box, profile: det.profile)
            let area = Double(box.width * box.height)
            let newScale = max(Double(box.height), sqrt(area))

            // Pass 1: Match existing track by exact canonical class + IoU (> 0.25)
            var bestTrackIdx: Int?
            var bestScore: CGFloat = 0.25
            for (idx, tr) in tracks.enumerated() where tr.profile.canonicalKey == det.profile.canonicalKey && !matchedTrackIndices.contains(idx) {
                let score = Self.iou(tr.lastBox, box)
                if score > bestScore {
                    bestScore = score
                    bestTrackIdx = idx
                }
            }

            // Pass 2: Cross-class / cross-model static-furniture & architecture continuity (IoU > 0.42)
            // Prevents Door/Wardrobe/Cabinet/Table/Chair flicker across COCO & OIV7 from resetting tracks!
            if bestTrackIdx == nil && det.profile.isStaticFurniture {
                var bestCrossScore: CGFloat = 0.42
                for (idx, tr) in tracks.enumerated() where !matchedTrackIndices.contains(idx) && tr.profile.isStaticFurniture {
                    let score = Self.iou(tr.lastBox, box)
                    if score > bestCrossScore {
                        bestCrossScore = score
                        bestTrackIdx = idx
                    }
                }
            }

            if let idx = bestTrackIdx {
                matchedTrackIndices.insert(idx)
                var tr = tracks[idx]
                let dt = max(0.03, min(0.9, timestamp - tr.lastSeenTime))

                // Semantic fusion: decide whether the new detection should update the track's spoken class
                if tr.profile.canonicalKey != det.profile.canonicalKey {
                    let sameModel = (tr.sourceTag == det.sourceTag)
                    let detMoreSpecific = det.profile.specificity > tr.profile.specificity
                    let detMuchMoreConfident = det.confidence >= tr.confidence + 0.16
                    let sameSpecificityBetter = det.profile.specificity == tr.profile.specificity
                        && (sameModel ? det.confidence >= tr.confidence - 0.03 : det.confidence >= tr.confidence + 0.06)

                    if detMoreSpecific || detMuchMoreConfident || sameSpecificityBetter {
                        tr.profile = det.profile
                        tr.className = det.profile.canonicalKey
                        tr.sourceTag = det.sourceTag
                        tr.confidence = det.confidence
                    } else {
                        // Keep existing stronger/more specific label, gently maintain confidence
                        tr.confidence = max(tr.confidence * 0.92, det.confidence)
                    }
                } else {
                    tr.sourceTag = det.sourceTag
                    tr.confidence = 0.40 * tr.confidence + 0.60 * det.confidence
                }

                let instantExp = tr.scale > 0.02
                    ? max(-2.0, min(3.5, (newScale - tr.scale) / (tr.scale * dt)))
                    : 0.0
                let nextFrames = tr.consecutiveFrames + 1
                let rawExp = nextFrames >= 3
                    ? (0.35 * instantExp + 0.65 * tr.emaExpansionRatePerSec)
                    : 0.0
                let cleanExp = abs(rawExp) < 0.05 ? 0.0 : rawExp

                tr.area = 0.35 * tr.area + 0.65 * area
                tr.scale = 0.35 * tr.scale + 0.65 * newScale
                tr.emaExpansionRatePerSec = cleanExp
                tr.smoothedDistanceM = 0.45 * rawDist + 0.55 * tr.smoothedDistanceM
                tr.lastBox = box
                tr.consecutiveFrames = nextFrames
                tr.lastSeenTime = timestamp
                tracks[idx] = tr
            } else {
                let id = nextTrackId
                nextTrackId += 1
                let newTrack = TrackState(
                    id: id,
                    sourceTag: det.sourceTag,
                    className: det.profile.canonicalKey,
                    profile: det.profile,
                    lastBox: box,
                    firstArea: area,
                    area: area,
                    scale: newScale,
                    emaExpansionRatePerSec: 0.0,
                    smoothedDistanceM: rawDist,
                    confidence: det.confidence,
                    consecutiveFrames: 1,
                    lastSeenTime: timestamp
                )
                tracks.append(newTrack)
                matchedTrackIndices.insert(tracks.count - 1)
            }
        }

        // Emit all confirmed tracks active on THIS frame OR smoothly carried from the alternating model (<0.24s ago)
        var output: [YoloObstacle] = []
        output.reserveCapacity(tracks.count)

        for (idx, tr) in tracks.enumerated() {
            guard tr.consecutiveFrames >= 2 else { continue }
            let matchedNow = matchedTrackIndices.contains(idx)
            let carriedFromOtherModel = (tr.sourceTag != activeModelTag) && (timestamp - tr.lastSeenTime <= 0.24)
            guard matchedNow || carriedFromOtherModel else { continue }

            let spokenLabel = tr.confidence < tr.profile.minNamedConfidence ? "Hinder" : tr.profile.labelSv
            let totalGrowth = tr.firstArea > 0.001 ? tr.area / tr.firstArea : 1.0

            output.append(
                YoloObstacle(
                    trackId: tr.id,
                    sourceTag: tr.sourceTag,
                    className: tr.className,
                    labelSv: spokenLabel,
                    isMovingClass: tr.profile.isMovingActor,
                    isVehicle: tr.profile.isVehicle,
                    isStaticFurniture: tr.profile.isStaticFurniture,
                    confidence: tr.confidence,
                    boundingBox: tr.lastBox,
                    consecutiveFrames: tr.consecutiveFrames,
                    estimatedDistanceM: tr.smoothedDistanceM,
                    scale: tr.scale,
                    opticalExpansionRatePerSec: tr.emaExpansionRatePerSec,
                    totalGrowth: totalGrowth,
                    timestamp: timestamp
                )
            )
        }

        return output.sorted { $0.estimatedDistanceM < $1.estimatedDistanceM }
    }

    // MARK: - Rich Swedish Navigation Catalog (COCO-80 + Open Images V7 601-class)

    private static func profileFor(className rawName: String, isOiv7: Bool) -> ClassProfile? {
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        // --- ARCHITECTURAL & SAFETY-CRITICAL (Specificity 3) ---
        switch name {
        case "door":
            return ClassProfile(canonicalKey: "door", labelSv: "Dörr", nominalHeightM: 2.00, minConfidence: 0.30, minNamedConfidence: 0.34, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 3)
        case "stairs":
            return ClassProfile(canonicalKey: "stairs", labelSv: "Trappa", nominalHeightM: 1.40, minConfidence: 0.30, minNamedConfidence: 0.34, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 3)
        case "person", "man", "woman", "boy", "girl":
            let minC: Float = isOiv7 ? 0.45 : 0.55
            return ClassProfile(canonicalKey: "person", labelSv: "Person", nominalHeightM: 1.68, minConfidence: minC, minNamedConfidence: minC, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "bicycle":
            let minC: Float = isOiv7 ? 0.38 : 0.42
            return ClassProfile(canonicalKey: "bicycle", labelSv: "Cykel", nominalHeightM: 1.05, minConfidence: minC, minNamedConfidence: minC, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "car", "taxi", "ambulance":
            let minC: Float = isOiv7 ? 0.40 : 0.42
            return ClassProfile(canonicalKey: "car", labelSv: "Bil", nominalHeightM: 1.48, minConfidence: minC, minNamedConfidence: minC, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "van":
            return ClassProfile(canonicalKey: "van", labelSv: "Skåpbil", nominalHeightM: 1.90, minConfidence: 0.40, minNamedConfidence: 0.44, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "motorcycle":
            return ClassProfile(canonicalKey: "motorcycle", labelSv: "Motorcykel", nominalHeightM: 1.15, minConfidence: 0.42, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "bus":
            return ClassProfile(canonicalKey: "bus", labelSv: "Buss", nominalHeightM: 2.85, minConfidence: 0.42, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "truck":
            return ClassProfile(canonicalKey: "truck", labelSv: "Lastbil", nominalHeightM: 2.55, minConfidence: 0.42, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "segway":
            return ClassProfile(canonicalKey: "segway", labelSv: "Elsparkcykel", nominalHeightM: 1.10, minConfidence: 0.42, minNamedConfidence: 0.45, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "skateboard":
            return ClassProfile(canonicalKey: "skateboard", labelSv: "Sparkcykel", nominalHeightM: 0.95, minConfidence: 0.44, minNamedConfidence: 0.44, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "wheelchair":
            return ClassProfile(canonicalKey: "wheelchair", labelSv: "Rullstol", nominalHeightM: 0.95, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "cart", "golf cart":
            return ClassProfile(canonicalKey: "cart", labelSv: "Vagn", nominalHeightM: 0.95, minConfidence: 0.40, minNamedConfidence: 0.44, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "dog":
            return ClassProfile(canonicalKey: "dog", labelSv: "Hund", nominalHeightM: 0.55, minConfidence: 0.44, minNamedConfidence: 0.44, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "cat":
            return ClassProfile(canonicalKey: "cat", labelSv: "Katt", nominalHeightM: 0.30, minConfidence: 0.46, minNamedConfidence: 0.46, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "horse":
            return ClassProfile(canonicalKey: "horse", labelSv: "Häst", nominalHeightM: 1.65, minConfidence: 0.48, minNamedConfidence: 0.48, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "fire hydrant", "parking meter", "street light":
            return ClassProfile(canonicalKey: "pole", labelSv: "Stolpe", nominalHeightM: 1.15, minConfidence: 0.38, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "tree":
            return ClassProfile(canonicalKey: "tree", labelSv: "Träd", nominalHeightM: 2.60, minConfidence: 0.42, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "stop sign", "traffic sign":
            return ClassProfile(canonicalKey: "sign", labelSv: "Skylt", nominalHeightM: 0.75, minConfidence: 0.40, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "traffic light":
            return ClassProfile(canonicalKey: "traffic_light", labelSv: "Trafikljus", nominalHeightM: 1.20, minConfidence: 0.42, minNamedConfidence: 0.45, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)

        // --- SPECIFIC INDOOR FURNITURE, STORAGE & APPLIANCES (Specificity 2) ---
        case "wardrobe", "closet":
            return ClassProfile(canonicalKey: "wardrobe", labelSv: "Garderob", nominalHeightM: 1.95, minConfidence: 0.32, minNamedConfidence: 0.36, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "chest of drawers":
            return ClassProfile(canonicalKey: "dresser", labelSv: "Byrå", nominalHeightM: 0.90, minConfidence: 0.32, minNamedConfidence: 0.36, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "cabinetry", "cupboard", "bathroom cabinet", "filing cabinet":
            return ClassProfile(canonicalKey: "cabinet", labelSv: "Skåp", nominalHeightM: 1.25, minConfidence: 0.32, minNamedConfidence: 0.36, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "bookcase":
            return ClassProfile(canonicalKey: "bookcase", labelSv: "Bokhylla", nominalHeightM: 1.65, minConfidence: 0.32, minNamedConfidence: 0.36, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "shelf":
            return ClassProfile(canonicalKey: "shelf", labelSv: "Hylla", nominalHeightM: 1.10, minConfidence: 0.34, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "countertop":
            return ClassProfile(canonicalKey: "countertop", labelSv: "Bänkskiva", nominalHeightM: 0.90, minConfidence: 0.34, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "kitchen & dining room table":
            return ClassProfile(canonicalKey: "dining_table", labelSv: "Matbord", nominalHeightM: 0.74, minConfidence: 0.34, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "coffee table":
            return ClassProfile(canonicalKey: "coffee_table", labelSv: "Soffbord", nominalHeightM: 0.48, minConfidence: 0.34, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "desk":
            return ClassProfile(canonicalKey: "desk", labelSv: "Skrivbord", nominalHeightM: 0.75, minConfidence: 0.34, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "nightstand":
            return ClassProfile(canonicalKey: "nightstand", labelSv: "Nattduksbord", nominalHeightM: 0.58, minConfidence: 0.34, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "dining table", "table", "billiard table":
            let minC: Float = isOiv7 ? 0.34 : 0.38
            return ClassProfile(canonicalKey: "table", labelSv: "Bord", nominalHeightM: 0.73, minConfidence: minC, minNamedConfidence: minC + 0.04, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "chair":
            let minC: Float = isOiv7 ? 0.36 : 0.40
            return ClassProfile(canonicalKey: "chair", labelSv: "Stol", nominalHeightM: 0.82, minConfidence: minC, minNamedConfidence: minC + 0.06, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "stool":
            return ClassProfile(canonicalKey: "stool", labelSv: "Pall", nominalHeightM: 0.55, minConfidence: 0.36, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "couch", "loveseat", "sofa bed", "studio couch":
            let minC: Float = isOiv7 ? 0.36 : 0.40
            return ClassProfile(canonicalKey: "couch", labelSv: "Soffa", nominalHeightM: 0.85, minConfidence: minC, minNamedConfidence: minC + 0.06, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "bed", "infant bed":
            let minC: Float = isOiv7 ? 0.38 : 0.44
            return ClassProfile(canonicalKey: "bed", labelSv: "Säng", nominalHeightM: 0.65, minConfidence: minC, minNamedConfidence: minC + 0.08, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "bench":
            return ClassProfile(canonicalKey: "bench", labelSv: "Bänk", nominalHeightM: 0.78, minConfidence: 0.40, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "refrigerator":
            let minC: Float = isOiv7 ? 0.46 : 0.54
            return ClassProfile(canonicalKey: "refrigerator", labelSv: "Kylskåp", nominalHeightM: 1.78, minConfidence: minC, minNamedConfidence: minC + 0.06, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "oven", "gas stove":
            let minC: Float = isOiv7 ? 0.44 : 0.48
            return ClassProfile(canonicalKey: "oven", labelSv: "Spis", nominalHeightM: 0.88, minConfidence: minC, minNamedConfidence: minC + 0.08, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "microwave oven":
            return ClassProfile(canonicalKey: "microwave", labelSv: "Mikro", nominalHeightM: 0.35, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "dishwasher":
            return ClassProfile(canonicalKey: "dishwasher", labelSv: "Diskmaskin", nominalHeightM: 0.84, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "washing machine":
            return ClassProfile(canonicalKey: "washing_machine", labelSv: "Tvättmaskin", nominalHeightM: 0.85, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "sink":
            return ClassProfile(canonicalKey: "sink", labelSv: "Handfat", nominalHeightM: 0.55, minConfidence: 0.44, minNamedConfidence: 0.54, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "toilet":
            let minC: Float = isOiv7 ? 0.50 : 0.56
            return ClassProfile(canonicalKey: "toilet", labelSv: "Toalett", nominalHeightM: 0.75, minConfidence: minC, minNamedConfidence: minC + 0.08, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "bathtub":
            return ClassProfile(canonicalKey: "bathtub", labelSv: "Badkar", nominalHeightM: 0.60, minConfidence: 0.40, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "shower":
            return ClassProfile(canonicalKey: "shower", labelSv: "Dusch", nominalHeightM: 1.90, minConfidence: 0.40, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "fireplace", "wood-burning stove":
            return ClassProfile(canonicalKey: "fireplace", labelSv: "Kamin", nominalHeightM: 1.10, minConfidence: 0.40, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "heater":
            return ClassProfile(canonicalKey: "heater", labelSv: "Element", nominalHeightM: 0.65, minConfidence: 0.42, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "ladder":
            return ClassProfile(canonicalKey: "ladder", labelSv: "Stege", nominalHeightM: 1.70, minConfidence: 0.36, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "waste container":
            return ClassProfile(canonicalKey: "trash", labelSv: "Soptunna", nominalHeightM: 0.68, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "tv", "television":
            return ClassProfile(canonicalKey: "tv", labelSv: "TV", nominalHeightM: 0.72, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "computer monitor":
            return ClassProfile(canonicalKey: "monitor", labelSv: "Skärm", nominalHeightM: 0.45, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "piano":
            return ClassProfile(canonicalKey: "piano", labelSv: "Piano", nominalHeightM: 1.15, minConfidence: 0.40, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "stationary bicycle":
            return ClassProfile(canonicalKey: "exercise_bike", labelSv: "Träningscykel", nominalHeightM: 1.15, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "treadmill":
            return ClassProfile(canonicalKey: "treadmill", labelSv: "Löpband", nominalHeightM: 1.25, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "training bench", "indoor rower":
            return ClassProfile(canonicalKey: "gym_equip", labelSv: "Träningsredskap", nominalHeightM: 0.65, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "mirror":
            return ClassProfile(canonicalKey: "mirror", labelSv: "Spegel", nominalHeightM: 1.10, minConfidence: 0.42, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "potted plant", "houseplant", "flowerpot":
            return ClassProfile(canonicalKey: "plant", labelSv: "Krukväxt", nominalHeightM: 0.70, minConfidence: 0.42, minNamedConfidence: 0.52, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "lamp":
            return ClassProfile(canonicalKey: "lamp", labelSv: "Lampa", nominalHeightM: 1.10, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "suitcase":
            return ClassProfile(canonicalKey: "suitcase", labelSv: "Resväska", nominalHeightM: 0.65, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 2)
        case "backpack":
            return ClassProfile(canonicalKey: "backpack", labelSv: "Ryggsäck", nominalHeightM: 0.48, minConfidence: 0.44, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 2)
        case "luggage and bags":
            return ClassProfile(canonicalKey: "bag", labelSv: "Väska", nominalHeightM: 0.52, minConfidence: 0.44, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 2)
        case "umbrella":
            return ClassProfile(canonicalKey: "umbrella", labelSv: "Paraply", nominalHeightM: 0.90, minConfidence: 0.44, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 2)
        case "box":
            return ClassProfile(canonicalKey: "box", labelSv: "Låda", nominalHeightM: 0.48, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)

        // --- GENERIC FALLBACK (Specificity 1: yields to any specific class on overlap!) ---
        case "furniture":
            return ClassProfile(canonicalKey: "furniture", labelSv: "Möbel", nominalHeightM: 0.88, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 1)
        case "home appliance", "kitchen appliance":
            return ClassProfile(canonicalKey: "appliance", labelSv: "Hinder", nominalHeightM: 0.90, minConfidence: 0.42, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 1)

        default:
            return nil
        }
    }

    private static let defaultCoco80Classes: [String] = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"
    ]

    /// Calibrated pinhole distance estimator matching Safari controlLayer.ts (focal 0.68 + edge-clipped adjustment).
    private static func estimateDistanceMeters(box: CGRect, profile: ClassProfile) -> Double {
        let bh = max(0.06, Double(box.height))
        let isEdgeClipped = box.minY <= 0.04 || box.maxY >= 0.96
        let effectiveH = isEdgeClipped ? min(1.15, bh * 1.18) : bh
        let rawDist = (profile.nominalHeightM * normalizedVerticalFocal) / max(0.10, effectiveH)
        return max(0.30, min(6.0, rawDist))
    }

    /// Lightweight 48x36 grayscale visual motion + close flat wall/door flatness detector (ported from Safari RoomChangeDetector).
    private func computeVisualFrameMetrics(
        upright: CIImage,
        srcW: CGFloat,
        srcH: CGFloat,
        timestamp: Double
    ) -> VisualFrameMetrics {
        let gw = Self.gridW
        let gh = Self.gridH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: CGFloat(gw) / srcW, y: CGFloat(gh) / srcH))
        ciContext.render(
            scaled,
            toBitmap: &barrierRgbaScratch,
            rowBytes: gw * 4,
            bounds: CGRect(x: 0, y: 0, width: gw, height: gh),
            format: .RGBA8,
            colorSpace: Self.deviceRgbSpace
        )

        let count = gw * gh
        var curr = [UInt8](repeating: 0, count: count)
        var lumaSum = 0
        var diffSum = 0
        let prev = prevLumaGrid

        for p in 0..<count {
            let i = p * 4
            let r = Int(barrierRgbaScratch[i])
            let g = Int(barrierRgbaScratch[i + 1])
            let b = Int(barrierRgbaScratch[i + 2])
            let y = UInt8((r * 77 + g * 150 + b * 29) >> 8)
            curr[p] = y
            lumaSum += Int(y)
            if let prev {
                diffSum += abs(Int(y) - Int(prev[p]))
            }
        }
        prevLumaGrid = curr

        let avgLuma = Double(lumaSum) / Double(count)
        let isDarkOrBlocked = avgLuma < 14.0
        let motionPercent = prev != nil
            ? min(100.0, (Double(diffSum) / Double(count) / 255.0) * 400.0)
            : 0.0

        // Vertically symmetric center torso/wall/door patch [x: 12..36 (25%..75%), y: 9..27 (25%..75%)]
        var cSum = 0.0
        var cSqSum = 0.0
        var cEdgeSum = 0.0
        var cCount = 0

        for y in 9..<27 {
            let row = y * gw
            let rowUp = (y + 1) * gw
            for x in 12..<36 {
                let v = Double(curr[row + x])
                let gx = abs(Double(curr[row + x + 1]) - v)
                let gy = abs(Double(curr[rowUp + x]) - v)
                cSum += v
                cSqSum += v * v
                cEdgeSum += (gx + gy)
                cCount += 1
            }
        }

        let cMean = cCount > 0 ? cSum / Double(cCount) : 120.0
        let cVar = cCount > 0 ? max(0.0, cSqSum / Double(cCount) - cMean * cMean) : 1600.0
        let cStd = sqrt(cVar)
        let cEdge = cCount > 0 ? cEdgeSum / Double(cCount) : 20.0

        return VisualFrameMetrics(
            visualMotionPercent: motionPercent,
            centerEdgeEnergy: cEdge,
            centerLumaStd: cStd,
            centerMeanLuma: cMean,
            isDarkOrBlocked: isDarkOrBlocked,
            timestamp: timestamp
        )
    }

    private func ensureLetterboxBuffer() {
        guard letterboxBuffer == nil else { return }
        var pb: CVPixelBuffer?
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
        ] as CFDictionary
        if CVPixelBufferCreate(
            kCFAllocatorDefault,
            Self.modelInputSize,
            Self.modelInputSize,
            kCVPixelFormatType_32BGRA,
            attrs,
            &pb
        ) == kCVReturnSuccess {
            letterboxBuffer = pb
        }
    }

    private func runWarmup(model: LoadedModel) {
        ensureLetterboxBuffer()
        guard let pixelBuffer = letterboxBuffer else { return }
        ciContext.render(
            Self.letterboxGray,
            to: pixelBuffer,
            bounds: CGRect(x: 0, y: 0, width: Self.modelInputSize, height: Self.modelInputSize),
            colorSpace: Self.deviceRgbSpace
        )
        if let provider = try? MLDictionaryFeatureProvider(dictionary: [
            model.inputName: MLFeatureValue(pixelBuffer: pixelBuffer)
        ]) {
            _ = try? model.mlModel.prediction(from: provider)
        }
    }

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        if inter.isNull || inter.isEmpty { return 0 }
        let interArea = inter.width * inter.height
        let unionArea = (a.width * a.height) + (b.width * b.height) - interArea
        guard unionArea > 0 else { return 0 }
        return interArea / unionArea
    }

    #if !arch(arm64)
    private static func halfBitsToFloat(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            return Float(bitPattern: sign) + Float(frac) * powf(2.0, -24.0) * (sign != 0 ? -1.0 : 1.0)
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F800000 | (frac << 13))
        }
        let fExp = UInt32(exp + (127 - 15)) << 23
        return Float(bitPattern: sign | fExp | (frac << 13))
    }
    #endif

    private func updatePerfWindow(inferMs: Double) {
        inferCountWindow += 1
        inferSumMsWindow += inferMs
        if inferMs > inferWorstMsWindow {
            inferWorstMsWindow = inferMs
        }

        let now = CACurrentMediaTime()
        let elapsed = now - lastStatsTime
        if elapsed >= 1.0 {
            currentYoloFps = Double(inferCountWindow) / elapsed
            currentAvgInferMs = inferSumMsWindow / Double(max(1, inferCountWindow))
            currentWorstInferMs = inferWorstMsWindow
            inferCountWindow = 0
            inferSumMsWindow = 0
            inferWorstMsWindow = 0
            lastStatsTime = now
        }
    }

    private func snapshotStats() -> YoloPerformanceStats {
        busyLock.lock()
        let dropped = droppedFramesCount
        busyLock.unlock()
        return YoloPerformanceStats(
            modelName: modelName,
            isLoaded: cocoModel != nil || oiv7Model != nil,
            loadMs: loadMs,
            warmupMs: warmupMs,
            yoloFps: (currentYoloFps * 10).rounded() / 10,
            avgInferenceMs: (currentAvgInferMs * 10).rounded() / 10,
            worstInferenceMs: (currentWorstInferMs * 10).rounded() / 10,
            droppedFrames: dropped
        )
    }
}

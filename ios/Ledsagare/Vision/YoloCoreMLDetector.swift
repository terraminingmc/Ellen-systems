import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import QuartzCore

/// Single tracked obstacle produced by Layer 2 (YOLO11s COCO-80, 416px, raw nms=False).
struct YoloObstacle: Sendable {
    let trackId: Int
    /// Model tag: "c" = YOLO11s COCO-80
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

/// Real-time 3D monocular depth metrics computed on Apple Neural Engine via DepthAnythingV2SmallF16 (~5 Hz).
/// All values are valid-region p95 normalized (excluding bottom 18% shirt/hand) for scale invariance.
struct DepthFrameMetrics: Sendable {
    let p05: Double
    let p50: Double
    let p95: Double
    let torso25: Double
    let torso50: Double
    let torso80: Double
    let torsoNorm: Double
    let lowMid80: Double
    let floorNear50: Double
    let torsoToFloorRatio: Double
    let lowMidToFloorRatio: Double
    let left50: Double
    let right50: Double
    let freeSide: String // "left" | "right" | "unknown"
    /// 6 vertical center strips from near floor (s0) up to mid-torso (s5)
    let strips: [Double]
    let hvEdgeRatio: Double
    let stepRowPeaks: Int
    let hasDropOffTrough: Bool
    let hasRisingStepWall: Bool
    let depthInferMs: Double
    let timestamp: Double

    /// Compact 64x48 top-down validP95-normalized disparity grid for per-box 3D rug/floor cross-checks.
    let gridW: Int
    let gridH: Int
    let normalizedGrid: [Float]

    /// Samples median 3D depth inside a Vision bottom-left bounding box (y=0 floor, y=1 ceiling)
    /// and returns ratios against near floor (`floorNear50`) to reject flat floor rugs misread as beds/furniture.
    func sampleBoxDepthRatios(visionBox: CGRect) -> (boxToFloor: Double, upperToFloor: Double) {
        guard gridW > 0, gridH > 0, normalizedGrid.count == gridW * gridH else {
            return (1.0, 1.0)
        }
        let topY = max(0.0, min(1.0, 1.0 - Double(visionBox.maxY)))
        let botY = max(0.0, min(1.0, 1.0 - Double(visionBox.minY)))
        let midY = (topY + botY) * 0.5
        let x1 = max(0.0, min(1.0, Double(visionBox.minX)))
        let x2 = max(0.0, min(1.0, Double(visionBox.maxX)))

        let box50 = Self.regionQuantile(grid: normalizedGrid, w: gridW, h: gridH, x1: x1, y1: topY, x2: x2, y2: botY, q: 0.50)
        let upper50 = Self.regionQuantile(grid: normalizedGrid, w: gridW, h: gridH, x1: x1, y1: topY, x2: x2, y2: midY, q: 0.50)
        let denom = max(0.05, floorNear50)
        return (box50 / denom, upper50 / denom)
    }

    static func regionQuantile(
        grid: [Float],
        w: Int,
        h: Int,
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
        q: Double
    ) -> Double {
        let ix1 = max(0, min(w - 1, Int(floor(x1 * Double(w)))))
        let ix2 = max(ix1, min(w - 1, Int(ceil(x2 * Double(w))) - 1))
        let iy1 = max(0, min(h - 1, Int(floor(y1 * Double(h)))))
        let iy2 = max(iy1, min(h - 1, Int(ceil(y2 * Double(h))) - 1))
        var vals: [Float] = []
        vals.reserveCapacity((ix2 - ix1 + 1) * (iy2 - iy1 + 1))
        for y in iy1...iy2 {
            let rowOff = y * w
            for x in ix1...ix2 {
                let v = grid[rowOff + x]
                if v.isFinite {
                    vals.append(v)
                }
            }
        }
        guard !vals.isEmpty else { return 0 }
        vals.sort()
        let idx = max(0, min(vals.count - 1, Int(floor(q * Double(vals.count - 1)))))
        return Double(vals[idx])
    }
}

/// Lightweight 48x36 visual motion & close flat wall/door backup metrics computed locally at ~5 Hz (<0.3 ms).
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
    let hasDepthModel: Bool
    let loadMs: Int
    let warmupMs: Int
    let yoloFps: Double
    let avgInferenceMs: Double
    let worstInferenceMs: Double
    let depthAvgInferMs: Double
    let droppedFrames: Int
    /// Compact top-5 raw YOLO detections summary for full diagnostic visibility
    let rawTopDetectionsSummary: String
}

/// Layer 2 ("Vakten"): 100% offline Dual-Core CoreML Vision Engine on Apple Neural Engine:
/// - 5 of every 6 frames (~25 FPS, ~10.4 ms): YOLO11s (COCO-80, 416px, FP16, raw nms=False).
/// - 1 of every 6 frames (~5 Hz, ~30 ms, auto-throttled to ~3 Hz if thermalState >= .serious):
///   Apple DepthAnythingV2SmallF16 (518x392 -> 64x48 validP95-normalized 3D depth map) for walls,
///   closed doors, dressers, counters, stairs up/down, and 3D floor-rug false-positive rejection!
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
        let specificity: Int
    }

    private struct LoadedYoloModel {
        let mlModel: MLModel
        let inputName: String
        let outputName: String
        let classNames: [String]
        let classProfiles: [ClassProfile?]
        let relevantIndices: [Int]
    }

    private struct LoadedDepthModel {
        let mlModel: MLModel
        let inputName: String
        let outputName: String
        let inputWidth: Int
        let inputHeight: Int
    }

    private struct RawDetection {
        let rawName: String
        let profile: ClassProfile
        let confidence: Float
        let box: CGRect // Vision bottom-left upright portrait [0..1, 0..1]
    }

    private struct TrackState {
        let id: Int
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
    private static let yoloInputSize: Int = 416
    private static let defaultDepthWidth: Int = 518
    private static let defaultDepthHeight: Int = 392
    private static let depthGridW: Int = 64
    private static let depthGridH: Int = 48
    private static let nmsIouThreshold: CGFloat = 0.45
    private static let maxDetectionsPerFrame: Int = 16

    /// Standard YOLO neutral gray letterbox padding (114/255).
    private static let letterboxGray = CIImage(color: CIColor(red: 114.0 / 255.0, green: 114.0 / 255.0, blue: 114.0 / 255.0, alpha: 1.0))
        .cropped(to: CGRect(x: 0, y: 0, width: 416, height: 416))
    private static let deviceRgbSpace = CGColorSpaceCreateDeviceRGB()

    // Lightweight 48x36 grayscale barrier/motion + 64x48 stair-tread luma buffers
    private static let gridW = 48
    private static let gridH = 36
    private var prevLumaGrid: [UInt8]?
    private var barrierRgbaScratch = [UInt8](repeating: 0, count: 48 * 36 * 4)
    private var depthLumaRgbaScratch = [UInt8](repeating: 0, count: 64 * 48 * 4)
    private var frameCounter = 0

    private let inferenceQueue = DispatchQueue(label: "se.ledsagare.yolo.coreml", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let busyLock = NSLock()
    private var isInferring = false
    private var droppedFramesCount = 0

    private var yoloModel: LoadedYoloModel?
    private var depthModel: LoadedDepthModel?
    private var loggedYoloTensor = false
    private var loggedDepthTensor = false
    private var letterboxBuffer: CVPixelBuffer?
    private var depthInputBuffer: CVPixelBuffer?
    private var modelName = "ej laddad"
    private var loadMs = 0
    private var warmupMs = 0

    private var tracks: [TrackState] = []
    private var nextTrackId = 1
    private var inferCountWindow = 0
    private var inferSumMsWindow = 0.0
    private var inferWorstMsWindow = 0.0
    private var depthInferEmaMs = 0.0
    private var lastStatsTime = CACurrentMediaTime()

    private var currentYoloFps = 0.0
    private var currentAvgInferMs = 0.0
    private var currentWorstInferMs = 0.0
    private var latestRawTopSummary = "inga"

    var onDetections: (([YoloObstacle], VisualFrameMetrics?, DepthFrameMetrics?, YoloPerformanceStats) -> Void)?
    var onDiagnostic: ((String, String) -> Void)?

    /// Loads compiled CoreML YOLO11s-416 + Apple DepthAnythingV2SmallF16 and warms up Apple Neural Engine.
    func loadModelAsync(completion: @escaping (Result<YoloPerformanceStats, Error>) -> Void) {
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            if self.yoloModel != nil {
                completion(.success(self.snapshotStats()))
                return
            }

            let tLoadStart = CACurrentMediaTime()
            var loadNotes: [String] = []

            if let loadedYolo = self.loadYoloModel() {
                self.yoloModel = loadedYolo
                loadNotes.append("yolo11s:\(loadedYolo.relevantIndices.count)/\(loadedYolo.classNames.count)")
            }

            if let loadedDepth = self.loadDepthModel() {
                self.depthModel = loadedDepth
                loadNotes.append("depthV2:\(loadedDepth.inputWidth)x\(loadedDepth.inputHeight)")
            } else {
                loadNotes.append("depthV2:missing")
            }

            guard self.yoloModel != nil else {
                let err = NSError(
                    domain: "se.ledsagare.yolo",
                    code: 404,
                    userInfo: [NSLocalizedDescriptionKey: "CoreML YOLO11s saknas i app-paketet."]
                )
                self.onDiagnostic?("yolo_missing", "yolo11s_mlmodelc_not_found")
                completion(.failure(err))
                return
            }

            self.modelName = self.depthModel != nil ? "yolo11s-416+depthV2" : "yolo11s-416"
            self.loadMs = Int(((CACurrentMediaTime() - tLoadStart) * 1000.0).rounded())

            self.ensureLetterboxBuffer()
            if let dm = self.depthModel {
                self.ensureDepthInputBuffer(width: dm.inputWidth, height: dm.inputHeight)
            }

            let tWarm = CACurrentMediaTime()
            if let ym = self.yoloModel { self.runYoloWarmup(model: ym) }
            if let dm = self.depthModel { self.runDepthWarmup(model: dm) }
            self.warmupMs = Int(((CACurrentMediaTime() - tWarm) * 1000.0).rounded())

            self.lastStatsTime = CACurrentMediaTime()
            let detail = "\(self.modelName) \(loadNotes.joined(separator: " ")) load=\(self.loadMs)ms warm=\(self.warmupMs)ms"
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
            self?.loggedYoloTensor = false
            self?.loggedDepthTensor = false
            self?.inferCountWindow = 0
            self?.inferSumMsWindow = 0
            self?.inferWorstMsWindow = 0
            self?.depthInferEmaMs = 0
            self?.latestRawTopSummary = "inga"
            self?.lastStatsTime = CACurrentMediaTime()
        }
    }

    /// Clears transient optical-expansion YOLO tracks immediately after a 90°/180° turn
    /// so smeared pan boxes from the old direction cannot carry into the new direction.
    func clearTracksOnTurn() {
        inferenceQueue.async { [weak self] in
            self?.tracks.removeAll(keepingCapacity: true)
        }
    }

    /// Processes a live camera frame on the CoreML queue:
    /// - 5 of every 6 frames: fast YOLO11s-416 (~10.4 ms) -> 25 FPS object tracking
    /// - 1 of every 6 frames (or 1 of 10 if thermalState >= .serious): Apple DepthAnythingV2SmallF16 (~30 ms) -> 3–5 Hz 3D depth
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

            guard let yModel = self.yoloModel else { return }

            // 1. Rotate raw landscape-right back camera frame upright (.right) and normalize origin to (0, 0)
            let rawOriented = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let extent = rawOriented.extent
            guard extent.width > 0, extent.height > 0 else { return }
            let upright = (extent.origin.x != 0 || extent.origin.y != 0)
                ? rawOriented.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
                : rawOriented

            self.frameCounter += 1
            let thermal = ProcessInfo.processInfo.thermalState
            let depthStride = (thermal == .serious || thermal == .critical) ? 10 : 6
            let runDepthThisFrame = (self.depthModel != nil) && (self.frameCounter % depthStride == 0)

            if runDepthThisFrame, let dModel = self.depthModel {
                let t0 = CACurrentMediaTime()
                let depthMetrics = self.runDepthInference(
                    model: dModel,
                    upright: upright,
                    srcW: extent.width,
                    srcH: extent.height,
                    timestamp: timestamp
                )
                let dMs = (CACurrentMediaTime() - t0) * 1000.0
                self.depthInferEmaMs = self.depthInferEmaMs > 0 ? (0.35 * dMs + 0.65 * self.depthInferEmaMs) : dMs
                self.updatePerfWindow(inferMs: dMs)

                let visualMetrics = self.computeVisualFrameMetrics(
                    upright: upright,
                    srcW: extent.width,
                    srcH: extent.height,
                    timestamp: timestamp
                )

                // Carry active confirmed YOLO tracks smoothly during the 30 ms depth frame
                let carriedObstacles = self.emitConfirmedTracks(timestamp: timestamp, maxAgeSec: 0.28)
                self.onDetections?(carriedObstacles, visualMetrics, depthMetrics, self.snapshotStats())
                return
            }

            // Standard YOLO11s-416 frame (5 of 6 frames -> ~25 FPS!)
            self.ensureLetterboxBuffer()
            guard let targetBuf = self.letterboxBuffer else { return }

            let t0 = CACurrentMediaTime()

            // Exact aspect-preserving #727272 gray letterbox into 416x416
            let canvasDim = CGFloat(Self.yoloInputSize)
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

            let padXNorm = Double(padX / canvasDim)
            let padYNorm = Double(padY / canvasDim)
            let drawWNorm = max(0.05, Double(drawW / canvasDim))
            let drawHNorm = max(0.05, Double(drawH / canvasDim))

            let rawDetections = self.predictAndDecodeYolo(
                model: yModel,
                pixelBuffer: targetBuf,
                padXNorm: padXNorm,
                padYNorm: padYNorm,
                drawWNorm: drawWNorm,
                drawHNorm: drawHNorm
            )

            let inferMs = (CACurrentMediaTime() - t0) * 1000.0
            self.updatePerfWindow(inferMs: inferMs)

            // Update raw top-5 detection summary for full telemetry visibility
            if rawDetections.isEmpty {
                self.latestRawTopSummary = "inga"
            } else {
                self.latestRawTopSummary = rawDetections.prefix(5).map { det in
                    let dist = Self.estimateDistanceMeters(box: det.box, profile: det.profile)
                    return String(format: "%@(%.2f,%.1fm)", det.profile.labelSv, det.confidence, dist)
                }.joined(separator: ",")
            }

            let obstacles = self.updateAndEmitTracks(detections: rawDetections, timestamp: timestamp)

            // If depth model is missing, still compute lightweight visual motion/barrier every 6th frame
            let visualMetrics: VisualFrameMetrics? = (self.depthModel == nil && self.frameCounter % 6 == 0)
                ? self.computeVisualFrameMetrics(upright: upright, srcW: extent.width, srcH: extent.height, timestamp: timestamp)
                : nil

            self.onDetections?(obstacles, visualMetrics, nil, self.snapshotStats())
        }
    }

    // MARK: - Model Loading

    private func loadYoloModel() -> LoadedYoloModel? {
        guard let modelUrl = Bundle.main.url(forResource: "yolo11s", withExtension: "mlmodelc") else {
            return nil
        }
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let mlModel = try MLModel(contentsOf: modelUrl, configuration: config)

            let inputName = mlModel.modelDescription.inputDescriptionsByName.keys.first ?? "image"
            let outputName = mlModel.modelDescription.outputDescriptionsByName.keys.first ?? "var_0"

            var classNames = Self.defaultCoco80Classes
            if let jsonUrl = Bundle.main.url(forResource: "yolo11s_classes", withExtension: "json"),
               let data = try? Data(contentsOf: jsonUrl),
               let parsed = try? JSONDecoder().decode([String].self, from: data),
               !parsed.isEmpty {
                classNames = parsed
            }

            var profiles: [ClassProfile?] = []
            profiles.reserveCapacity(classNames.count)
            var relevant: [Int] = []
            for (idx, rawName) in classNames.enumerated() {
                let prof = Self.profileFor(className: rawName)
                profiles.append(prof)
                if prof != nil {
                    relevant.append(idx)
                }
            }

            return LoadedYoloModel(
                mlModel: mlModel,
                inputName: inputName,
                outputName: outputName,
                classNames: classNames,
                classProfiles: profiles,
                relevantIndices: relevant
            )
        } catch {
            onDiagnostic?("yolo_load_err", "yolo11s: \(error.localizedDescription)")
            return nil
        }
    }

    private func loadDepthModel() -> LoadedDepthModel? {
        guard let modelUrl = Bundle.main.url(forResource: "DepthAnythingV2SmallF16", withExtension: "mlmodelc") else {
            onDiagnostic?("depth_missing", "DepthAnythingV2SmallF16_mlmodelc_not_found")
            return nil
        }
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let mlModel = try MLModel(contentsOf: modelUrl, configuration: config)

            let inputName = mlModel.modelDescription.inputDescriptionsByName.keys.first ?? "image"
            let outputName = mlModel.modelDescription.outputDescriptionsByName.keys.first ?? "depth"
            let imgConstraint = mlModel.modelDescription.inputDescriptionsByName[inputName]?.imageConstraint
            let inW = imgConstraint?.pixelsWide ?? Self.defaultDepthWidth
            let inH = imgConstraint?.pixelsHigh ?? Self.defaultDepthHeight

            return LoadedDepthModel(
                mlModel: mlModel,
                inputName: inputName,
                outputName: outputName,
                inputWidth: inW > 0 ? inW : Self.defaultDepthWidth,
                inputHeight: inH > 0 ? inH : Self.defaultDepthHeight
            )
        } catch {
            onDiagnostic?("depth_load_err", "depthV2: \(error.localizedDescription)")
            return nil
        }
    }

    // MARK: - Apple DepthAnythingV2SmallF16 3D Depth Inference & Geometry

    private func runDepthInference(
        model: LoadedDepthModel,
        upright: CIImage,
        srcW: CGFloat,
        srcH: CGFloat,
        timestamp: Double
    ) -> DepthFrameMetrics? {
        ensureDepthInputBuffer(width: model.inputWidth, height: model.inputHeight)
        guard let inBuf = depthInputBuffer else { return nil }

        let t0 = CACurrentMediaTime()

        // Render upright portrait stretched into DepthAnythingV2's 518x392 RGB input buffer (matching Apple CoreML example)
        let sx = CGFloat(model.inputWidth) / srcW
        let sy = CGFloat(model.inputHeight) / srcH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        ciContext.render(
            scaled,
            to: inBuf,
            bounds: CGRect(x: 0, y: 0, width: model.inputWidth, height: model.inputHeight),
            colorSpace: Self.deviceRgbSpace
        )

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            model.inputName: MLFeatureValue(pixelBuffer: inBuf)
        ]) else { return nil }

        guard let outFeatures = try? model.mlModel.prediction(from: provider),
              let outFeature = outFeatures.featureValue(for: model.outputName)
        else { return nil }

        // Extract 64x48 raw positive disparity grid from either CVPixelBuffer (expected Grayscale Float16) or MLMultiArray
        let gw = Self.depthGridW
        let gh = Self.depthGridH
        var rawGrid = [Float](repeating: 0, count: gw * gh)
        var fmtDesc = "unknown"

        if let depthBuf = outFeature.imageBufferValue {
            fmtDesc = Self.extractDepthGrid(from: depthBuf, into: &rawGrid, gw: gw, gh: gh)
        } else if let multiArr = outFeature.multiArrayValue {
            fmtDesc = Self.extractDepthGrid(from: multiArr, into: &rawGrid, gw: gw, gh: gh)
        } else {
            return nil
        }

        // Scale-invariant validP95 normalization (excludes bottom 18% shirt/hand/corners so foreground spikes
        // NEVER crush the scene scale — verified in offline simulator!)
        let validBottomY = Int(floor(0.82 * Double(gh)))
        let validTopY = Int(floor(0.04 * Double(gh)))
        var validVals: [Float] = []
        validVals.reserveCapacity(gw * gh)
        for y in validTopY..<validBottomY {
            let rowOff = y * gw
            for x in 0..<gw {
                let v = rawGrid[rowOff + x]
                if v.isFinite {
                    validVals.append(max(0, v))
                }
            }
        }
        guard !validVals.isEmpty else { return nil }
        validVals.sort()
        let rawP95 = max(1e-4, validVals[Int(floor(0.95 * Double(validVals.count - 1)))])

        var normGrid = [Float](repeating: 0, count: gw * gh)
        for i in 0..<(gw * gh) {
            normGrid[i] = min(1.5, max(0, rawGrid[i]) / rawP95)
        }

        let p05 = Double(min(1.5, validVals[Int(floor(0.05 * Double(validVals.count - 1)))] / rawP95))
        let p50 = Double(min(1.5, validVals[Int(floor(0.50 * Double(validVals.count - 1)))] / rawP95))
        let p95 = 1.0
        let span = max(0.05, p95 - p05)

        let torso25 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.38, y1: 0.32, x2: 0.62, y2: 0.62, q: 0.25)
        let torso50 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.36, y1: 0.30, x2: 0.64, y2: 0.64, q: 0.50)
        let torso80 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.36, y1: 0.30, x2: 0.64, y2: 0.64, q: 0.80)
        let lowMid80 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.34, y1: 0.46, x2: 0.66, y2: 0.72, q: 0.80)
        let floorNear50 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.68, x2: 0.70, y2: 0.82, q: 0.50)
        let left50 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.06, y1: 0.24, x2: 0.30, y2: 0.70, q: 0.50)
        let right50 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.70, y1: 0.24, x2: 0.94, y2: 0.70, q: 0.50)

        let freeSide = left50 < right50 * 0.86 ? "left" : (right50 < left50 * 0.86 ? "right" : "unknown")
        let torsoNorm = max(0.0, min(1.0, (torso80 - p05) / span))
        let floorDenom = max(0.05, floorNear50)
        let torsoToFloorRatio = torso50 / floorDenom
        let lowMidToFloorRatio = lowMid80 / floorDenom

        let s0 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.73, x2: 0.70, y2: 0.82, q: 0.50)
        let s1 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.64, x2: 0.70, y2: 0.73, q: 0.50)
        let s2 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.55, x2: 0.70, y2: 0.64, q: 0.50)
        let s3 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.46, x2: 0.70, y2: 0.55, q: 0.50)
        let s4 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.37, x2: 0.70, y2: 0.46, q: 0.50)
        let s5 = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: 0.30, y1: 0.28, x2: 0.70, y2: 0.37, q: 0.50)
        let strips = [s0, s1, s2, s3, s4, s5]

        // Render 64x48 luma grid for center-corridor [0.30..0.70] horizontal step tread analysis
        let (hvEdgeRatio, stepRowPeaks, meanRowLuma) = computeStairTreadEdges(upright: upright, srcW: srcW, srcH: srcH)

        // Exact simulator-verified stairwell drop-off & rising-step geometry
        let midValley = min(s1, min(s2, s3))
        let upperBounce = max(s4, s5)
        let hasStairwellUValley = s0 >= 0.25
            && midValley <= s0 * 0.72
            && upperBounce >= midValley * 1.32
            && torso50 >= floorNear50 * 0.72
            && stepRowPeaks >= 4
            && (hvEdgeRatio >= 1.55 || (stepRowPeaks >= 6 && hvEdgeRatio >= 1.05))
        let hasApproachStairwellTrough = s0 >= 0.45
            && stepRowPeaks >= 4
            && ((s3 <= s0 * 0.40 && s4 <= s0 * 0.32 && s5 >= s4 * 1.18 && hvEdgeRatio >= 1.65)
                || (s3 <= s0 * 0.30 && s4 <= s0 * 0.20 && hvEdgeRatio >= 1.70))
        let hasNearFootCliffDrop = s0 >= 0.55
            && s1 >= s0 * 0.58
            && s2 <= s1 * 0.50
            && s3 <= s1 * 0.38
            && hvEdgeRatio >= 1.70
            && stepRowPeaks >= 4
        let hasDropOffTrough = hasStairwellUValley || hasApproachStairwellTrough || hasNearFootCliffDrop

        let upHvMin = meanRowLuma < 75.0 ? 2.05 : 2.55
        let hasRisingStepWall = !hasDropOffTrough
            && s0 >= 0.45
            && s0 > s3 * 1.30
            && s5 >= s0 * 0.34
            && torsoNorm >= 0.26
            && torsoToFloorRatio >= 0.38
            && torsoToFloorRatio <= 0.72
            && hvEdgeRatio >= upHvMin
            && stepRowPeaks >= 4

        let inferMs = (CACurrentMediaTime() - t0) * 1000.0

        if !loggedDepthTensor {
            loggedDepthTensor = true
            let detail = String(
                format: "fmt=%@ rawP95=%.3f t2f=%.2f lm2f=%.2f hv=%.2f peaks=%d ms=%.1f",
                fmtDesc, rawP95, torsoToFloorRatio, lowMidToFloorRatio, hvEdgeRatio, stepRowPeaks, inferMs
            )
            onDiagnostic?("depth_ready", detail)
        }

        return DepthFrameMetrics(
            p05: p05,
            p50: p50,
            p95: p95,
            torso25: torso25,
            torso50: torso50,
            torso80: torso80,
            torsoNorm: torsoNorm,
            lowMid80: lowMid80,
            floorNear50: floorNear50,
            torsoToFloorRatio: torsoToFloorRatio,
            lowMidToFloorRatio: lowMidToFloorRatio,
            left50: left50,
            right50: right50,
            freeSide: freeSide,
            strips: strips,
            hvEdgeRatio: hvEdgeRatio,
            stepRowPeaks: stepRowPeaks,
            hasDropOffTrough: hasDropOffTrough,
            hasRisingStepWall: hasRisingStepWall,
            depthInferMs: inferMs,
            timestamp: timestamp,
            gridW: gw,
            gridH: gh,
            normalizedGrid: normGrid
        )
    }

    private static func extractDepthGrid(from depthBuf: CVPixelBuffer, into outGrid: inout [Float], gw: Int, gh: Int) -> String {
        CVPixelBufferLockBaseAddress(depthBuf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthBuf, .readOnly) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(depthBuf) else { return "null_ptr" }
        let srcW = CVPixelBufferGetWidth(depthBuf)
        let srcH = CVPixelBufferGetHeight(depthBuf)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthBuf)
        let pixelFmt = CVPixelBufferGetPixelFormatType(depthBuf)
        guard srcW > 0, srcH > 0 else { return "empty_buf" }

        switch pixelFmt {
        case kCVPixelFormatType_OneComponent16Half:
            for gy in 0..<gh {
                let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                let rowPtr = baseAddr.advanced(by: sy * bytesPerRow)
                #if arch(arm64)
                let f16Row = rowPtr.assumingMemoryBound(to: Float16.self)
                for gx in 0..<gw {
                    let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                    outGrid[gy * gw + gx] = Float(f16Row[sx])
                }
                #else
                let u16Row = rowPtr.assumingMemoryBound(to: UInt16.self)
                for gx in 0..<gw {
                    let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                    outGrid[gy * gw + gx] = Self.halfBitsToFloat(u16Row[sx])
                }
                #endif
            }
            return "L00h_\(srcW)x\(srcH)"

        case kCVPixelFormatType_OneComponent32Float:
            for gy in 0..<gh {
                let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                let f32Row = baseAddr.advanced(by: sy * bytesPerRow).assumingMemoryBound(to: Float.self)
                for gx in 0..<gw {
                    let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                    outGrid[gy * gw + gx] = f32Row[sx]
                }
            }
            return "L00f_\(srcW)x\(srcH)"

        case kCVPixelFormatType_OneComponent8:
            for gy in 0..<gh {
                let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                let u8Row = baseAddr.advanced(by: sy * bytesPerRow).assumingMemoryBound(to: UInt8.self)
                for gx in 0..<gw {
                    let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                    outGrid[gy * gw + gx] = Float(u8Row[sx]) / 255.0
                }
            }
            return "L008_\(srcW)x\(srcH)"

        default:
            // Fallback for 16-bit unsigned grayscale or unknown 2-byte formats
            if bytesPerRow >= srcW * 2 {
                for gy in 0..<gh {
                    let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                    let u16Row = baseAddr.advanced(by: sy * bytesPerRow).assumingMemoryBound(to: UInt16.self)
                    for gx in 0..<gw {
                        let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                        outGrid[gy * gw + gx] = Self.halfBitsToFloat(u16Row[sx])
                    }
                }
            }
            return "fmt\(pixelFmt)_\(srcW)x\(srcH)"
        }
    }

    private static func extractDepthGrid(from multiArray: MLMultiArray, into outGrid: inout [Float], gw: Int, gh: Int) -> String {
        let shape = multiArray.shape.map { $0.intValue }
        let strides = multiArray.strides.map { $0.intValue }
        guard shape.count >= 2 else { return "ma_invalid" }
        let srcH = shape[shape.count - 2]
        let srcW = shape[shape.count - 1]
        let rowStride = strides[strides.count - 2]
        let colStride = strides[strides.count - 1]
        guard srcH > 0, srcW > 0 else { return "ma_empty" }
        let maxIdx = (srcH - 1) * rowStride + (srcW - 1) * colStride

        multiArray.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress else { return }
            switch multiArray.dataType {
            case .float16:
                guard (maxIdx + 1) * MemoryLayout<UInt16>.stride <= rawBuf.count else { return }
                #if arch(arm64)
                let ptr = basePtr.assumingMemoryBound(to: Float16.self)
                for gy in 0..<gh {
                    let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                    for gx in 0..<gw {
                        let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                        outGrid[gy * gw + gx] = Float(ptr[sy * rowStride + sx * colStride])
                    }
                }
                #else
                let ptr = basePtr.assumingMemoryBound(to: UInt16.self)
                for gy in 0..<gh {
                    let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                    for gx in 0..<gw {
                        let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                        outGrid[gy * gw + gx] = Self.halfBitsToFloat(ptr[sy * rowStride + sx * colStride])
                    }
                }
                #endif
            case .float32:
                guard (maxIdx + 1) * MemoryLayout<Float>.stride <= rawBuf.count else { return }
                let ptr = basePtr.assumingMemoryBound(to: Float.self)
                for gy in 0..<gh {
                    let sy = min(srcH - 1, Int((Double(gy) + 0.5) * Double(srcH) / Double(gh)))
                    for gx in 0..<gw {
                        let sx = min(srcW - 1, Int((Double(gx) + 0.5) * Double(srcW) / Double(gw)))
                        outGrid[gy * gw + gx] = ptr[sy * rowStride + sx * colStride]
                    }
                }
            default:
                break
            }
        }
        return "ma_\(shape)"
    }

    /// Computes horizontal vs vertical edge dominance and repeated horizontal step-tread peaks in center corridor [0.30..0.70, 0.46..0.88].
    private func computeStairTreadEdges(upright: CIImage, srcW: CGFloat, srcH: CGFloat) -> (Double, Int, Double) {
        let gw = Self.depthGridW
        let gh = Self.depthGridH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: CGFloat(gw) / srcW, y: CGFloat(gh) / srcH))
        depthLumaRgbaScratch.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            ciContext.render(
                scaled,
                toBitmap: base,
                rowBytes: gw * 4,
                bounds: CGRect(x: 0, y: 0, width: gw, height: gh),
                format: .RGBA8,
                colorSpace: Self.deviceRgbSpace
            )
        }

        let ex1 = max(1, Int(floor(0.30 * Double(gw))))
        let ex2 = min(gw - 2, Int(ceil(0.70 * Double(gw))))
        let ey1 = max(1, Int(floor(0.46 * Double(gh))))
        let ey2 = min(gh - 2, Int(ceil(0.88 * Double(gh))))

        func luma(_ y: Int, _ x: Int) -> Double {
            // CIContext.render(_:toBitmap:) writes bottom-up (row 0 = bottom/floor, row gh-1 = top/ceiling).
            // Invert y so y=0 is ceiling and y=gh-1 is floor, matching normGrid & simulator coordinates!
            let bitmapRow = (gh - 1) - y
            let p = (bitmapRow * gw + x) * 4
            return 0.299 * Double(depthLumaRgbaScratch[p])
                + 0.587 * Double(depthLumaRgbaScratch[p + 1])
                + 0.114 * Double(depthLumaRgbaScratch[p + 2])
        }

        var hEdge = 0.0
        var vEdge = 0.0
        var rowMeans: [Double] = []
        rowMeans.reserveCapacity(max(0, ey2 - ey1))

        for y in ey1..<ey2 {
            var rowSum = 0.0
            var rowCnt = 0
            for x in ex1..<ex2 {
                let lUp = luma(y - 1, x)
                let lCur = luma(y, x)
                let lDn = luma(y + 1, x)
                let lLt = luma(y, x - 1)
                let lRt = luma(y, x + 1)
                hEdge += abs(lDn - lUp)
                vEdge += abs(lRt - lLt)
                rowSum += lCur
                rowCnt += 1
            }
            rowMeans.append(rowCnt > 0 ? rowSum / Double(rowCnt) : 0.0)
        }

        let hvRatio = (hEdge / max(1.0, vEdge) * 100.0).rounded() / 100.0
        let meanRowLuma = rowMeans.isEmpty ? 90.0 : (rowMeans.reduce(0.0, +) / Double(rowMeans.count))
        let minPeakGrad = max(4.5, min(11.0, meanRowLuma * 0.12))

        var stepRowPeaks = 0
        var lastPeakIdx = -10
        if rowMeans.count >= 3 {
            for k in 1..<(rowMeans.count - 1) {
                let grad = abs(rowMeans[k + 1] - rowMeans[k - 1])
                if grad >= minPeakGrad && (k - lastPeakIdx) >= 2 {
                    let prevGrad = k >= 2 ? abs(rowMeans[k] - rowMeans[k - 2]) : 0.0
                    let nextGrad = (k + 2) < rowMeans.count ? abs(rowMeans[k + 2] - rowMeans[k]) : 0.0
                    if grad >= prevGrad && grad >= nextGrad {
                        stepRowPeaks += 1
                        lastPeakIdx = k
                    }
                }
            }
        }
        return (hvRatio, stepRowPeaks, meanRowLuma)
    }

    // MARK: - Direct CoreML YOLO11s Raw Decoding (nms=False)

    private func predictAndDecodeYolo(
        model: LoadedYoloModel,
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

        if !loggedYoloTensor {
            loggedYoloTensor = true
            onDiagnostic?("yolo_tensor", "c shape=\(shape) dt=\(multiArray.dataType.rawValue) rel=\(model.relevantIndices.count)")
        }

        let maxClassIdx = model.relevantIndices.filter { $0 < maxClassCount }.max() ?? 0
        let maxNeededElement = (4 + maxClassIdx) * channelStride + (numAnchors - 1) * anchorStride
        let invInput = 1.0 / Double(Self.yoloInputSize)
        var candidates: [RawDetection] = []
        candidates.reserveCapacity(32)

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

                let isPixelSpace = (rawCx > 2.0 || rawCy > 2.0 || rawW > 2.0 || rawH > 2.0)
                let cx = isPixelSpace ? rawCx * invInput : rawCx
                let cy = isPixelSpace ? rawCy * invInput : rawCy
                let w = isPixelSpace ? rawW * invInput : rawW
                let h = isPixelSpace ? rawH * invInput : rawH
                guard w > 0.01, h > 0.01 else { continue }

                let x1 = max(0.0, min(1.0, ((cx - w * 0.5) - padXNorm) / drawWNorm))
                let x2 = max(0.0, min(1.0, ((cx + w * 0.5) - padXNorm) / drawWNorm))
                let yTop = max(0.0, min(1.0, ((cy - h * 0.5) - padYNorm) / drawHNorm))
                let yBot = max(0.0, min(1.0, ((cy + h * 0.5) - padYNorm) / drawHNorm))

                let bw = x2 - x1
                let bh = yBot - yTop
                guard bw >= 0.035, bh >= 0.05 else { continue }

                // Convert top-down (0=ceiling, 1=floor) to Vision bottom-left (0=floor, 1=ceiling)
                let y1 = 1.0 - yBot
                let y2 = 1.0 - yTop

                if !profile.isMovingActor && y1 > 0.66 {
                    continue
                }

                let box = CGRect(x: x1, y: y1, width: bw, height: bh)

                // Anti-ghost filter for "person": reject own outstretched arm/hand/sleeve along bottom or side edges
                if profile.canonicalKey == "person" {
                    let area = bw * bh
                    let aspectHOverW = bh / max(0.01, bw)
                    let looksLikeOwnLapOrBottomArm = y1 <= 0.08 && y2 <= 0.68 && aspectHOverW < 1.25
                    let looksLikeOutstretchedEdgeArm = y2 <= 0.80
                        && (x2 >= 0.92 || x1 <= 0.08)
                        && aspectHOverW < 1.35
                        && bw >= 0.24
                        && bestScore < 0.84
                    let looksLikeLowerCenterReachingHand = y1 <= 0.14
                        && y2 <= 0.62
                        && area < 0.32
                        && aspectHOverW < 1.20
                        && bestScore < 0.78
                    let looksLikeFullFrameShadow = area > 0.82 && bestScore < 0.86
                    if looksLikeOwnLapOrBottomArm
                        || looksLikeOutstretchedEdgeArm
                        || looksLikeLowerCenterReachingHand
                        || looksLikeFullFrameShadow {
                        continue
                    }
                }

                candidates.append(
                    RawDetection(
                        rawName: model.classNames[bestClassIdx].lowercased(),
                        profile: profile,
                        confidence: min(1.0, max(0.0, bestScore)),
                        box: box
                    )
                )
            }
        }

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

    // MARK: - Tracking

    private func updateAndEmitTracks(detections: [RawDetection], timestamp: Double) -> [YoloObstacle] {
        tracks.removeAll { timestamp - $0.lastSeenTime > 1.0 }
        var matchedTrackIndices = Set<Int>()

        for det in detections {
            let box = det.box
            let rawDist = Self.estimateDistanceMeters(box: box, profile: det.profile)
            let area = Double(box.width * box.height)
            let newScale = max(Double(box.height), sqrt(area))

            var bestTrackIdx: Int?
            var bestScore: CGFloat = 0.25
            for (idx, tr) in tracks.enumerated() where tr.profile.canonicalKey == det.profile.canonicalKey && !matchedTrackIndices.contains(idx) {
                let score = Self.iou(tr.lastBox, box)
                if score > bestScore {
                    bestScore = score
                    bestTrackIdx = idx
                }
            }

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

                if tr.profile.canonicalKey != det.profile.canonicalKey {
                    if det.confidence >= tr.confidence - 0.03 || det.profile.specificity > tr.profile.specificity {
                        tr.profile = det.profile
                        tr.className = det.profile.canonicalKey
                        tr.confidence = det.confidence
                    } else {
                        tr.confidence = max(tr.confidence * 0.92, det.confidence)
                    }
                } else {
                    tr.confidence = 0.40 * tr.confidence + 0.60 * det.confidence
                }

                let instantExp = tr.scale > 0.02
                    ? max(-2.0, min(3.5, (newScale - tr.scale) / (tr.scale * dt)))
                    : 0.0
                let nextFrames = tr.consecutiveFrames + 1
                let rawExp = nextFrames >= 3 ? (0.35 * instantExp + 0.65 * tr.emaExpansionRatePerSec) : 0.0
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
                tracks.append(
                    TrackState(
                        id: id,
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
                )
                matchedTrackIndices.insert(tracks.count - 1)
            }
        }

        return emitConfirmedTracks(timestamp: timestamp, maxAgeSec: 0.08, matchedOnly: matchedTrackIndices)
    }

    private func emitConfirmedTracks(
        timestamp: Double,
        maxAgeSec: Double,
        matchedOnly: Set<Int>? = nil
    ) -> [YoloObstacle] {
        var output: [YoloObstacle] = []
        output.reserveCapacity(tracks.count)

        for (idx, tr) in tracks.enumerated() {
            guard tr.consecutiveFrames >= 2 else { continue }
            if let matchedOnly {
                guard matchedOnly.contains(idx) else { continue }
            } else {
                guard timestamp - tr.lastSeenTime <= maxAgeSec else { continue }
            }

            let spokenLabel = tr.confidence < tr.profile.minNamedConfidence ? "Hinder" : tr.profile.labelSv
            let totalGrowth = tr.firstArea > 0.001 ? tr.area / tr.firstArea : 1.0

            output.append(
                YoloObstacle(
                    trackId: tr.id,
                    sourceTag: "c",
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

    // MARK: - Simulator-Calibrated Swedish COCO-80 Navigation Catalog

    private static func profileFor(className rawName: String) -> ClassProfile? {
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        switch name {
        case "person":
            return ClassProfile(canonicalKey: "person", labelSv: "Person", nominalHeightM: 1.68, minConfidence: 0.45, minNamedConfidence: 0.48, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "bicycle":
            return ClassProfile(canonicalKey: "bicycle", labelSv: "Cykel", nominalHeightM: 1.05, minConfidence: 0.36, minNamedConfidence: 0.40, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "car":
            return ClassProfile(canonicalKey: "car", labelSv: "Bil", nominalHeightM: 1.48, minConfidence: 0.36, minNamedConfidence: 0.40, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "motorcycle":
            return ClassProfile(canonicalKey: "motorcycle", labelSv: "Motorcykel", nominalHeightM: 1.15, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "bus":
            return ClassProfile(canonicalKey: "bus", labelSv: "Buss", nominalHeightM: 2.85, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "truck":
            return ClassProfile(canonicalKey: "truck", labelSv: "Lastbil", nominalHeightM: 2.55, minConfidence: 0.38, minNamedConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "skateboard":
            return ClassProfile(canonicalKey: "skateboard", labelSv: "Sparkcykel", nominalHeightM: 0.95, minConfidence: 0.40, minNamedConfidence: 0.44, isMovingActor: true, isVehicle: true, isStaticFurniture: false, specificity: 3)
        case "dog":
            return ClassProfile(canonicalKey: "dog", labelSv: "Hund", nominalHeightM: 0.55, minConfidence: 0.40, minNamedConfidence: 0.44, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "cat":
            return ClassProfile(canonicalKey: "cat", labelSv: "Katt", nominalHeightM: 0.30, minConfidence: 0.42, minNamedConfidence: 0.45, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "horse":
            return ClassProfile(canonicalKey: "horse", labelSv: "Häst", nominalHeightM: 1.65, minConfidence: 0.44, minNamedConfidence: 0.48, isMovingActor: true, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "fire hydrant", "parking meter":
            return ClassProfile(canonicalKey: "pole", labelSv: "Stolpe", nominalHeightM: 1.15, minConfidence: 0.35, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "stop sign":
            return ClassProfile(canonicalKey: "sign", labelSv: "Skylt", nominalHeightM: 0.75, minConfidence: 0.36, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)
        case "traffic light":
            return ClassProfile(canonicalKey: "traffic_light", labelSv: "Trafikljus", nominalHeightM: 1.20, minConfidence: 0.40, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: false, specificity: 3)

        // Indoor furniture & appliances (calibrated to catch real chairs/tables/sofas while 3D depth kills flat rug false positives!)
        case "chair":
            return ClassProfile(canonicalKey: "chair", labelSv: "Stol", nominalHeightM: 0.82, minConfidence: 0.28, minNamedConfidence: 0.32, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "dining table":
            return ClassProfile(canonicalKey: "table", labelSv: "Bord", nominalHeightM: 0.74, minConfidence: 0.28, minNamedConfidence: 0.32, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "couch":
            return ClassProfile(canonicalKey: "couch", labelSv: "Soffa", nominalHeightM: 0.85, minConfidence: 0.30, minNamedConfidence: 0.34, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "bench":
            return ClassProfile(canonicalKey: "bench", labelSv: "Bänk", nominalHeightM: 0.78, minConfidence: 0.32, minNamedConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "bed":
            return ClassProfile(canonicalKey: "bed", labelSv: "Säng", nominalHeightM: 0.65, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "potted plant":
            return ClassProfile(canonicalKey: "plant", labelSv: "Krukväxt", nominalHeightM: 0.85, minConfidence: 0.34, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "suitcase":
            return ClassProfile(canonicalKey: "suitcase", labelSv: "Resväska", nominalHeightM: 0.65, minConfidence: 0.34, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "backpack":
            return ClassProfile(canonicalKey: "backpack", labelSv: "Väska", nominalHeightM: 0.48, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "refrigerator":
            return ClassProfile(canonicalKey: "refrigerator", labelSv: "Kylskåp", nominalHeightM: 1.78, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "oven":
            return ClassProfile(canonicalKey: "oven", labelSv: "Spis", nominalHeightM: 0.88, minConfidence: 0.36, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "sink":
            return ClassProfile(canonicalKey: "sink", labelSv: "Handfat", nominalHeightM: 0.55, minConfidence: 0.36, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "microwave":
            return ClassProfile(canonicalKey: "microwave", labelSv: "Mikro", nominalHeightM: 0.35, minConfidence: 0.42, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "toilet":
            return ClassProfile(canonicalKey: "toilet", labelSv: "Toalett", nominalHeightM: 0.75, minConfidence: 0.48, minNamedConfidence: 0.54, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        case "tv":
            return ClassProfile(canonicalKey: "tv", labelSv: "Skärm", nominalHeightM: 0.65, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: true, specificity: 2)
        default:
            return nil
        }
    }

    private static let defaultCoco80Classes: [String] = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
        "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ]

    // MARK: - Helpers, Warmup & Visual Motion Backup

    private func computeVisualFrameMetrics(
        upright: CIImage,
        srcW: CGFloat,
        srcH: CGFloat,
        timestamp: Double
    ) -> VisualFrameMetrics {
        let gw = Self.gridW
        let gh = Self.gridH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: CGFloat(gw) / srcW, y: CGFloat(gh) / srcH))
        barrierRgbaScratch.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            ciContext.render(
                scaled,
                toBitmap: base,
                rowBytes: gw * 4,
                bounds: CGRect(x: 0, y: 0, width: gw, height: gh),
                format: .RGBA8,
                colorSpace: Self.deviceRgbSpace
            )
        }

        let count = gw * gh
        var luma = [UInt8](repeating: 0, count: count)
        var meanSum = 0.0
        for i in 0..<count {
            let p = i * 4
            let yVal = 0.299 * Double(barrierRgbaScratch[p])
                + 0.587 * Double(barrierRgbaScratch[p + 1])
                + 0.114 * Double(barrierRgbaScratch[p + 2])
            luma[i] = UInt8(max(0, min(255, Int(yVal.rounded()))))
            meanSum += yVal
        }

        var motionPct = 0.0
        if let prev = prevLumaGrid, prev.count == count {
            var diffSum = 0.0
            for i in 0..<count {
                diffSum += abs(Double(luma[i]) - Double(prev[i]))
            }
            motionPct = min(100.0, (diffSum / Double(count)) / 255.0 * 100.0)
        }
        prevLumaGrid = luma

        let x1 = Int(Double(gw) * 0.25)
        let x2 = Int(Double(gw) * 0.75)
        let y1 = Int(Double(gh) * 0.16)
        let y2 = Int(Double(gh) * 0.66)

        var cSum = 0.0
        var cSumSq = 0.0
        var cCount = 0
        var edgeSum = 0.0
        var edgeCount = 0

        for y in y1..<y2 {
            let rowOff = y * gw
            for x in x1..<x2 {
                let v = Double(luma[rowOff + x])
                cSum += v
                cSumSq += v * v
                cCount += 1
                if x + 1 < x2 && y + 1 < y2 {
                    let gx = abs(Double(luma[rowOff + x + 1]) - v)
                    let gy = abs(Double(luma[(y + 1) * gw + x]) - v)
                    edgeSum += (gx + gy) * 0.5
                    edgeCount += 1
                }
            }
        }

        let cMean = cCount > 0 ? cSum / Double(cCount) : 0.0
        let cVar = cCount > 0 ? max(0.0, (cSumSq / Double(cCount)) - cMean * cMean) : 0.0
        let cStd = sqrt(cVar)
        let cEdge = edgeCount > 0 ? edgeSum / Double(edgeCount) : 99.0
        let globalMean = meanSum / Double(count)
        let isDarkOrBlocked = globalMean < 18.0 && cStd < 7.0

        return VisualFrameMetrics(
            visualMotionPercent: (motionPct * 10.0).rounded() / 10.0,
            centerEdgeEnergy: (cEdge * 100.0).rounded() / 100.0,
            centerLumaStd: (cStd * 100.0).rounded() / 100.0,
            centerMeanLuma: cMean.rounded(),
            isDarkOrBlocked: isDarkOrBlocked,
            timestamp: timestamp
        )
    }

    private func ensureLetterboxBuffer() {
        guard letterboxBuffer == nil else { return }
        var buf: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        CVPixelBufferCreate(
            kCFAllocatorDefault,
            Self.yoloInputSize,
            Self.yoloInputSize,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &buf
        )
        letterboxBuffer = buf
    }

    private func ensureDepthInputBuffer(width: Int, height: Int) {
        if let existing = depthInputBuffer,
           CVPixelBufferGetWidth(existing) == width,
           CVPixelBufferGetHeight(existing) == height {
            return
        }
        var buf: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &buf
        )
        depthInputBuffer = buf
    }

    private func runYoloWarmup(model: LoadedYoloModel) {
        guard let buf = letterboxBuffer else { return }
        if let provider = try? MLDictionaryFeatureProvider(dictionary: [
            model.inputName: MLFeatureValue(pixelBuffer: buf)
        ]) {
            _ = try? model.mlModel.prediction(from: provider)
        }
    }

    private func runDepthWarmup(model: LoadedDepthModel) {
        guard let buf = depthInputBuffer else { return }
        if let provider = try? MLDictionaryFeatureProvider(dictionary: [
            model.inputName: MLFeatureValue(pixelBuffer: buf)
        ]) {
            _ = try? model.mlModel.prediction(from: provider)
        }
    }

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
            currentAvgInferMs = inferCountWindow > 0 ? inferSumMsWindow / Double(inferCountWindow) : 0
            currentWorstInferMs = inferWorstMsWindow
            inferCountWindow = 0
            inferSumMsWindow = 0
            inferWorstMsWindow = 0
            lastStatsTime = now
        }
    }

    private func snapshotStats() -> YoloPerformanceStats {
        busyLock.lock()
        let drops = droppedFramesCount
        busyLock.unlock()

        return YoloPerformanceStats(
            modelName: modelName,
            isLoaded: yoloModel != nil,
            hasDepthModel: depthModel != nil,
            loadMs: loadMs,
            warmupMs: warmupMs,
            yoloFps: (currentYoloFps * 10).rounded() / 10,
            avgInferenceMs: (currentAvgInferMs * 10).rounded() / 10,
            worstInferenceMs: (currentWorstInferMs * 10).rounded() / 10,
            depthAvgInferMs: (depthInferEmaMs * 10).rounded() / 10,
            droppedFrames: drops,
            rawTopDetectionsSummary: latestRawTopSummary
        )
    }

    private static func estimateDistanceMeters(box: CGRect, profile: ClassProfile) -> Double {
        let bh = Double(box.height)
        let isEdgeClipped = box.minY <= 0.04 || box.maxY >= 0.96
        let effectiveH = isEdgeClipped ? min(1.15, bh * 1.18) : bh
        let rawDist = (profile.nominalHeightM * normalizedVerticalFocal) / max(0.10, effectiveH)
        return max(0.3, min(6.0, rawDist))
    }

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        if inter.isNull || inter.isEmpty { return 0 }
        let interArea = inter.width * inter.height
        let unionArea = (a.width * a.height) + (b.width * b.height) - interArea
        guard unionArea > 0 else { return 0 }
        return interArea / unionArea
    }

    private static func halfBitsToFloat(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits & 0x7C00) >> 10)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e: Int32 = -14
            while (f & 0x0400) == 0 {
                f <<= 1
                e -= 1
            }
            f &= 0x03FF
            let bits32 = sign | (UInt32(e + 127) << 23) | (f << 13)
            return Float(bitPattern: bits32)
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (frac << 13))
        }
        let bits32 = sign | (UInt32(exp - 15 + 127) << 23) | (frac << 13)
        return Float(bitPattern: bits32)
    }
}

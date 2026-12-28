import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import QuartzCore
import Vision

/// Single tracked obstacle produced by Layer 2 (local YOLO CoreML detector).
struct YoloObstacle: Sendable {
    let trackId: Int
    let className: String
    let labelSv: String
    let isMovingClass: Bool
    let isVehicle: Bool
    let isStaticFurniture: Bool
    let confidence: Float
    /// Normalized upright portrait bounding box in Vision coordinates (origin bottom-left: x=0 left..1 right, y=0 floor..1 ceiling).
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

/// Lightweight 48x36 visual motion & close flat wall/door metrics computed locally at ~10 Hz (<0.3 ms).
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

/// Layer 2 ("Vakten"): 100% offline local CoreML YOLO11 object detector running on Apple Neural Engine / GPU.
/// Uses exact aspect-preserving #727272 gray letterbox preprocessing (zero 9:16 squish distortion!),
/// Safari-proven 27-class obstacle catalog, 2-pass cross-class furniture continuity, and optical Tau-margin tracking.
final class YoloCoreMLDetector {
    private struct TrackState {
        let id: Int
        var className: String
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

    private struct ClassProfile {
        let labelSv: String
        /// Approximate real-world height in meters for pinhole camera distance estimation.
        let nominalHeightM: Double
        let minConfidence: Float
        let isMovingActor: Bool
        let isVehicle: Bool
        let isStaticFurniture: Bool
        /// Confidence below which we speak trustworthy "Hinder" instead of risking a wrong indoor appliance/furniture word.
        let minNamedConfidence: Float
    }

    /// Full 27-class navigation obstacle catalog (calibrated to match proven Safari Ledsagare accuracy).
    private static let obstacleCatalog: [String: ClassProfile] = [
        "person": ClassProfile(labelSv: "Person", nominalHeightM: 1.68, minConfidence: 0.56, isMovingActor: true, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.56),
        "bicycle": ClassProfile(labelSv: "Cykel", nominalHeightM: 1.05, minConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, minNamedConfidence: 0.42),
        "car": ClassProfile(labelSv: "Bil", nominalHeightM: 1.48, minConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, minNamedConfidence: 0.42),
        "motorcycle": ClassProfile(labelSv: "Motorcykel", nominalHeightM: 1.15, minConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, minNamedConfidence: 0.42),
        "bus": ClassProfile(labelSv: "Buss", nominalHeightM: 2.85, minConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, minNamedConfidence: 0.42),
        "truck": ClassProfile(labelSv: "Lastbil", nominalHeightM: 2.55, minConfidence: 0.42, isMovingActor: true, isVehicle: true, isStaticFurniture: false, minNamedConfidence: 0.42),
        "skateboard": ClassProfile(labelSv: "Sparkcykel", nominalHeightM: 0.95, minConfidence: 0.44, isMovingActor: true, isVehicle: true, isStaticFurniture: false, minNamedConfidence: 0.44),
        "dog": ClassProfile(labelSv: "Hund", nominalHeightM: 0.55, minConfidence: 0.44, isMovingActor: true, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.44),
        "cat": ClassProfile(labelSv: "Katt", nominalHeightM: 0.30, minConfidence: 0.46, isMovingActor: true, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.46),
        "horse": ClassProfile(labelSv: "Häst", nominalHeightM: 1.65, minConfidence: 0.48, isMovingActor: true, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.48),
        "fire hydrant": ClassProfile(labelSv: "Stolpe", nominalHeightM: 0.75, minConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.38),
        "stop sign": ClassProfile(labelSv: "Skylt", nominalHeightM: 0.75, minConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.40),
        "parking meter": ClassProfile(labelSv: "Stolpe", nominalHeightM: 1.20, minConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.38),
        "bench": ClassProfile(labelSv: "Bänk", nominalHeightM: 0.80, minConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.54),
        "backpack": ClassProfile(labelSv: "Väska", nominalHeightM: 0.48, minConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.40),
        "umbrella": ClassProfile(labelSv: "Paraply", nominalHeightM: 0.90, minConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.42),
        "suitcase": ClassProfile(labelSv: "Resväska", nominalHeightM: 0.65, minConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: false, minNamedConfidence: 0.40),
        "chair": ClassProfile(labelSv: "Stol", nominalHeightM: 0.82, minConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.54),
        "couch": ClassProfile(labelSv: "Soffa", nominalHeightM: 0.85, minConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.48),
        "potted plant": ClassProfile(labelSv: "Kruka", nominalHeightM: 0.75, minConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.64),
        "bed": ClassProfile(labelSv: "Säng", nominalHeightM: 0.62, minConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.56),
        "dining table": ClassProfile(labelSv: "Bord", nominalHeightM: 0.72, minConfidence: 0.36, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.44),
        "toilet": ClassProfile(labelSv: "Toalett", nominalHeightM: 0.75, minConfidence: 0.56, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.66),
        "tv": ClassProfile(labelSv: "Skärm", nominalHeightM: 0.72, minConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.54),
        "oven": ClassProfile(labelSv: "Spis", nominalHeightM: 0.88, minConfidence: 0.45, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.64),
        "sink": ClassProfile(labelSv: "Diskbänk", nominalHeightM: 0.50, minConfidence: 0.38, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.54),
        "refrigerator": ClassProfile(labelSv: "Kylskåp", nominalHeightM: 1.78, minConfidence: 0.56, isMovingActor: false, isVehicle: false, isStaticFurniture: true, minNamedConfidence: 0.68)
    ]

    /// Calibrated wide-angle vertical focal factor for iPhone 13 mini main camera (matches Safari WIDE_FOCAL_FACTOR = 0.68).
    private static let normalizedVerticalFocal: Double = 0.68
    private static let modelInputSize: Int = 384
    /// Standard YOLO11 neutral gray letterbox padding (114/255).
    private static let letterboxGray = CIImage(color: CIColor(red: 114.0 / 255.0, green: 114.0 / 255.0, blue: 114.0 / 255.0, alpha: 1.0))
        .cropped(to: CGRect(x: 0, y: 0, width: 384, height: 384))
    private static let deviceRgbSpace = CGColorSpaceCreateDeviceRGB()

    // Lightweight 48x36 grayscale barrier/motion analyzer state (runs on inferenceQueue every 3rd frame ~10 Hz)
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

    private var vnModel: VNCoreMLModel?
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

    /// Loads compiled CoreML YOLO11 model (tries yolo11s first, falls back to yolo11n) and warms up ANE.
    func loadModelAsync(completion: @escaping (Result<YoloPerformanceStats, Error>) -> Void) {
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            if self.vnModel != nil {
                completion(.success(self.snapshotStats()))
                return
            }

            let tLoadStart = CACurrentMediaTime()
            let candidates: [(name: String, label: String)] = [
                ("yolo11s", "yolo11s-384-fp16"),
                ("yolo11n", "yolo11n-384-fp16")
            ]

            var foundUrl: URL?
            var chosenLabel = "saknas"
            for candidate in candidates {
                if let url = Bundle.main.url(forResource: candidate.name, withExtension: "mlmodelc") {
                    foundUrl = url
                    chosenLabel = candidate.label
                    break
                }
            }

            guard let modelUrl = foundUrl else {
                let err = NSError(
                    domain: "se.ledsagare.yolo",
                    code: 404,
                    userInfo: [NSLocalizedDescriptionKey: "CoreML YOLO-modell (yolo11s.mlmodelc) saknas i app-paketet."]
                )
                self.onDiagnostic?("yolo_missing", "no_mlmodelc_in_bundle")
                completion(.failure(err))
                return
            }

            do {
                let config = MLModelConfiguration()
                config.computeUnits = .all
                let mlModel = try MLModel(contentsOf: modelUrl, configuration: config)
                let visionModel = try VNCoreMLModel(for: mlModel)
                self.vnModel = visionModel
                self.modelName = chosenLabel
                self.loadMs = Int(((CACurrentMediaTime() - tLoadStart) * 1000.0).rounded())

                self.ensureLetterboxBuffer()

                // Warm up Apple Neural Engine graph before walking
                let tWarm = CACurrentMediaTime()
                self.runWarmup(visionModel: visionModel)
                self.warmupMs = Int(((CACurrentMediaTime() - tWarm) * 1000.0).rounded())

                self.lastStatsTime = CACurrentMediaTime()
                self.onDiagnostic?("yolo_ready", "\(chosenLabel) lb=384-gray load=\(self.loadMs)ms warm=\(self.warmupMs)ms")
                completion(.success(self.snapshotStats()))
            } catch {
                self.onDiagnostic?("yolo_load_err", error.localizedDescription)
                completion(.failure(error))
            }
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
            self?.inferCountWindow = 0
            self?.inferSumMsWindow = 0
            self?.inferWorstMsWindow = 0
            self?.lastStatsTime = CACurrentMediaTime()
        }
    }

    /// Processes a live camera frame on the CoreML queue with exact aspect-preserving #727272 letterbox.
    /// Immediately drops the frame if an inference is already in flight (zero queueing latency).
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

            guard let visionModel = self.vnModel else { return }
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

            // 2. Exact aspect-preserving #727272 gray letterbox into 384x384 (zero distortion!)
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

            // 3. Run CoreML YOLO11s on the exact 384x384 letterboxed upright buffer (orientation: .up, 1:1 scaleFill)
            let request = VNCoreMLRequest(model: visionModel)
            request.imageCropAndScaleOption = .scaleFill
            let handler = VNImageRequestHandler(cvPixelBuffer: targetBuf, orientation: .up, options: [:])
            do {
                try handler.perform([request])
            } catch {
                return
            }

            let inferMs = (CACurrentMediaTime() - t0) * 1000.0
            self.updatePerfWindow(inferMs: inferMs)

            // 4. Un-map bounding boxes from 384x384 letterbox back to true upright portrait [0...1, 0...1]
            let padXNorm = Double(padX / canvasDim)
            let padYNorm = Double(padY / canvasDim)
            let drawWNorm = max(0.05, Double(drawW / canvasDim))
            let drawHNorm = max(0.05, Double(drawH / canvasDim))

            let observations = (request.results as? [VNRecognizedObjectObservation]) ?? []
            let obstacles = self.filterAndTrack(
                observations: observations,
                padXNorm: padXNorm,
                padYNorm: padYNorm,
                drawWNorm: drawWNorm,
                drawHNorm: drawHNorm,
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

    // MARK: - Private Tracking, Un-mapping & Distance Estimation

    private func filterAndTrack(
        observations: [VNRecognizedObjectObservation],
        padXNorm: Double,
        padYNorm: Double,
        drawWNorm: Double,
        drawHNorm: Double,
        timestamp: Double
    ) -> [YoloObstacle] {
        // Expire stale tracks unseen for > 1.0s (matches Safari 1.1s continuity)
        tracks.removeAll { timestamp - $0.lastSeenTime > 1.0 }

        var matchedTrackIndices = Set<Int>()
        var output: [YoloObstacle] = []

        for obs in observations {
            guard let topLabel = obs.labels.first else { continue }
            let rawName = topLabel.identifier.lowercased()
            guard let profile = Self.obstacleCatalog[rawName] else { continue }
            guard topLabel.confidence >= profile.minConfidence else { continue }

            // Un-map Vision bottom-left [0...1] coordinates out of the gray letterbox margins
            let rawBox = obs.boundingBox
            let x1 = max(0.0, min(1.0, (Double(rawBox.minX) - padXNorm) / drawWNorm))
            let y1 = max(0.0, min(1.0, (Double(rawBox.minY) - padYNorm) / drawHNorm))
            let x2 = max(0.0, min(1.0, (Double(rawBox.maxX) - padXNorm) / drawWNorm))
            let y2 = max(0.0, min(1.0, (Double(rawBox.maxY) - padYNorm) / drawHNorm))
            let bw = x2 - x1
            let bh = y2 - y1
            guard bw >= 0.035, bh >= 0.05 else { continue }

            let box = CGRect(x: x1, y: y1, width: bw, height: bh)

            // Ignore objects sitting purely high up near the ceiling (Vision bottom-left: y1 > 0.66 == top 34% of frame)
            if !profile.isMovingActor && y1 > 0.66 {
                continue
            }

            // Anti-ghost filter for "person": reject own sleeve/arm/lap along bottom/side edge or full-frame shadow
            if rawName == "person" {
                let area = bw * bh
                let aspectHOverW = bh / max(0.01, bw)
                // In Vision bottom-left coords, y1 <= 0.06 is bottom edge of screen; y2 <= 0.62 is lower half only
                let looksLikeOwnLapOrBottomArm = y1 <= 0.06 && y2 <= 0.62 && aspectHOverW < 1.05
                let looksLikeOutstretchedEdgeArm = y2 <= 0.72 && (x2 >= 0.97 || x1 <= 0.03) && aspectHOverW < 1.15 && bw >= 0.35
                let looksLikeFullFrameShadow = area > 0.82 && topLabel.confidence < 0.86
                if looksLikeOwnLapOrBottomArm || looksLikeOutstretchedEdgeArm || looksLikeFullFrameShadow {
                    continue
                }
            }

            let rawDist = Self.estimateDistanceMeters(box: box, profile: profile)
            let area = bw * bh
            let newScale = max(bh, sqrt(area))

            // Pass 1: Match existing track by exact class + IoU (> 0.25)
            var bestTrackIdx: Int?
            var bestScore: CGFloat = 0.25
            for (idx, tr) in tracks.enumerated() where tr.className == rawName && !matchedTrackIndices.contains(idx) {
                let score = Self.iou(tr.lastBox, box)
                if score > bestScore {
                    bestScore = score
                    bestTrackIdx = idx
                }
            }

            // Pass 2: Safari-proven cross-class static-furniture continuity (IoU > 0.40)
            // Prevents table/couch/chair/bed/sink class flicker on the exact same physical object
            // from resetting consecutiveFrames back to 1 and making obstacles invisible!
            if bestTrackIdx == nil && profile.isStaticFurniture {
                var bestCrossScore: CGFloat = 0.40
                for (idx, tr) in tracks.enumerated() where !matchedTrackIndices.contains(idx) {
                    guard let existingProf = Self.obstacleCatalog[tr.className], existingProf.isStaticFurniture else {
                        continue
                    }
                    let score = Self.iou(tr.lastBox, box)
                    if score > bestCrossScore {
                        bestCrossScore = score
                        bestTrackIdx = idx
                    }
                }
            }

            let trackId: Int
            let frames: Int
            let smoothedDist: Double
            let trackScale: Double
            let expRate: Double
            let totalGrowth: Double
            let smoothedConf: Float
            let finalClassName: String

            if let idx = bestTrackIdx {
                matchedTrackIndices.insert(idx)
                var tr = tracks[idx]
                let dt = max(0.03, min(0.9, timestamp - tr.lastSeenTime))

                // Update class label only if new detection is at least nearly as confident
                if tr.className != rawName && topLabel.confidence >= tr.confidence - 0.04 {
                    tr.className = rawName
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
                tr.confidence = 0.40 * tr.confidence + 0.60 * topLabel.confidence
                tr.lastBox = box
                tr.consecutiveFrames = nextFrames
                tr.lastSeenTime = timestamp
                tracks[idx] = tr

                trackId = tr.id
                frames = tr.consecutiveFrames
                smoothedDist = tr.smoothedDistanceM
                trackScale = tr.scale
                expRate = tr.emaExpansionRatePerSec
                totalGrowth = tr.firstArea > 0.001 ? tr.area / tr.firstArea : 1.0
                smoothedConf = tr.confidence
                finalClassName = tr.className
            } else {
                let id = nextTrackId
                nextTrackId += 1
                let newTrack = TrackState(
                    id: id,
                    className: rawName,
                    lastBox: box,
                    firstArea: area,
                    area: area,
                    scale: newScale,
                    emaExpansionRatePerSec: 0.0,
                    smoothedDistanceM: rawDist,
                    confidence: topLabel.confidence,
                    consecutiveFrames: 1,
                    lastSeenTime: timestamp
                )
                tracks.append(newTrack)
                matchedTrackIndices.insert(tracks.count - 1)

                trackId = id
                frames = 1
                smoothedDist = rawDist
                trackScale = newScale
                expRate = 0.0
                totalGrowth = 1.0
                smoothedConf = topLabel.confidence
                finalClassName = rawName
            }

            let resolvedProfile = Self.obstacleCatalog[finalClassName] ?? profile
            let spokenLabel = smoothedConf < resolvedProfile.minNamedConfidence ? "Hinder" : resolvedProfile.labelSv

            output.append(
                YoloObstacle(
                    trackId: trackId,
                    className: finalClassName,
                    labelSv: spokenLabel,
                    isMovingClass: resolvedProfile.isMovingActor,
                    isVehicle: resolvedProfile.isVehicle,
                    isStaticFurniture: resolvedProfile.isStaticFurniture,
                    confidence: smoothedConf,
                    boundingBox: box,
                    consecutiveFrames: frames,
                    estimatedDistanceM: smoothedDist,
                    scale: trackScale,
                    opticalExpansionRatePerSec: expRate,
                    totalGrowth: totalGrowth,
                    timestamp: timestamp
                )
            )
        }

        // Require at least 2 consecutive frames (matches Safari) to kill 1-frame ghosts while staying responsive
        return output
            .filter { $0.consecutiveFrames >= 2 }
            .sorted { $0.estimatedDistanceM < $1.estimatedDistanceM }
    }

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
        // Cleanly avoids both ceiling lights and floor reflections regardless of bitmap row polarity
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

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        if inter.isNull || inter.isEmpty { return 0 }
        let interArea = inter.width * inter.height
        let unionArea = (a.width * a.height) + (b.width * b.height) - interArea
        guard unionArea > 0 else { return 0 }
        return interArea / unionArea
    }

    private func runWarmup(visionModel: VNCoreMLModel) {
        ensureLetterboxBuffer()
        guard let pixelBuffer = letterboxBuffer else { return }
        ciContext.render(
            Self.letterboxGray,
            to: pixelBuffer,
            bounds: CGRect(x: 0, y: 0, width: Self.modelInputSize, height: Self.modelInputSize),
            colorSpace: Self.deviceRgbSpace
        )
        let req = VNCoreMLRequest(model: visionModel)
        req.imageCropAndScaleOption = .scaleFill
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        try? handler.perform([req])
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
            isLoaded: vnModel != nil,
            loadMs: loadMs,
            warmupMs: warmupMs,
            yoloFps: (currentYoloFps * 10).rounded() / 10,
            avgInferenceMs: (currentAvgInferMs * 10).rounded() / 10,
            worstInferenceMs: (currentWorstInferMs * 10).rounded() / 10,
            droppedFrames: dropped
        )
    }
}

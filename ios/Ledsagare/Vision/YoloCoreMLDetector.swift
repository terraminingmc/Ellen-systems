import CoreML
import CoreVideo
import Foundation
import QuartzCore
import Vision

/// Single tracked obstacle produced by Layer 2 (local YOLO CoreML detector).
struct YoloObstacle: Sendable {
    let className: String
    let labelSv: String
    let confidence: Float
    /// Normalized portrait bounding box in Vision coordinates (origin bottom-left, 0...1).
    let boundingBox: CGRect
    let consecutiveFrames: Int
    let estimatedDistanceM: Double
    let visualClosingSpeedMps: Double
    let timestamp: Double

    /// Horizontal center in portrait image (0 = far left, 0.5 = straight ahead, 1 = far right).
    var centerX: Double { Double(boundingBox.midX) }
    /// Vertical center in portrait image (0 = bottom/ground, 1 = top).
    var centerY: Double { Double(boundingBox.midY) }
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
/// Never builds a frame queue: drops incoming frames whenever inference is busy.
final class YoloCoreMLDetector {
    private struct TrackState {
        var className: String
        var lastBox: CGRect
        var lastDistanceM: Double
        var smoothedDistanceM: Double
        var closingSpeedMps: Double
        var consecutiveFrames: Int
        var lastSeenTime: Double
    }

    private struct ClassProfile {
        let labelSv: String
        /// Approximate real-world height in meters for monocular distance estimation (baseline before Phase 2B depth).
        let nominalHeightM: Double
        let minConfidence: Float
        let isVehicleOrMoving: Bool
    }

    /// Navigation-relevant COCO classes (Phase 2A). Doors, stairs, curbs & walls follow in Phase 2B.
    private static let obstacleCatalog: [String: ClassProfile] = [
        "person": ClassProfile(labelSv: "Person", nominalHeightM: 1.70, minConfidence: 0.36, isVehicleOrMoving: true),
        "bicycle": ClassProfile(labelSv: "Cykel", nominalHeightM: 1.15, minConfidence: 0.34, isVehicleOrMoving: true),
        "car": ClassProfile(labelSv: "Bil", nominalHeightM: 1.50, minConfidence: 0.35, isVehicleOrMoving: true),
        "motorcycle": ClassProfile(labelSv: "Motorcykel", nominalHeightM: 1.20, minConfidence: 0.35, isVehicleOrMoving: true),
        "bus": ClassProfile(labelSv: "Buss", nominalHeightM: 3.00, minConfidence: 0.35, isVehicleOrMoving: true),
        "truck": ClassProfile(labelSv: "Lastbil", nominalHeightM: 2.80, minConfidence: 0.35, isVehicleOrMoving: true),
        "dog": ClassProfile(labelSv: "Hund", nominalHeightM: 0.55, minConfidence: 0.36, isVehicleOrMoving: true),
        "cat": ClassProfile(labelSv: "Katt", nominalHeightM: 0.30, minConfidence: 0.38, isVehicleOrMoving: true),
        "chair": ClassProfile(labelSv: "Stol", nominalHeightM: 0.85, minConfidence: 0.38, isVehicleOrMoving: false),
        "couch": ClassProfile(labelSv: "Soffa", nominalHeightM: 0.85, minConfidence: 0.38, isVehicleOrMoving: false),
        "dining table": ClassProfile(labelSv: "Bord", nominalHeightM: 0.78, minConfidence: 0.38, isVehicleOrMoving: false),
        "bed": ClassProfile(labelSv: "Säng", nominalHeightM: 0.70, minConfidence: 0.40, isVehicleOrMoving: false),
        "bench": ClassProfile(labelSv: "Bänk", nominalHeightM: 0.80, minConfidence: 0.38, isVehicleOrMoving: false),
        "potted plant": ClassProfile(labelSv: "Kruka", nominalHeightM: 0.70, minConfidence: 0.40, isVehicleOrMoving: false),
        "suitcase": ClassProfile(labelSv: "Väska", nominalHeightM: 0.65, minConfidence: 0.40, isVehicleOrMoving: false),
        "backpack": ClassProfile(labelSv: "Ryggsäck", nominalHeightM: 0.50, minConfidence: 0.42, isVehicleOrMoving: false),
        "fire hydrant": ClassProfile(labelSv: "Stolpe", nominalHeightM: 0.85, minConfidence: 0.36, isVehicleOrMoving: false),
        "stop sign": ClassProfile(labelSv: "Skylt", nominalHeightM: 1.80, minConfidence: 0.38, isVehicleOrMoving: false),
        "parking meter": ClassProfile(labelSv: "Stolpe", nominalHeightM: 1.30, minConfidence: 0.38, isVehicleOrMoving: false),
        "traffic light": ClassProfile(labelSv: "Trafikljus", nominalHeightM: 2.50, minConfidence: 0.40, isVehicleOrMoving: false),
        "tv": ClassProfile(labelSv: "Skärm", nominalHeightM: 0.70, minConfidence: 0.42, isVehicleOrMoving: false),
        "refrigerator": ClassProfile(labelSv: "Skåp", nominalHeightM: 1.80, minConfidence: 0.40, isVehicleOrMoving: false)
    ]

    /// Approximate normalized vertical focal factor for iPhone 13 mini main wide camera (portrait ~67° vertical FOV).
    private static let normalizedVerticalFocal: Double = 0.76

    private let inferenceQueue = DispatchQueue(label: "se.ledsagare.yolo.coreml", qos: .userInteractive)
    private let busyLock = NSLock()
    private var isInferring = false
    private var droppedFramesCount = 0

    private var vnModel: VNCoreMLModel?
    private var modelName = "ej laddad"
    private var loadMs = 0
    private var warmupMs = 0

    private var tracks: [TrackState] = []
    private var inferCountWindow = 0
    private var inferSumMsWindow = 0.0
    private var inferWorstMsWindow = 0.0
    private var lastStatsTime = CACurrentMediaTime()

    private var currentYoloFps = 0.0
    private var currentAvgInferMs = 0.0
    private var currentWorstInferMs = 0.0

    var onDetections: (([YoloObstacle], YoloPerformanceStats) -> Void)?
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

                // Run one dummy 384x384 warmup pass so Apple Neural Engine compiles its graph before walking
                let tWarm = CACurrentMediaTime()
                self.runWarmup(visionModel: visionModel)
                self.warmupMs = Int(((CACurrentMediaTime() - tWarm) * 1000.0).rounded())

                self.lastStatsTime = CACurrentMediaTime()
                self.onDiagnostic?("yolo_ready", "\(chosenLabel) load=\(self.loadMs)ms warm=\(self.warmupMs)ms")
                completion(.success(self.snapshotStats()))
            } catch {
                self.onDiagnostic?("yolo_load_err", error.localizedDescription)
                completion(.failure(error))
            }
        }
    }

    func resetTracking() {
        inferenceQueue.async { [weak self] in
            self?.tracks.removeAll(keepingCapacity: true)
            self?.inferCountWindow = 0
            self?.inferSumMsWindow = 0
            self?.inferWorstMsWindow = 0
            self?.lastStatsTime = CACurrentMediaTime()
        }
    }

    /// Processes a live camera frame on the CoreML queue.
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

            let t0 = CACurrentMediaTime()
            let request = VNCoreMLRequest(model: visionModel)
            request.imageCropAndScaleOption = .scaleFill

            // Back camera raw pixelBuffer is landscape-right; .right aligns it upright for portrait phone holding.
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .right, options: [:])
            do {
                try handler.perform([request])
            } catch {
                return
            }

            let inferMs = (CACurrentMediaTime() - t0) * 1000.0
            self.updatePerfWindow(inferMs: inferMs)

            let observations = (request.results as? [VNRecognizedObjectObservation]) ?? []
            let obstacles = self.filterAndTrack(observations: observations, timestamp: timestamp)
            self.onDetections?(obstacles, self.snapshotStats())
        }
    }

    // MARK: - Private Tracking & Distance Estimation

    private func filterAndTrack(
        observations: [VNRecognizedObjectObservation],
        timestamp: Double
    ) -> [YoloObstacle] {
        // Expire stale tracks not seen within 0.48s
        tracks.removeAll { timestamp - $0.lastSeenTime > 0.48 }

        var matchedTrackIndices = Set<Int>()
        var output: [YoloObstacle] = []

        for obs in observations {
            guard let topLabel = obs.labels.first else { continue }
            let rawName = topLabel.identifier.lowercased()
            guard let profile = Self.obstacleCatalog[rawName] else { continue }
            guard topLabel.confidence >= profile.minConfidence else { continue }

            let box = obs.boundingBox
            guard box.width >= 0.04, box.height >= 0.05 else { continue }

            let rawDist = Self.estimateDistanceMeters(box: box, profile: profile)

            // Match existing track by class + IoU / proximity
            var bestTrackIdx: Int?
            var bestScore: CGFloat = 0.22
            for (idx, tr) in tracks.enumerated() where tr.className == rawName && !matchedTrackIndices.contains(idx) {
                let score = Self.iou(tr.lastBox, box)
                if score > bestScore {
                    bestScore = score
                    bestTrackIdx = idx
                }
            }

            let frames: Int
            let smoothedDist: Double
            let closingSpeed: Double

            if let idx = bestTrackIdx {
                matchedTrackIndices.insert(idx)
                var tr = tracks[idx]
                let dt = max(0.02, timestamp - tr.lastSeenTime)
                // Exponential smoothing on distance to reduce single-frame jitter
                let newSmooth = 0.55 * rawDist + 0.45 * tr.smoothedDistanceM
                let rawClosing = (tr.smoothedDistanceM - newSmooth) / dt
                let clampedClosing = max(-2.5, min(6.0, rawClosing))
                let smoothClosing = 0.45 * clampedClosing + 0.55 * tr.closingSpeedMps

                tr.lastBox = box
                tr.lastDistanceM = rawDist
                tr.smoothedDistanceM = newSmooth
                tr.closingSpeedMps = smoothClosing
                tr.consecutiveFrames += 1
                tr.lastSeenTime = timestamp
                tracks[idx] = tr

                frames = tr.consecutiveFrames
                smoothedDist = newSmooth
                closingSpeed = smoothClosing
            } else {
                let newTrack = TrackState(
                    className: rawName,
                    lastBox: box,
                    lastDistanceM: rawDist,
                    smoothedDistanceM: rawDist,
                    closingSpeedMps: 0.0,
                    consecutiveFrames: 1,
                    lastSeenTime: timestamp
                )
                tracks.append(newTrack)
                matchedTrackIndices.insert(tracks.count - 1)
                frames = 1
                smoothedDist = rawDist
                closingSpeed = 0.0
            }

            output.append(
                YoloObstacle(
                    className: rawName,
                    labelSv: profile.labelSv,
                    confidence: topLabel.confidence,
                    boundingBox: box,
                    consecutiveFrames: frames,
                    estimatedDistanceM: smoothedDist,
                    visualClosingSpeedMps: closingSpeed,
                    timestamp: timestamp
                )
            )
        }

        // Keep only multi-frame confirmed obstacles (or very high confidence close obstacles >= 0.72)
        return output
            .filter { $0.consecutiveFrames >= 2 || ($0.confidence >= 0.72 && $0.estimatedDistanceM <= 1.2) }
            .sorted { $0.estimatedDistanceM < $1.estimatedDistanceM }
    }

    private static func estimateDistanceMeters(box: CGRect, profile: ClassProfile) -> Double {
        let h = max(0.05, Double(box.height))
        let w = max(0.04, Double(box.width))
        var dist = (profile.nominalHeightM * normalizedVerticalFocal) / h

        // Guard when object fills most of the frame (user is right up against it)
        if h >= 0.72 || w >= 0.78 {
            dist = min(dist, 0.85)
        } else if h >= 0.58 || w >= 0.65 {
            dist = min(dist, 1.25)
        }
        return max(0.35, min(15.0, dist))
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
        var pb: CVPixelBuffer?
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ] as CFDictionary
        guard CVPixelBufferCreate(kCFAllocatorDefault, 384, 384, kCVPixelFormatType_32BGRA, attrs, &pb) == kCVReturnSuccess,
              let pixelBuffer = pb
        else { return }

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

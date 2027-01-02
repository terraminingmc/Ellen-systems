import Accelerate
import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import QuartzCore

/// Single tracked obstacle produced by Layer 2 (YOLOE-11s Universal-46 / COCO-80, 384px, FP16, raw nms=False on ANE).
struct YoloObstacle: Sendable {
    let trackId: Int
    /// Model tag: "c" = CoreML YOLO-384 on ANE
    let sourceTag: String
    let className: String
    let labelSv: String
    let isMovingClass: Bool
    let isVehicle: Bool
    let isStaticFurniture: Bool
    /// True for the 5 universal safety/navigation hazard families (doors/door-leaves, stairs/escalators, poles/pillars, moving traffic/people/animals)
    /// that MUST always be spoken by name immediately both online and offline.
    let isNamedSafetyHazard: Bool
    let isDoorClass: Bool
    let isStairClass: Bool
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

/// Real-time 3D monocular depth metrics computed asynchronously on Metal GPU via DepthAnythingV2SmallF16 (~3–4 Hz),
/// completely decoupled from YOLOE-11s on Apple Neural Engine so YOLO keeps 25–29 FPS with zero stalls!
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
    let subColTop2Peaks: Int
    let subColTop2Hv: Double
    let effectiveDownPeaks: Int
    let effectiveDownHv: Double
    let hasDropOffTrough: Bool
    let hasRisingStepWall: Bool
    /// 16-Ray 3D "Virtual White Cane" metrics for narrow poles ("Stolpe") & protruding half-open door leaves ("Dörrblad")
    let hasNarrowVerticalPole: Bool
    let poleRayIndex: Int
    let hasProtrudingDoorLeaf: Bool
    let protrudingDoorLeafInCenter: Bool
    let protrudingDoorLeafOpenSide: String // "left" | "right" | "unknown"
    let protrudingDoorLeafRatio: Double
    let depthInferMs: Double
    let timestamp: Double

    /// Compact 64x48 top-down validP95-normalized disparity grid for per-box 3D floor cross-checks.
    let gridW: Int
    let gridH: Int
    let normalizedGrid: [Float]

    /// Samples median 3D depth inside a Vision bottom-left bounding box (y=0 floor, y=1 ceiling)
    /// and returns ratios against near floor (`floorNear50`).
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

/// Lightweight 48x36 visual motion, close flat-wall backup, and bottom-lens finger-occlusion metrics (<0.3 ms).
struct VisualFrameMetrics: Sendable {
    let visualMotionPercent: Double
    let centerEdgeEnergy: Double
    let centerLumaStd: Double
    let centerMeanLuma: Double
    let isDarkOrBlocked: Bool
    /// True when a blurry warm finger/hand edge covers the bottom 12% of the camera lens while upper scene is sharp.
    let bottomLensOccludedByFinger: Bool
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

/// Real-time 30 FPS non-collision target lock for the 3D Acoustic Stereo Homing Beacon ("Ljudfyr").
/// Strictly isolated from Layer 2/3 walking collision warnings so cups, remotes, bottles, books, and TVs NEVER trigger false walking stops.
struct FinderTargetMatch: Sendable {
    let targetKey: String
    let labelSv: String
    let pan: Float          // [-0.92 ... +0.92] stereo azimuth (-left, 0 center, +right)
    let centeredness: Float // [0.0 ... 1.0], 1.0 = dead center in camera frame
    let distanceM: Double   // Estimated distance in meters
    let confidence: Float
    let timestamp: Double
}

/// Layer 2 ("Vakten") v0.5.5: 100% offline, zero-contention Dual-Processor CoreML Vision Engine:
/// - Apple Neural Engine (`yoloQueue`, `.all`): YOLO11s-384 (FP16, raw nms=False) at ~25–29 FPS (~10 ms),
///   strictly limited to high-reliability safety classes for collision alerts + isolated 30 FPS Object Finder channel.
/// - Metal GPU (`depthQueue`, `.cpuAndGPU`): Apple DepthAnythingV2SmallF16 running asynchronously at ~3.1 Hz
///   (auto-throttled to ~1.9 Hz if thermalState >= .serious) on a private copied pixel buffer — NEVER blocks YOLO or starves the camera pool!
final class YoloCoreMLDetector {
    private struct FinderSpec {
        let key: String
        let cocoNames: [String]
        let labelSv: String
        let nominalHeightM: Double
        let minConfidence: Float
    }
    private struct ClassProfile {
        let canonicalKey: String
        let labelSv: String
        let nominalHeightM: Double
        let minConfidence: Float
        let minNamedConfidence: Float
        let isMovingActor: Bool
        let isVehicle: Bool
        let isStaticFurniture: Bool
        let isNamedSafetyHazard: Bool
        let isDoorClass: Bool
        let isStairClass: Bool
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
    /// Proven 10.4 ms / 28.5 FPS resolution on iPhone 13 mini ANE!
    private static let yoloInputSize: Int = 384
    private static let defaultDepthWidth: Int = 518
    private static let defaultDepthHeight: Int = 392
    private static let depthGridW: Int = 64
    private static let depthGridH: Int = 48
    private static let stairGridW: Int = 128
    private static let stairGridH: Int = 128
    private static let nmsIouThreshold: CGFloat = 0.45
    private static let maxDetectionsPerFrame: Int = 14

    /// Standard YOLO neutral gray letterbox padding (114/255).
    private static let letterboxGray = CIImage(color: CIColor(red: 114.0 / 255.0, green: 114.0 / 255.0, blue: 114.0 / 255.0, alpha: 1.0))
        .cropped(to: CGRect(x: 0, y: 0, width: 384, height: 384))
    private static let deviceRgbSpace = CGColorSpaceCreateDeviceRGB()

    // Lightweight 48x36 visual motion/lens-occlusion + 128x128 stair-tread luma buffers
    private static let gridW = 48
    private static let gridH = 36
    private var prevLumaGrid: [UInt8]?
    private var barrierRgbaScratch = [UInt8](repeating: 0, count: 48 * 36 * 4)
    private var depthLumaRgbaScratch = [UInt8](repeating: 0, count: 128 * 128 * 4)
    private var scaledLandscapeScratch = [UInt32]()
    private var frameCounter = 0

    // Separate queues & CIContexts so GPU 3D-Depth NEVER stalls ANE YOLO11s!
    private let yoloQueue = DispatchQueue(label: "se.ledsagare.yolo.ane", qos: .userInteractive)
    private let depthQueue = DispatchQueue(label: "se.ledsagare.depth.gpu", qos: .userInitiated)
    private let yoloCiContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let depthCiContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])

    private let busyLock = NSLock()
    private var isYoloInferring = false
    private var isDepthInferring = false
    private var lastYoloDispatchTime: Double = 0
    private var lastDepthDispatchTime: Double = 0
    private var lastDepthCompleteTime: Double = 0
    private var isUserActivelyMoving = false
    private var stationarySinceTime: Double = 0
    private var isLowBatteryPowerSaver = false
    private var pendingDepthResult: DepthFrameMetrics?
    private var droppedFramesCount = 0
    private var depthInferEmaMs = 0.0

    private var yoloModel: LoadedYoloModel?
    private var depthModel: LoadedDepthModel?
    private var loggedYoloTensor = false
    private var loggedDepthTensor = false
    private var letterboxBuffer: CVPixelBuffer?
    private var depthInputBuffer: CVPixelBuffer?
    private var depthSourceCopyBuffer: CVPixelBuffer?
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
    private var latestRawTopSummary = "inga"
    private var activeFinderSpec: FinderSpec?
    private var latestDepthSnapshotForFinder: DepthFrameMetrics?

    var onDetections: (([YoloObstacle], VisualFrameMetrics?, DepthFrameMetrics?, YoloPerformanceStats) -> Void)?
    var onFinderMatch: ((FinderTargetMatch?) -> Void)?
    var onDiagnostic: ((String, String) -> Void)?

    private static let finderCatalog: [String: FinderSpec] = [
        "cup": FinderSpec(key: "cup", cocoNames: ["cup", "wine glass"], labelSv: "koppen", nominalHeightM: 0.11, minConfidence: 0.28),
        "bottle": FinderSpec(key: "bottle", cocoNames: ["bottle"], labelSv: "flaskan", nominalHeightM: 0.24, minConfidence: 0.28),
        "bowl": FinderSpec(key: "bowl", cocoNames: ["bowl"], labelSv: "skålen", nominalHeightM: 0.09, minConfidence: 0.30),
        "fork": FinderSpec(key: "fork", cocoNames: ["fork"], labelSv: "gaffeln", nominalHeightM: 0.18, minConfidence: 0.24),
        "knife": FinderSpec(key: "knife", cocoNames: ["knife"], labelSv: "kniven", nominalHeightM: 0.20, minConfidence: 0.24),
        "spoon": FinderSpec(key: "spoon", cocoNames: ["spoon"], labelSv: "skeden", nominalHeightM: 0.17, minConfidence: 0.24),
        "scissors": FinderSpec(key: "scissors", cocoNames: ["scissors"], labelSv: "saxen", nominalHeightM: 0.18, minConfidence: 0.25),
        "toothbrush": FinderSpec(key: "toothbrush", cocoNames: ["toothbrush"], labelSv: "tandborsten", nominalHeightM: 0.18, minConfidence: 0.25),
        "clock": FinderSpec(key: "clock", cocoNames: ["clock"], labelSv: "klockan", nominalHeightM: 0.25, minConfidence: 0.28),
        "keyboard": FinderSpec(key: "keyboard", cocoNames: ["keyboard"], labelSv: "tangentbordet", nominalHeightM: 0.16, minConfidence: 0.28),
        "remote": FinderSpec(key: "remote", cocoNames: ["remote"], labelSv: "fjärrkontrollen", nominalHeightM: 0.16, minConfidence: 0.26),
        "cell phone": FinderSpec(key: "cell phone", cocoNames: ["cell phone"], labelSv: "telefonen", nominalHeightM: 0.15, minConfidence: 0.28),
        "book": FinderSpec(key: "book", cocoNames: ["book"], labelSv: "boken", nominalHeightM: 0.22, minConfidence: 0.30),
        "chair": FinderSpec(key: "chair", cocoNames: ["chair"], labelSv: "stolen", nominalHeightM: 0.82, minConfidence: 0.32),
        "couch": FinderSpec(key: "couch", cocoNames: ["couch"], labelSv: "soffan", nominalHeightM: 0.85, minConfidence: 0.34),
        "bed": FinderSpec(key: "bed", cocoNames: ["bed"], labelSv: "sängen", nominalHeightM: 0.62, minConfidence: 0.34),
        "dining table": FinderSpec(key: "dining table", cocoNames: ["dining table"], labelSv: "bordet", nominalHeightM: 0.74, minConfidence: 0.34),
        "backpack": FinderSpec(key: "backpack", cocoNames: ["backpack", "handbag", "suitcase"], labelSv: "väskan", nominalHeightM: 0.42, minConfidence: 0.28),
        "umbrella": FinderSpec(key: "umbrella", cocoNames: ["umbrella"], labelSv: "paraplyet", nominalHeightM: 0.80, minConfidence: 0.30),
        "tv": FinderSpec(key: "tv", cocoNames: ["tv"], labelSv: "tv:n", nominalHeightM: 0.62, minConfidence: 0.32),
        "laptop": FinderSpec(key: "laptop", cocoNames: ["laptop"], labelSv: "datorn", nominalHeightM: 0.24, minConfidence: 0.30),
        "refrigerator": FinderSpec(key: "refrigerator", cocoNames: ["refrigerator"], labelSv: "kylskåpet", nominalHeightM: 1.75, minConfidence: 0.36),
        "sink": FinderSpec(key: "sink", cocoNames: ["sink"], labelSv: "handfatet", nominalHeightM: 0.35, minConfidence: 0.32),
        "trash can": FinderSpec(key: "trash can", cocoNames: ["trash can"], labelSv: "papperskorgen", nominalHeightM: 0.82, minConfidence: 0.32),
        "door": FinderSpec(key: "door", cocoNames: ["door", "open door", "glass door", "elevator door"], labelSv: "dörren", nominalHeightM: 2.02, minConfidence: 0.30),
        "door handle": FinderSpec(key: "door handle", cocoNames: ["door handle"], labelSv: "handtaget", nominalHeightM: 0.12, minConfidence: 0.24),
        "stairs": FinderSpec(key: "stairs", cocoNames: ["stairs", "escalator"], labelSv: "trappan", nominalHeightM: 1.35, minConfidence: 0.32),
        "person": FinderSpec(key: "person", cocoNames: ["person"], labelSv: "personen", nominalHeightM: 1.68, minConfidence: 0.42),
        "open_path": FinderSpec(key: "open_path", cocoNames: [], labelSv: "öppningen", nominalHeightM: 2.0, minConfidence: 0.0)
    ]

    /// Activates or clears the 30 FPS Acoustic Stereo Object/Opening Finder ("Ljudfyr"). Returns Swedish target label if active.
    @discardableResult
    func setFinderTarget(_ rawKey: String?) -> String? {
        let normalized = rawKey?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        busyLock.lock()
        defer { busyLock.unlock() }
        if normalized.isEmpty || normalized == "off" || normalized == "none" || normalized == "stop" {
            activeFinderSpec = nil
            return nil
        }
        if let spec = Self.finderCatalog[normalized] {
            activeFinderSpec = spec
            return spec.labelSv
        }
        return nil
    }

    /// Loads compiled CoreML YOLO11s-384 (ANE) + Apple DepthAnythingV2SmallF16 (Metal GPU) and warms both up.
    func loadModelAsync(completion: @escaping (Result<YoloPerformanceStats, Error>) -> Void) {
        yoloQueue.async { [weak self] in
            guard let self else { return }
            if self.yoloModel != nil {
                completion(.success(self.snapshotStats()))
                return
            }

            let tLoadStart = CACurrentMediaTime()
            var loadNotes: [String] = []

            if let loadedYolo = self.loadYoloModel() {
                self.yoloModel = loadedYolo
                loadNotes.append("yolo11s-384:\(loadedYolo.relevantIndices.count)/\(loadedYolo.classNames.count)")
            }

            if let loadedDepth = self.loadDepthModel() {
                self.depthModel = loadedDepth
                loadNotes.append("depthV2-gpu:\(loadedDepth.inputWidth)x\(loadedDepth.inputHeight)")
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

            self.modelName = self.depthModel != nil ? "yolo11s-384+depthV2-gpu" : "yolo11s-384"
            self.loadMs = Int(((CACurrentMediaTime() - tLoadStart) * 1000.0).rounded())

            self.ensureLetterboxBuffer()
            let tWarm = CACurrentMediaTime()
            if let ym = self.yoloModel { self.runYoloWarmup(model: ym) }
            if let dm = self.depthModel {
                self.depthQueue.sync {
                    self.ensureDepthInputBuffer(width: dm.inputWidth, height: dm.inputHeight)
                    self.runDepthWarmup(model: dm)
                }
            }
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
        pendingDepthResult = nil
        lastYoloDispatchTime = 0
        lastDepthDispatchTime = 0
        lastDepthCompleteTime = 0
        isUserActivelyMoving = false
        stationarySinceTime = 0
        depthInferEmaMs = 0
        busyLock.unlock()

        yoloQueue.async { [weak self] in
            self?.tracks.removeAll(keepingCapacity: true)
            self?.nextTrackId = 1
            self?.prevLumaGrid = nil
            self?.frameCounter = 0
            self?.loggedYoloTensor = false
            self?.inferCountWindow = 0
            self?.inferSumMsWindow = 0
            self?.inferWorstMsWindow = 0
            self?.latestRawTopSummary = "inga"
            self?.lastStatsTime = CACurrentMediaTime()
        }
        depthQueue.async { [weak self] in
            self?.loggedDepthTensor = false
        }
    }

    /// Updates locomotion state so the iPhone 13 mini thermal governor puts heavy ViT GPU depth into 0 Hz sleep
    /// after 4.0s standing still (saving 100% idle GPU power) and wakes in <33 ms immediately on motion/step onset.
    func setUserMoving(_ moving: Bool) {
        let now = CACurrentMediaTime()
        busyLock.lock()
        let becameMoving = moving && !isUserActivelyMoving
        let becameStationary = !moving && isUserActivelyMoving
        isUserActivelyMoving = moving
        if becameMoving {
            stationarySinceTime = 0
            // Wake GPU 3D-depth on the very next camera frame (<33 ms) across all thermal states (.nominal/.fair/.serious)
            lastDepthDispatchTime = 0
        } else if becameStationary || (!moving && stationarySinceTime == 0) {
            stationarySinceTime = now
        }
        busyLock.unlock()
    }

    /// Enables extra GPU breathing margin when iPhone battery is <= 12% unplugged or iOS Low Power Mode is active,
    /// preventing iOS low-voltage GPU clock throttling from chaining 600–1100 ms ViT depth passes back-to-back.
    func setLowBatteryPowerSaver(_ active: Bool) {
        busyLock.lock()
        isLowBatteryPowerSaver = active
        busyLock.unlock()
    }

    /// Clears transient optical-expansion YOLO tracks immediately after a 90°/180° turn
    /// so smeared pan boxes from the old direction cannot carry into the new direction.
    func clearTracksOnTurn() {
        yoloQueue.async { [weak self] in
            self?.tracks.removeAll(keepingCapacity: true)
        }
    }

    /// Processes a live camera frame with zero queueing, zero camera-pool starvation, and smart iPhone 13 mini thermal pacing:
    /// - Full 28–30 FPS ANE YOLO11s-384 in `.nominal`/`.fair`; gentle thermal recovery pacing only if iOS reaches `.serious`/`.critical`.
    /// - Adaptive Metal GPU 3D-Depth: 3.0 Hz walking `.nominal`, 2.1 Hz walking `.fair`, 1.4 Hz walking `.serious`, and 0.7 Hz stationary.
    func processFrame(_ pixelBuffer: CVPixelBuffer, timestamp: Double) {
        let thermal = ProcessInfo.processInfo.thermalState

        // 1. Independently schedule GPU 3D-Depth if GPU depth queue is idle
        if let dModel = depthModel {
            var shouldDispatchDepth = false
            busyLock.lock()
            if !isUserActivelyMoving && stationarySinceTime == 0 {
                stationarySinceTime = timestamp
            }
            let openPathFinderActive = (activeFinderSpec?.key == "open_path")
            let hasInitialDepth = (lastDepthCompleteTime > 0 || latestDepthSnapshotForFinder != nil)
            let sleepingStationaryGpu = !isUserActivelyMoving
                && !openPathFinderActive
                && hasInitialDepth
                && stationarySinceTime > 0
                && (timestamp - stationarySinceTime) >= 4.0

            if !sleepingStationaryGpu {
                let lowPower = isLowBatteryPowerSaver || ProcessInfo.processInfo.isLowPowerModeEnabled
                let thermalStressed = (thermal == .serious || thermal == .critical)
                let baseInterval: Double
                if openPathFinderActive {
                    baseInterval = (thermalStressed || lowPower) ? 0.56 : 0.34
                } else if !isUserActivelyMoving {
                    baseInterval = lowPower ? 2.40 : (thermalStressed ? 2.00 : 1.65)
                } else {
                    switch thermal {
                    case .nominal:
                        baseInterval = lowPower ? 0.52 : 0.32
                    case .fair:
                        baseInterval = lowPower ? 0.58 : 0.42
                    case .serious, .critical:
                        baseInterval = lowPower ? 0.72 : 0.56
                    @unknown default:
                        baseInterval = lowPower ? 0.58 : 0.40
                    }
                }
                let dutyCappedInterval: Double
                if depthInferEmaMs > 15.0 {
                    if isUserActivelyMoving || openPathFinderActive {
                        let maxWalkCap: Double = (lowPower && thermalStressed) ? 0.95 : ((thermalStressed || lowPower) ? 0.78 : 0.46)
                        dutyCappedInterval = min(maxWalkCap, (depthInferEmaMs / 1000.0) * 2.4)
                    } else {
                        dutyCappedInterval = min(lowPower ? 2.20 : 1.65, (depthInferEmaMs / 1000.0) * 4.2)
                    }
                } else {
                    dutyCappedInterval = 0.0
                }
                // Guarantee a real post-completion Metal GPU cooldown gap under low battery or thermal stress
                // so 500–900 ms throttled GPU passes NEVER chain with 0 ms rest and starve unified memory!
                let minGpuRestAfterComplete: Double
                if lowPower && thermalStressed {
                    minGpuRestAfterComplete = 0.42
                } else if lowPower || thermalStressed || depthInferEmaMs >= 340.0 {
                    minGpuRestAfterComplete = 0.30
                } else {
                    minGpuRestAfterComplete = 0.06
                }
                let minDepthInterval = max(baseInterval, dutyCappedInterval)
                let gpuRestSatisfied = (lastDepthCompleteTime == 0) || ((timestamp - lastDepthCompleteTime) >= minGpuRestAfterComplete)
                if !isDepthInferring && (timestamp - lastDepthDispatchTime) >= minDepthInterval && gpuRestSatisfied {
                    isDepthInferring = true
                    lastDepthDispatchTime = timestamp
                    shouldDispatchDepth = true
                }
            }
            busyLock.unlock()

            if shouldDispatchDepth {
                if let copiedBuf = copyCameraBufferForDepth(pixelBuffer) {
                    depthQueue.async { [weak self] in
                        autoreleasepool {
                            guard let self else { return }
                            defer {
                                self.busyLock.lock()
                                self.isDepthInferring = false
                                self.lastDepthCompleteTime = CACurrentMediaTime()
                                self.busyLock.unlock()
                            }
                            let rawOriented = CIImage(cvPixelBuffer: copiedBuf).oriented(.right)
                            let extent = rawOriented.extent
                            guard extent.width > 0, extent.height > 0 else { return }
                            let upright = (extent.origin.x != 0 || extent.origin.y != 0)
                                ? rawOriented.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
                                : rawOriented

                            if let dm = self.runDepthInference(
                                model: dModel,
                                upright: upright,
                                srcW: extent.width,
                                srcH: extent.height,
                                timestamp: timestamp
                            ) {
                                self.busyLock.lock()
                                self.depthInferEmaMs = self.depthInferEmaMs > 0
                                    ? (0.35 * dm.depthInferMs + 0.65 * self.depthInferEmaMs)
                                    : dm.depthInferMs
                                self.pendingDepthResult = dm
                                self.busyLock.unlock()
                            }
                        }
                    }
                } else {
                    busyLock.lock()
                    isDepthInferring = false
                    busyLock.unlock()
                }
            }
        }

        // 2. Dispatch frame to dedicated ANE YOLO11s-384: NEVER artificially throttle YOLO while the user is actively walking!
        // Only pace stationary idle frames to 12.5 Hz if iOS reaches .serious/.critical so the phone actively cools down while standing.
        busyLock.lock()
        let minYoloInterval: Double
        if (thermal == .serious || thermal == .critical) && !isUserActivelyMoving {
            minYoloInterval = 0.080
        } else {
            minYoloInterval = 0.0
        }
        if isYoloInferring || (minYoloInterval > 0 && (timestamp - lastYoloDispatchTime) < minYoloInterval) {
            if isYoloInferring {
                droppedFramesCount += 1
            }
            busyLock.unlock()
            return
        }
        isYoloInferring = true
        lastYoloDispatchTime = timestamp
        busyLock.unlock()

        yoloQueue.async { [weak self] in
            autoreleasepool {
                guard let self else { return }
                defer {
                    self.busyLock.lock()
                    self.isYoloInferring = false
                    self.busyLock.unlock()
                }

                guard let yModel = self.yoloModel else { return }

                self.frameCounter += 1
                self.ensureLetterboxBuffer()
                guard let targetBuf = self.letterboxBuffer else { return }

                let t0 = CACurrentMediaTime()
                let shouldSampleVisual = (self.frameCounter % 6 == 0)

                let padXNorm: Double
                let padYNorm: Double
                let drawWNorm: Double
                let drawHNorm: Double

                if let cpuGeom = self.renderUprightLetterboxCpu(
                    srcPixelBuffer: pixelBuffer,
                    dstLetterboxBuffer: targetBuf,
                    sampleVisualGrid: shouldSampleVisual
                ) {
                    padXNorm = cpuGeom.padXNorm
                    padYNorm = cpuGeom.padYNorm
                    drawWNorm = cpuGeom.drawWNorm
                    drawHNorm = cpuGeom.drawHNorm
                } else {
                    // Fallback for planar or non-32BGRA external camera buffers
                    let rawOriented = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
                    let extent = rawOriented.extent
                    guard extent.width > 0, extent.height > 0 else { return }
                    let upright = (extent.origin.x != 0 || extent.origin.y != 0)
                        ? rawOriented.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
                        : rawOriented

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
                    self.yoloCiContext.render(
                        composited,
                        to: targetBuf,
                        bounds: CGRect(x: 0, y: 0, width: canvasDim, height: canvasDim),
                        colorSpace: Self.deviceRgbSpace
                    )
                    if shouldSampleVisual {
                        self.renderVisualGridFallbackCi(upright: upright, srcW: extent.width, srcH: extent.height)
                    }

                    padXNorm = Double(padX / canvasDim)
                    padYNorm = Double(padY / canvasDim)
                    drawWNorm = max(0.05, Double(drawW / canvasDim))
                    drawHNorm = max(0.05, Double(drawH / canvasDim))
                }

                let (rawDetections, finderMatch) = self.predictAndDecodeYolo(
                    model: yModel,
                    pixelBuffer: targetBuf,
                    padXNorm: padXNorm,
                    padYNorm: padYNorm,
                    drawWNorm: drawWNorm,
                    drawHNorm: drawHNorm,
                    timestamp: timestamp
                )

                let inferMs = (CACurrentMediaTime() - t0) * 1000.0
                self.updatePerfWindow(inferMs: inferMs)

                if rawDetections.isEmpty {
                    self.latestRawTopSummary = "inga"
                } else {
                    self.latestRawTopSummary = rawDetections.prefix(5).map { det in
                        let dist = Self.estimateDistanceMeters(box: det.box, profile: det.profile)
                        return String(format: "%@(%.2f,%.1fm)", det.profile.labelSv, det.confidence, dist)
                    }.joined(separator: ",")
                }

                let obstacles = self.updateAndEmitTracks(detections: rawDetections, timestamp: timestamp)

                // Lightweight 48x36 motion + finger-on-lens guard every 6th frame (<0.1 ms on CPU)
                let visualMetrics: VisualFrameMetrics? = shouldSampleVisual
                    ? self.computeVisualFrameMetricsFromScratch(timestamp: timestamp)
                    : nil

                // Pick up any newly completed async 3D-Depth frame from GPU queue
                var freshDepth: DepthFrameMetrics?
                var finderSpecNow: FinderSpec?
                var depthForFinder: DepthFrameMetrics?
                self.busyLock.lock()
                if let readyDepth = self.pendingDepthResult {
                    freshDepth = readyDepth
                    self.latestDepthSnapshotForFinder = readyDepth
                    self.pendingDepthResult = nil
                }
                finderSpecNow = self.activeFinderSpec
                depthForFinder = self.latestDepthSnapshotForFinder
                self.busyLock.unlock()

                if let spec = finderSpecNow {
                    if spec.key == "open_path" {
                        let openMatch = Self.computeOpenPathFinderMatch(depth: depthForFinder, timestamp: timestamp)
                        self.onFinderMatch?(openMatch)
                    } else {
                        self.onFinderMatch?(finderMatch)
                    }
                }

                self.onDetections?(obstacles, visualMetrics, freshDepth, self.snapshotStats())
            }
        }
    }

    // MARK: - Model Loading

    private func loadYoloModel() -> LoadedYoloModel? {
        guard let modelUrl = Bundle.main.url(forResource: "yolo11s", withExtension: "mlmodelc") else {
            return nil
        }
        do {
            let config = MLModelConfiguration()
            // Pin YOLO11s to .all (Apple Neural Engine) so it runs uninterrupted at ~10 ms!
            config.computeUnits = .all
            let mlModel = try MLModel(contentsOf: modelUrl, configuration: config)

            let inputName = mlModel.modelDescription.inputDescriptionsByName.keys.first ?? "image"
            // Select the 2D/3D raw anchor detection tensor (e.g. [1, 4+C(+32), 3024]), strictly ignoring any 4D [1, 32, 96, 96] mask prototype tensor from YOLOE-11s-seg!
            var selectedOutputName: String?
            var bestAnchorDim = -1
            for (name, desc) in mlModel.modelDescription.outputDescriptionsByName {
                let dims = desc.multiArrayConstraint?.shape.map { $0.intValue } ?? []
                if dims.count == 2 || dims.count == 3 {
                    let maxDim = dims.max() ?? 0
                    if maxDim > bestAnchorDim {
                        bestAnchorDim = maxDim
                        selectedOutputName = name
                    }
                }
            }
            let outputName = selectedOutputName ?? mlModel.modelDescription.outputDescriptionsByName.keys.first ?? "var_0"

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
            // CRITICAL v0.5.0 FIX: Run 3D-Depth on Metal GPU (.cpuAndGPU) instead of ANE (.all)!
            // Prevents ANE weight eviction that cut YOLO11s FPS from 28.5 down to 12.8 in v0.4.0.
            config.computeUnits = .cpuAndGPU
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

    // MARK: - Apple DepthAnythingV2SmallF16 3D Depth Inference & Geometry (Metal GPU Queue)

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

        let sx = CGFloat(model.inputWidth) / srcW
        let sy = CGFloat(model.inputHeight) / srcH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        depthCiContext.render(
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

        // Scale-invariant validP95 normalization (excludes bottom 18% shirt/hand/finger)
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

        let (hvEdgeRatio, stepRowPeaks, meanRowLuma, subColTop2Peaks, subColTop2Hv) = computeStairTreadEdges(
            upright: upright,
            srcW: srcW,
            srcH: srcH
        )
        let effectiveDownPeaks = max(stepRowPeaks, subColTop2Peaks)
        let effectiveDownHv = max(hvEdgeRatio, subColTop2Hv)

        // Downward stairwell & outdoor/diagonal stair geometry (1-to-1 verified across 120 real + synthetic frames!)
        let midValley = min(s1, min(s2, s3))
        let upperBounce = max(s4, s5)
        let hasStairwellUValley = s0 >= 0.25
            && midValley <= s0 * 0.74
            && upperBounce >= midValley * 1.28
            && torso50 >= floorNear50 * 0.58
            && torsoNorm <= 0.65
            && effectiveDownPeaks >= 4
            && (effectiveDownHv >= 1.42 || (effectiveDownPeaks >= 5 && effectiveDownHv >= 1.16))
        let hasApproachStairwellTrough = s0 >= 0.45
            && effectiveDownPeaks >= 4
            && ((s3 <= s0 * 0.40 && s4 <= s0 * 0.32 && s5 >= s4 * 1.18 && hvEdgeRatio >= 1.65)
                || (s3 <= s0 * 0.30 && s4 <= s0 * 0.20 && hvEdgeRatio >= 1.70))
        let hasNearFootCliffDrop = s0 >= 0.55
            && s1 >= s0 * 0.58
            && s2 <= s1 * 0.52
            && s3 <= s1 * 0.40
            && hvEdgeRatio >= 1.65
            && effectiveDownPeaks >= 4
        // Steep handheld brink right above downward stairs — strictly rejects wall-mounted cabinets (seq 801: tn=0.73, lm2f=2.27)!
        let hasSteepBrinkDrop = torsoToFloorRatio >= 1.45
            && lowMidToFloorRatio <= 1.78
            && torsoNorm <= 0.62
            && s0 >= 0.18
            && s0 <= upperBounce * 0.75
            && effectiveDownPeaks >= 4
            && hvEdgeRatio >= 1.42

        // v0.5.7 Open / Outdoor & Diagonal Descending Stairs (verified on walk snap-059, snap-065, snap-072, snap-073):
        // Catches outdoor stairs without an opposite wall (`t2f <= 0.44`) and 35°–45° diagonal porch steps (`subColTop2Peaks >= 8`),
        // while `minAdjacentStepRatio <= 0.66` rejects linear flat floors/striped rugs (snap-080) and `hvEdgeRatio >= 1.32`
        // rejects vertical spread fingers held in front of the lens (snap-030)!
        let minAdjacentStepRatio = min(
            s2 / max(0.05, s1),
            min(s3 / max(0.05, s2), s4 / max(0.05, s3))
        )
        let hasOpenDescendingSteps = s0 >= 0.68
            && s0 >= s1 * 0.95
            && torsoToFloorRatio <= 0.44
            && lowMidToFloorRatio >= 0.82
            && lowMidToFloorRatio >= torsoToFloorRatio * 2.05
            && minAdjacentStepRatio <= 0.66
            && s4 <= s0 * 0.36
            && s5 <= s0 * 0.30
            && subColTop2Peaks >= 8
            && hvEdgeRatio >= 1.32
            && subColTop2Hv >= 1.30

        let hasDropOffTrough = hasStairwellUValley
            || hasApproachStairwellTrough
            || hasNearFootCliffDrop
            || hasSteepBrinkDrop
            || hasOpenDescendingSteps

        // v0.5.8 Medium & Close-Range Upward Stair Wall (passes snap-242 medium stairs AND walk ios-20261229-153315 #831 <0.9m close wooden stairs t2f=1.76,
        // while keeping 0% false positives on patio glass door snap-016, kitchen floor snap-034, striped rug snap-080, and wall cabinets seq-801!):
        let upHvMin = meanRowLuma < 80.0 ? 1.15 : 1.22
        let stepsRiseAsWallMedium = s0 >= 0.42
            && s0 > s3 * 1.08
            && s3 >= s0 * 0.68
            && s5 >= s0 * 0.52
            && s0 >= s5 * 1.06
            && torsoNorm >= 0.28
            && torsoNorm <= 0.74
            && torsoToFloorRatio >= 0.72
            && torsoToFloorRatio <= 0.98
            && lowMidToFloorRatio >= 0.88
            && lowMidToFloorRatio <= 1.18
            && hvEdgeRatio >= upHvMin
            && stepRowPeaks >= 4
        let stepsRiseAsWallClose = s1 >= 0.52
            && s1 >= s3 * 1.08
            && s2 >= s4 * 1.08
            && s3 >= s5 * 1.06
            && s5 >= s1 * 0.48
            && s0 >= s4 * 0.82
            && torsoToFloorRatio > 0.98
            && torsoToFloorRatio <= 1.95
            && lowMidToFloorRatio >= 1.02
            && lowMidToFloorRatio <= 1.95
            && stepRowPeaks >= 5
            && subColTop2Peaks >= 6
            && hvEdgeRatio >= 1.38
            && subColTop2Hv >= 1.35
        let hasRisingStepWall = !hasDropOffTrough
            && meanRowLuma >= 34.0
            && (stepsRiseAsWallMedium || stepsRiseAsWallClose)

        // v0.5.8 16-Ray 3D "Virtual White Cane" Vertical Edge Scanner ([x: 0.08..0.92], colW = 0.0525):
        var rayMid16 = [Double](repeating: 0.0, count: 16)
        var rayUpper16 = [Double](repeating: 0.0, count: 16)
        let rayColW = (0.92 - 0.08) / 16.0
        for i in 0..<16 {
            let rx1 = 0.08 + Double(i) * rayColW
            let rx2 = rx1 + rayColW
            rayMid16[i] = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: rx1, y1: 0.24, x2: rx2, y2: 0.64, q: 0.50)
            rayUpper16[i] = DepthFrameMetrics.regionQuantile(grid: normGrid, w: gw, h: gh, x1: rx1, y1: 0.20, x2: rx2, y2: 0.44, q: 0.50)
        }
        let whiteCane = Self.analyzeVirtualWhiteCaneRays(
            rayMid16: rayMid16,
            rayUpper16: rayUpper16,
            floorNear50: floorNear50,
            torso25: torso25,
            hasDropOffTrough: hasDropOffTrough,
            hasRisingStepWall: hasRisingStepWall
        )

        let inferMs = (CACurrentMediaTime() - t0) * 1000.0

        if !loggedDepthTensor {
            loggedDepthTensor = true
            let detail = String(
                format: "gpu fmt=%@ rawP95=%.3f t2f=%.2f lm2f=%.2f hv=%.2f peaks=%d col2Pk=%d ms=%.1f",
                fmtDesc, rawP95, torsoToFloorRatio, lowMidToFloorRatio, hvEdgeRatio, stepRowPeaks, subColTop2Peaks, inferMs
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
            subColTop2Peaks: subColTop2Peaks,
            subColTop2Hv: subColTop2Hv,
            effectiveDownPeaks: effectiveDownPeaks,
            effectiveDownHv: effectiveDownHv,
            hasDropOffTrough: hasDropOffTrough,
            hasRisingStepWall: hasRisingStepWall,
            hasNarrowVerticalPole: whiteCane.hasNarrowVerticalPole,
            poleRayIndex: whiteCane.poleRayIndex,
            hasProtrudingDoorLeaf: whiteCane.hasProtrudingDoorLeaf,
            protrudingDoorLeafInCenter: whiteCane.protrudingDoorLeafInCenter,
            protrudingDoorLeafOpenSide: whiteCane.protrudingDoorLeafOpenSide,
            protrudingDoorLeafRatio: whiteCane.protrudingDoorLeafRatio,
            depthInferMs: inferMs,
            timestamp: timestamp,
            gridW: gw,
            gridH: gh,
            normalizedGrid: normGrid
        )
    }

    /// Pure scale-invariant 16-Ray 3D "Virtual White Cane" analyzer (1-to-1 with tools/vision_simulator.mjs).
    private static func analyzeVirtualWhiteCaneRays(
        rayMid16: [Double],
        rayUpper16: [Double],
        floorNear50: Double,
        torso25: Double,
        hasDropOffTrough: Bool,
        hasRisingStepWall: Bool
    ) -> (
        hasNarrowVerticalPole: Bool,
        poleRayIndex: Int,
        hasProtrudingDoorLeaf: Bool,
        protrudingDoorLeafInCenter: Bool,
        protrudingDoorLeafOpenSide: String,
        protrudingDoorLeafRatio: Double
    ) {
        guard rayMid16.count == 16, rayUpper16.count == 16, !hasDropOffTrough, !hasRisingStepWall else {
            return (false, -1, false, false, "unknown", 0.0)
        }
        let fl = max(0.05, floorNear50)

        var highInnerCount = 0
        for i in 2...13 {
            if rayMid16[i] >= fl * 0.84 && rayMid16[i] >= 0.44 {
                highInnerCount += 1
            }
        }

        // 1. Narrow Vertical Pole ("Stolpe", 1–3 rays wide inside walking corridor rays 4..11):
        var hasNarrowVerticalPole = false
        var poleRayIndex = -1
        if highInnerCount >= 1 && highInnerCount <= 4 && torso25 <= fl * 0.78 {
            for i in 4...11 {
                let mid = rayMid16[i]
                let up = rayUpper16[i]
                let ratio = mid / fl
                if mid < 0.50 || ratio < 0.96 || up < mid * 0.82 { continue }
                let leftBg = min(rayMid16[max(0, i - 2)], rayMid16[max(0, i - 3)])
                let rightBg = min(rayMid16[min(15, i + 2)], rayMid16[min(15, i + 3)])
                let leftUpBg = min(rayUpper16[max(0, i - 2)], rayUpper16[max(0, i - 3)])
                let rightUpBg = min(rayUpper16[min(15, i + 2)], rayUpper16[min(15, i + 3)])
                if leftBg <= mid * 0.56
                    && rightBg <= mid * 0.56
                    && leftBg <= fl * 0.76
                    && rightBg <= fl * 0.76
                    && leftUpBg <= up * 0.58
                    && rightUpBg <= up * 0.58 {
                    hasNarrowVerticalPole = true
                    poleRayIndex = i
                    break
                }
            }
        }

        // 2. Protruding Half-Open Door Leaf ("Dörrblad"):
        var hasProtrudingDoorLeaf = false
        var protrudingDoorLeafInCenter = false
        var protrudingDoorLeafOpenSide = "unknown"
        var protrudingDoorLeafRatio = 0.0

        if !hasNarrowVerticalPole && highInnerCount >= 2 && highInnerCount <= 10 {
            for k in 3...11 {
                let leftMid = max(rayMid16[k], rayMid16[max(0, k - 1)])
                let leftUp = max(rayUpper16[k], rayUpper16[max(0, k - 1)])
                let rightMid = max(rayMid16[min(15, k + 2)], rayMid16[min(15, k + 3)])
                let rightUp = max(rayUpper16[min(15, k + 2)], rayUpper16[min(15, k + 3)])

                // Case A: Door leaf on left/center whose inner vertical cliff is right after ray k (ray[k] high -> ray[k+2] open)
                if k >= 4
                    && k <= 10
                    && rayMid16[k] >= 0.50
                    && rayMid16[k + 2] <= leftMid * 0.58
                    && leftMid >= 0.50
                    && (leftMid / fl) >= 0.94
                    && leftUp >= leftMid * 0.80 {
                    var openRightRays = 0
                    let rEnd = min(15, k + 6)
                    if k + 2 <= rEnd {
                        for r in (k + 2)...rEnd {
                            if rayMid16[r] <= leftMid * 0.54 && rayMid16[r] <= fl * 0.74 && rayUpper16[r] <= leftUp * 0.56 {
                                openRightRays += 1
                            }
                        }
                    }
                    let slabPlumbCount = [k, k - 1, k - 2].filter { idx in
                        idx >= 0 && rayMid16[idx] >= leftMid * 0.82 && rayUpper16[idx] >= rayMid16[idx] * 0.78
                    }.count
                    if openRightRays >= 3 && slabPlumbCount >= 2 {
                        hasProtrudingDoorLeaf = true
                        protrudingDoorLeafOpenSide = "right"
                        protrudingDoorLeafRatio = ((leftMid / fl) * 100.0).rounded() / 100.0
                        if k >= 5 && leftMid >= 0.54 && (leftMid / fl) >= 1.04 {
                            protrudingDoorLeafInCenter = true
                        }
                        break
                    }
                }

                // Case B: Open passage on left (k-3..k), door leaf protruding from right whose cliff starts at k+2 (ray[k] open -> ray[k+2] high)
                if k >= 3
                    && k <= 9
                    && rayMid16[k + 2] >= 0.50
                    && rayMid16[k] <= rightMid * 0.58
                    && rightMid >= 0.50
                    && (rightMid / fl) >= 0.94
                    && rightUp >= rightMid * 0.80 {
                    var openLeftRays = 0
                    let lStart = max(0, k - 3)
                    for r in lStart...k {
                        if rayMid16[r] <= rightMid * 0.54 && rayMid16[r] <= fl * 0.74 && rayUpper16[r] <= rightUp * 0.56 {
                            openLeftRays += 1
                        }
                    }
                    let slabPlumbCount = [k + 2, k + 3, k + 4].filter { idx in
                        idx <= 15 && rayMid16[idx] >= rightMid * 0.82 && rayUpper16[idx] >= rayMid16[idx] * 0.78
                    }.count
                    if openLeftRays >= 3 && slabPlumbCount >= 2 {
                        hasProtrudingDoorLeaf = true
                        protrudingDoorLeafOpenSide = "left"
                        protrudingDoorLeafRatio = ((rightMid / fl) * 100.0).rounded() / 100.0
                        if (k + 2) <= 10 && rightMid >= 0.54 && (rightMid / fl) >= 1.04 {
                            protrudingDoorLeafInCenter = true
                        }
                        break
                    }
                }
            }
        }

        return (
            hasNarrowVerticalPole,
            poleRayIndex,
            hasProtrudingDoorLeaf,
            protrudingDoorLeafInCenter,
            protrudingDoorLeafOpenSide,
            protrudingDoorLeafRatio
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

    /// Computes horizontal vs vertical edge dominance and repeated horizontal step-tread peaks in BOTH the wide center corridor
    /// [0.30..0.70, 0.46..0.88] AND 4 narrow 15%-wide sub-columns [0.20..0.80, 0.42..0.92] at 128x128 top-down resolution
    /// (1-to-1 identical to 256x256 sampled every 2px in vision_simulator.mjs & walk_replay_simulator.mjs).
    private func computeStairTreadEdges(upright: CIImage, srcW: CGFloat, srcH: CGFloat) -> (Double, Int, Double, Int, Double) {
        let gw = Self.stairGridW
        let gh = Self.stairGridH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: CGFloat(gw) / srcW, y: CGFloat(gh) / srcH))
        depthLumaRgbaScratch.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            depthCiContext.render(
                scaled,
                toBitmap: base,
                rowBytes: gw * 4,
                bounds: CGRect(x: 0, y: 0, width: gw, height: gh),
                format: .RGBA8,
                colorSpace: Self.deviceRgbSpace
            )
        }

        // CIContext.render(toBitmap:) writes row 0 = top of image (maxY) and row gh-1 = bottom/floor (minY).
        func luma(_ y: Int, _ x: Int) -> Double {
            let p = (y * gw + x) * 4
            return 0.299 * Double(depthLumaRgbaScratch[p])
                + 0.587 * Double(depthLumaRgbaScratch[p + 1])
                + 0.114 * Double(depthLumaRgbaScratch[p + 2])
        }

        func evalCorridor(fx1: Double, fx2: Double, fy1: Double, fy2: Double) -> (hv: Double, peaks: Int, meanL: Double) {
            let ex1 = max(1, Int(floor(fx1 * Double(gw))))
            let ex2 = min(gw - 2, Int(ceil(fx2 * Double(gw))))
            let ey1 = max(1, Int(floor(fy1 * Double(gh))))
            let ey2 = min(gh - 2, Int(ceil(fy2 * Double(gh))))
            guard ex2 > ex1, ey2 > ey1 else { return (1.0, 0, 90.0) }

            var hEdge = 0.0
            var vEdge = 0.0
            var rowMeans: [Double] = []
            rowMeans.reserveCapacity(ey2 - ey1)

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

            var peaks = 0
            var lastPeakIdx = -10
            if rowMeans.count >= 3 {
                for k in 1..<(rowMeans.count - 1) {
                    let grad = abs(rowMeans[k + 1] - rowMeans[k - 1])
                    if grad >= minPeakGrad && (k - lastPeakIdx) >= 2 {
                        let prevGrad = k >= 2 ? abs(rowMeans[k] - rowMeans[k - 2]) : 0.0
                        let nextGrad = (k + 2) < rowMeans.count ? abs(rowMeans[k + 2] - rowMeans[k]) : 0.0
                        if grad >= prevGrad && grad >= nextGrad {
                            peaks += 1
                            lastPeakIdx = k
                        }
                    }
                }
            }
            return (hvRatio, peaks, meanRowLuma)
        }

        let wide = evalCorridor(fx1: 0.30, fx2: 0.70, fy1: 0.46, fy2: 0.88)
        let c0 = evalCorridor(fx1: 0.20, fx2: 0.35, fy1: 0.42, fy2: 0.92)
        let c1 = evalCorridor(fx1: 0.35, fx2: 0.50, fy1: 0.42, fy2: 0.92)
        let c2 = evalCorridor(fx1: 0.50, fx2: 0.65, fy1: 0.42, fy2: 0.92)
        let c3 = evalCorridor(fx1: 0.65, fx2: 0.80, fy1: 0.42, fy2: 0.92)

        let sortedPeaks = [c0.peaks, c1.peaks, c2.peaks, c3.peaks].sorted(by: >)
        let sortedHv = [c0.hv, c1.hv, c2.hv, c3.hv].sorted(by: >)
        let subColTop2Peaks = sortedPeaks[1]
        let subColTop2Hv = sortedHv[1]

        return (wide.hv, wide.peaks, wide.meanL, subColTop2Peaks, subColTop2Hv)
    }

    // MARK: - Direct CoreML YOLO11s-384 Raw Decoding (nms=False, ANE)

    private func predictAndDecodeYolo(
        model: LoadedYoloModel,
        pixelBuffer: CVPixelBuffer,
        padXNorm: Double,
        padYNorm: Double,
        drawWNorm: Double,
        drawHNorm: Double,
        timestamp: Double
    ) -> ([RawDetection], FinderTargetMatch?) {
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            model.inputName: MLFeatureValue(pixelBuffer: pixelBuffer)
        ]) else { return ([], nil) }

        guard let outFeatures = try? model.mlModel.prediction(from: provider),
              let multiArray = outFeatures.featureValue(for: model.outputName)?.multiArrayValue
        else { return ([], nil) }

        let shape = multiArray.shape.map { $0.intValue }
        let strides = multiArray.strides.map { $0.intValue }
        let expectedChannels = 4 + model.classNames.count

        let channelStride: Int
        let anchorStride: Int
        let numAnchors: Int
        let numChannels: Int

        if shape.count == 3 {
            // Supports both 46-class open-vocabulary YOLOE-11s ([1, 50, 3024] or [1, 82, 3024] w/ 32 mask coeffs) and 80-class COCO ([1, 84, 3024])!
            if shape[1] == expectedChannels || shape[1] == expectedChannels + 32 || shape[1] < shape[2] {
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
            if shape[0] == expectedChannels || shape[0] == expectedChannels + 32 || shape[0] < shape[1] {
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
            return ([], nil)
        }

        let maxClassCount = min(model.classNames.count, numChannels - 4)
        guard maxClassCount > 0, numAnchors > 0 else { return ([], nil) }

        if !loggedYoloTensor {
            loggedYoloTensor = true
            onDiagnostic?("yolo_tensor", "c shape=\(shape) dt=\(multiArray.dataType.rawValue) rel=\(model.relevantIndices.count)")
        }

        busyLock.lock()
        let activeFinder = self.activeFinderSpec
        busyLock.unlock()

        var finderIndices: [Int] = []
        if let spec = activeFinder, !spec.cocoNames.isEmpty {
            for (idx, rawName) in model.classNames.enumerated() where idx < maxClassCount {
                if spec.cocoNames.contains(rawName.lowercased()) {
                    finderIndices.append(idx)
                }
            }
        }

        let maxSafetyIdx = model.relevantIndices.filter { $0 < maxClassCount }.max() ?? 0
        let maxFinderIdx = finderIndices.max() ?? 0
        let maxClassIdx = max(maxSafetyIdx, maxFinderIdx)
        let maxNeededElement = (4 + maxClassIdx) * channelStride + (numAnchors - 1) * anchorStride
        let invInput = 1.0 / Double(Self.yoloInputSize)
        var candidates: [RawDetection] = []
        candidates.reserveCapacity(24)

        var bestFinderScore: Float = 0.0
        var bestFinderBox: CGRect?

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

                for cIdx in model.relevantIndices where cIdx < model.classProfiles.count && cIdx < maxClassCount {
                    let score = readVal((4 + cIdx) * channelStride + aBase)
                    if score > bestScore, let prof = model.classProfiles[cIdx], score >= prof.minConfidence {
                        bestScore = score
                        bestClassIdx = cIdx
                        bestProfile = prof
                    }
                }

                // Isolated 30 FPS Object Finder scan (only runs when user requested an object via Ljudfyr!)
                if let spec = activeFinder, !finderIndices.isEmpty {
                    var fScore: Float = 0.0
                    for fIdx in finderIndices {
                        let s = readVal((4 + fIdx) * channelStride + aBase)
                        if s > fScore { fScore = s }
                    }
                    if fScore >= spec.minConfidence && fScore > bestFinderScore {
                        let fRawCx = Double(readVal(0 * channelStride + aBase))
                        let fRawCy = Double(readVal(1 * channelStride + aBase))
                        let fRawW = Double(readVal(2 * channelStride + aBase))
                        let fRawH = Double(readVal(3 * channelStride + aBase))
                        let fPx = (fRawCx > 2.0 || fRawCy > 2.0 || fRawW > 2.0 || fRawH > 2.0)
                        let fCx = fPx ? fRawCx * invInput : fRawCx
                        let fCy = fPx ? fRawCy * invInput : fRawCy
                        let fW = fPx ? fRawW * invInput : fRawW
                        let fH = fPx ? fRawH * invInput : fRawH
                        let fx1 = max(0.0, min(1.0, ((fCx - fW * 0.5) - padXNorm) / drawWNorm))
                        let fx2 = max(0.0, min(1.0, ((fCx + fW * 0.5) - padXNorm) / drawWNorm))
                        let fyTop = max(0.0, min(1.0, ((fCy - fH * 0.5) - padYNorm) / drawHNorm))
                        let fyBot = max(0.0, min(1.0, ((fCy + fH * 0.5) - padYNorm) / drawHNorm))
                        let fbw = fx2 - fx1
                        let fbh = fyBot - fyTop
                        if fbw >= 0.025 && fbh >= 0.025 {
                            bestFinderScore = fScore
                            bestFinderBox = CGRect(x: fx1, y: 1.0 - fyBot, width: fbw, height: fbh)
                        }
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
                guard bw >= 0.04, bh >= 0.06 else { continue }

                // Vision bottom-left (0=floor, 1=ceiling)
                let y1 = 1.0 - yBot
                let y2 = 1.0 - yTop

                if !profile.isMovingActor && y1 > 0.66 {
                    continue
                }
                // Small houseplants sitting up on shelves/windowsills (seq 808: y1 >= 0.24 or tiny bh < 0.22) are never floor collision hazards
                if profile.canonicalKey == "plant" && (y1 >= 0.24 || bh < 0.22) {
                    continue
                }

                let box = CGRect(x: x1, y: y1, width: bw, height: bh)

                // Proven v0.5.0 own-hand / outstretched-arm filter (NO confidence cap — fixes snap-007/047/048 at 0.93!)
                if profile.canonicalKey == "person" {
                    let area = bw * bh
                    let aspectHOverW = bh / max(0.01, bw)
                    // 1. Hand/arm entering from bottom edge and staying below upper 18% of frame
                    let looksLikeOwnLapOrBottomArm = y1 <= 0.10 && y2 <= 0.80 && aspectHOverW < 1.35
                    // 2. Outstretched arm/hand reaching from right/left edge to feel a door/wall (even at conf 0.93!)
                    let looksLikeOutstretchedEdgeArm = y2 <= 0.84
                        && (x2 >= 0.90 || x1 <= 0.10)
                        && aspectHOverW < 1.45
                    // 3. Small hand/forearm blob in lower half
                    let looksLikeLowerCenterReachingHand = y1 <= 0.16 && y2 <= 0.66 && area < 0.34 && aspectHOverW < 1.25
                    // 4. Full-frame dark shadow / lens smudge
                    let looksLikeFullFrameShadow = area > 0.82 && bestScore < 0.88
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

        var computedFinderMatch: FinderTargetMatch?
        if let spec = activeFinder, let fBox = bestFinderBox, bestFinderScore >= spec.minConfidence {
            let midX = Double(fBox.midX)
            let pan = Float(max(-0.92, min(0.92, (midX - 0.5) * 2.15)))
            let centered = Float(max(0.0, min(1.0, 1.0 - abs(midX - 0.5) / 0.42)))
            let effH = max(0.04, Double(fBox.height))
            let dist = max(0.20, min(6.0, (spec.nominalHeightM * Self.normalizedVerticalFocal) / effH))
            computedFinderMatch = FinderTargetMatch(
                targetKey: spec.key,
                labelSv: spec.labelSv,
                pan: pan,
                centeredness: centered,
                distanceM: dist,
                confidence: min(1.0, bestFinderScore),
                timestamp: timestamp
            )
        }

        return (kept, computedFinderMatch)
    }

    /// Uses the 64x48 3D Depth map to locate the deepest open doorway / free corridor in front of the user ("Ljudfyr mot öppningen").
    private static func computeOpenPathFinderMatch(depth: DepthFrameMetrics?, timestamp: Double) -> FinderTargetMatch? {
        guard let dm = depth, !dm.normalizedGrid.isEmpty, !dm.hasDropOffTrough else { return nil }
        let cols = 7
        var bestCol = 3
        var lowestDisparity = Double.greatestFiniteMagnitude
        for c in 0..<cols {
            let x1 = 0.08 + Double(c) * (0.84 / Double(cols))
            let x2 = x1 + (0.84 / Double(cols))
            let medDisp = DepthFrameMetrics.regionQuantile(
                grid: dm.normalizedGrid,
                w: dm.gridW,
                h: dm.gridH,
                x1: x1,
                y1: 0.28,
                x2: x2,
                y2: 0.66,
                q: 0.50
            )
            if medDisp < lowestDisparity {
                lowestDisparity = medDisp
                bestCol = c
            }
        }
        // Only emit an open-path beacon if that corridor is genuinely open (disparity meaningfully lower than near floor)
        guard lowestDisparity < max(0.45, dm.floorNear50 * 0.78) else { return nil }
        let centerNorm = (Double(bestCol) + 0.5) / Double(cols) // [0..1]
        let pan = Float(max(-0.90, min(0.90, (centerNorm - 0.5) * 2.1)))
        let centered = Float(max(0.0, min(1.0, 1.0 - abs(centerNorm - 0.5) / 0.42)))
        let estOpenMeters = max(1.2, min(4.5, 0.95 / max(0.18, lowestDisparity)))
        return FinderTargetMatch(
            targetKey: "open_path",
            labelSv: "öppningen",
            pan: pan,
            centeredness: centered,
            distanceM: estOpenMeters,
            confidence: 0.85,
            timestamp: timestamp
        )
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
                    isNamedSafetyHazard: tr.profile.isNamedSafetyHazard && spokenLabel != "Hinder",
                    isDoorClass: tr.profile.isDoorClass,
                    isStairClass: tr.profile.isStairClass,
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

    // MARK: - Universal 46-Class World-Scale Safety Catalog (v0.5.8 YOLOE-11s + COCO Backward-Compatible)
    // - `isNamedSafetyHazard = true`: Doors, half-open door leaves, glass doors, elevator doors, stairs, escalators,
    //   poles/pillars/bollards/railings, and moving people/animals/vehicles -> ALWAYS spoken by name locally!
    // - `isNamedSafetyHazard = false`: Generic static volume obstacles (chairs, tables, beds, counters, cabinets,
    //   shopping carts, trash cans, suitcases/hampers) -> crisp 0.35s "Stanna!" when Gemini Live is online so the cloud
    //   names the exact object 0.5s later without guessing "Resväska", and full Swedish label when offline!
    // - "refrigerator", "sink", "tv", "laptop", "cup", "bottle", "door handle", etc. return `nil` here (isolated to Ljudfyr).

    private static func profileFor(className rawName: String) -> ClassProfile? {
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        switch name {
        // 1. Universal Doors & Vertical Portals (isNamedSafetyHazard: true, isDoorClass: true)
        case "door":
            return ClassProfile(canonicalKey: "door", labelSv: "Dörr", nominalHeightM: 2.02, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: true, isStairClass: false, specificity: 4)
        case "open door":
            return ClassProfile(canonicalKey: "open_door", labelSv: "Dörrblad", nominalHeightM: 2.02, minConfidence: 0.36, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: true, isStairClass: false, specificity: 4)
        case "glass door":
            return ClassProfile(canonicalKey: "glass_door", labelSv: "Glasdörr", nominalHeightM: 2.05, minConfidence: 0.36, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: true, isStairClass: false, specificity: 4)
        case "elevator door":
            return ClassProfile(canonicalKey: "elevator_door", labelSv: "Hissdörr", nominalHeightM: 2.05, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: true, isStairClass: false, specificity: 4)

        // 2. Universal Stairs & Escalators (isNamedSafetyHazard: true, isStairClass: true; direction fused with 3D-depth in Layer 3)
        case "stairs":
            return ClassProfile(canonicalKey: "stairs", labelSv: "Trappa", nominalHeightM: 1.35, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: true, specificity: 4)
        case "escalator":
            return ClassProfile(canonicalKey: "escalator", labelSv: "Rulltrappa", nominalHeightM: 1.55, minConfidence: 0.40, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: true, specificity: 4)

        // 3. Narrow Vertical Poles, Pillars, Bollards, Signs & Railings (isNamedSafetyHazard: true)
        case "pole":
            return ClassProfile(canonicalKey: "pole", labelSv: "Stolpe", nominalHeightM: 1.85, minConfidence: 0.36, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "pillar":
            return ClassProfile(canonicalKey: "pillar", labelSv: "Pelare", nominalHeightM: 2.20, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "bollard":
            return ClassProfile(canonicalKey: "pole", labelSv: "Stolpe", nominalHeightM: 0.92, minConfidence: 0.38, minNamedConfidence: 0.44, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "street sign", "stop sign":
            return ClassProfile(canonicalKey: "pole", labelSv: "Stolpe", nominalHeightM: 1.50, minConfidence: 0.40, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "fire hydrant", "parking meter":
            return ClassProfile(canonicalKey: "pole", labelSv: "Stolpe", nominalHeightM: 1.15, minConfidence: 0.42, minNamedConfidence: 0.46, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "railing":
            return ClassProfile(canonicalKey: "railing", labelSv: "Räcke", nominalHeightM: 0.98, minConfidence: 0.42, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "traffic light":
            return ClassProfile(canonicalKey: "traffic_light", labelSv: "Trafikljus", nominalHeightM: 1.20, minConfidence: 0.45, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)

        // 4. Moving People, Animals, Mobility Aids & Vehicles (isNamedSafetyHazard: true)
        case "person":
            return ClassProfile(canonicalKey: "person", labelSv: "Person", nominalHeightM: 1.68, minConfidence: 0.48, minNamedConfidence: 0.52, isMovingActor: true, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "dog":
            return ClassProfile(canonicalKey: "dog", labelSv: "Hund", nominalHeightM: 0.55, minConfidence: 0.72, minNamedConfidence: 0.76, isMovingActor: true, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "cat":
            return ClassProfile(canonicalKey: "cat", labelSv: "Katt", nominalHeightM: 0.30, minConfidence: 0.70, minNamedConfidence: 0.74, isMovingActor: true, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "horse":
            return ClassProfile(canonicalKey: "horse", labelSv: "Häst", nominalHeightM: 1.65, minConfidence: 0.58, minNamedConfidence: 0.62, isMovingActor: true, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "stroller":
            return ClassProfile(canonicalKey: "stroller", labelSv: "Barnvagn", nominalHeightM: 1.02, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: true, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "wheelchair":
            return ClassProfile(canonicalKey: "wheelchair", labelSv: "Rullstol", nominalHeightM: 1.08, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: true, isVehicle: false, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "bicycle":
            return ClassProfile(canonicalKey: "bicycle", labelSv: "Cykel", nominalHeightM: 1.05, minConfidence: 0.50, minNamedConfidence: 0.54, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "electric scooter":
            return ClassProfile(canonicalKey: "electric_scooter", labelSv: "Elsparkcykel", nominalHeightM: 1.12, minConfidence: 0.46, minNamedConfidence: 0.52, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "skateboard":
            return ClassProfile(canonicalKey: "skateboard", labelSv: "Sparkcykel", nominalHeightM: 0.95, minConfidence: 0.48, minNamedConfidence: 0.52, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "motorcycle":
            return ClassProfile(canonicalKey: "motorcycle", labelSv: "Motorcykel", nominalHeightM: 1.15, minConfidence: 0.50, minNamedConfidence: 0.54, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "car":
            return ClassProfile(canonicalKey: "car", labelSv: "Bil", nominalHeightM: 1.48, minConfidence: 0.50, minNamedConfidence: 0.54, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "bus":
            return ClassProfile(canonicalKey: "bus", labelSv: "Buss", nominalHeightM: 2.85, minConfidence: 0.50, minNamedConfidence: 0.54, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "truck":
            return ClassProfile(canonicalKey: "truck", labelSv: "Lastbil", nominalHeightM: 2.55, minConfidence: 0.50, minNamedConfidence: 0.54, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)
        case "train":
            return ClassProfile(canonicalKey: "train", labelSv: "Tåg", nominalHeightM: 3.05, minConfidence: 0.52, minNamedConfidence: 0.56, isMovingActor: true, isVehicle: true, isStaticFurniture: false, isNamedSafetyHazard: true, isDoorClass: false, isStairClass: false, specificity: 3)

        // 5. Universal Static Volume Obstacles (isNamedSafetyHazard: false -> crisp "Stanna!" online, named offline)
        case "chair":
            return ClassProfile(canonicalKey: "chair", labelSv: "Stol", nominalHeightM: 0.82, minConfidence: 0.34, minNamedConfidence: 0.40, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "couch":
            return ClassProfile(canonicalKey: "couch", labelSv: "Soffa", nominalHeightM: 0.85, minConfidence: 0.36, minNamedConfidence: 0.42, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "bench":
            return ClassProfile(canonicalKey: "bench", labelSv: "Bänk", nominalHeightM: 0.78, minConfidence: 0.52, minNamedConfidence: 0.56, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "dining table":
            return ClassProfile(canonicalKey: "table", labelSv: "Bord", nominalHeightM: 0.74, minConfidence: 0.48, minNamedConfidence: 0.52, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "counter":
            return ClassProfile(canonicalKey: "counter", labelSv: "Disk", nominalHeightM: 0.90, minConfidence: 0.46, minNamedConfidence: 0.52, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "bed":
            return ClassProfile(canonicalKey: "bed", labelSv: "Säng", nominalHeightM: 0.62, minConfidence: 0.48, minNamedConfidence: 0.52, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "cabinet":
            return ClassProfile(canonicalKey: "cabinet", labelSv: "Skåp", nominalHeightM: 1.40, minConfidence: 0.48, minNamedConfidence: 0.54, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "shopping cart":
            return ClassProfile(canonicalKey: "shopping_cart", labelSv: "Kundvagn", nominalHeightM: 0.98, minConfidence: 0.44, minNamedConfidence: 0.50, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "trash can":
            return ClassProfile(canonicalKey: "trash_can", labelSv: "Soptunna", nominalHeightM: 0.82, minConfidence: 0.46, minNamedConfidence: 0.52, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "suitcase":
            // Mapped to neutral "Hinder" even offline (and crisp "Stanna!" online) so bathroom laundry hampers NEVER say "Resväska"!
            return ClassProfile(canonicalKey: "suitcase", labelSv: "Hinder", nominalHeightM: 0.65, minConfidence: 0.50, minNamedConfidence: 0.54, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 1)
        case "oven":
            return ClassProfile(canonicalKey: "oven", labelSv: "Spis", nominalHeightM: 0.88, minConfidence: 0.42, minNamedConfidence: 0.48, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
        case "potted plant":
            return ClassProfile(canonicalKey: "plant", labelSv: "Krukväxt", nominalHeightM: 0.58, minConfidence: 0.54, minNamedConfidence: 0.58, isMovingActor: false, isVehicle: false, isStaticFurniture: true, isNamedSafetyHazard: false, isDoorClass: false, isStairClass: false, specificity: 2)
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

    // MARK: - Zero-GPU-Queue CPU SIMD Letterbox & Visual Motion / Finger Occlusion Detector

    private struct LetterboxNormGeometry {
        let padXNorm: Double
        let padYNorm: Double
        let drawWNorm: Double
        let drawHNorm: Double
    }

    /// Scales a non-planar `32BGRA` landscape camera buffer via CPU SIMD (`vImageScale_ARGB8888`) and rotates 90° clockwise
    /// into upright portrait inside `dstLetterboxBuffer` (`384x384` `#727272` gray letterbox) in ~0.3 ms on A15 CPU.
    /// Completely eliminates Metal GPU queue stalls behind `DepthAnythingV2SmallF16` (~215 ms GPU) so `YOLO11s` runs
    /// uninterrupted on the Apple Neural Engine at full 28–30 FPS!
    private func renderUprightLetterboxCpu(
        srcPixelBuffer: CVPixelBuffer,
        dstLetterboxBuffer: CVPixelBuffer,
        sampleVisualGrid: Bool
    ) -> LetterboxNormGeometry? {
        guard !CVPixelBufferIsPlanar(srcPixelBuffer),
              !CVPixelBufferIsPlanar(dstLetterboxBuffer),
              CVPixelBufferGetPixelFormatType(srcPixelBuffer) == kCVPixelFormatType_32BGRA,
              CVPixelBufferGetPixelFormatType(dstLetterboxBuffer) == kCVPixelFormatType_32BGRA else {
            return nil
        }

        let rawW = CVPixelBufferGetWidth(srcPixelBuffer)
        let rawH = CVPixelBufferGetHeight(srcPixelBuffer)
        let canvasDim = Self.yoloInputSize
        guard rawW > 0, rawH > 0,
              CVPixelBufferGetWidth(dstLetterboxBuffer) == canvasDim,
              CVPixelBufferGetHeight(dstLetterboxBuffer) == canvasDim else {
            return nil
        }

        // Upright portrait dimensions after 90° clockwise rotation (.right): width = rawH, height = rawW
        let upW = Double(rawH)
        let upH = Double(rawW)
        let scale = min(Double(canvasDim) / upW, Double(canvasDim) / upH)
        let scaledW = max(1, min(canvasDim, Int((Double(rawW) * scale).rounded())))
        let scaledH = max(1, min(canvasDim, Int((Double(rawH) * scale).rounded())))
        let drawW = scaledH
        let drawH = scaledW
        let padX = (canvasDim - drawW) / 2
        let padY = (canvasDim - drawH) / 2

        let scratchPixelsNeeded = scaledW * scaledH
        if scaledLandscapeScratch.count < scratchPixelsNeeded {
            scaledLandscapeScratch = [UInt32](repeating: 0, count: scratchPixelsNeeded)
        }

        guard CVPixelBufferLockBaseAddress(srcPixelBuffer, .readOnly) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(srcPixelBuffer, .readOnly) }

        guard CVPixelBufferLockBaseAddress(dstLetterboxBuffer, []) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(dstLetterboxBuffer, []) }

        guard let srcBase = CVPixelBufferGetBaseAddress(srcPixelBuffer),
              let dstBase = CVPixelBufferGetBaseAddress(dstLetterboxBuffer) else {
            return nil
        }

        let srcRowBytes = CVPixelBufferGetBytesPerRow(srcPixelBuffer)
        let dstRowBytes = CVPixelBufferGetBytesPerRow(dstLetterboxBuffer)
        guard srcRowBytes >= rawW * 4, dstRowBytes >= canvasDim * 4, dstRowBytes % 4 == 0 else {
            return nil
        }

        let scaleErr: vImage_Error = scaledLandscapeScratch.withUnsafeMutableBytes { scratchRaw in
            guard let scratchBase = scratchRaw.baseAddress else { return kvImageNullPointerArgument }
            var srcVImg = vImage_Buffer(
                data: srcBase,
                height: vImagePixelCount(rawH),
                width: vImagePixelCount(rawW),
                rowBytes: srcRowBytes
            )
            var dstVImg = vImage_Buffer(
                data: scratchBase,
                height: vImagePixelCount(scaledH),
                width: vImagePixelCount(scaledW),
                rowBytes: scaledW * 4
            )
            return vImageScale_ARGB8888(&srcVImg, &dstVImg, nil, vImage_Flags(kvImageNoFlags))
        }
        guard scaleErr == kvImageNoError else {
            return nil
        }

        // Standard YOLO neutral gray #727272 (B=114, G=114, R=114, A=255) in little-endian 32BGRA
        let grayPx = UInt32(littleEndian: 0xFF727272)
        let dstStrideU32 = dstRowBytes / 4
        let dstU32 = dstBase.assumingMemoryBound(to: UInt32.self)

        if padY > 0 {
            for r in 0..<padY {
                let rowStart = r * dstStrideU32
                for c in 0..<canvasDim {
                    dstU32[rowStart + c] = grayPx
                }
            }
        }
        if padY + drawH < canvasDim {
            for r in (padY + drawH)..<canvasDim {
                let rowStart = r * dstStrideU32
                for c in 0..<canvasDim {
                    dstU32[rowStart + c] = grayPx
                }
            }
        }
        if padX > 0 || (padX + drawW) < canvasDim {
            for r in padY..<(padY + drawH) {
                let rowStart = r * dstStrideU32
                if padX > 0 {
                    for c in 0..<padX {
                        dstU32[rowStart + c] = grayPx
                    }
                }
                if padX + drawW < canvasDim {
                    for c in (padX + drawW)..<canvasDim {
                        dstU32[rowStart + c] = grayPx
                    }
                }
            }
        }

        // 90° clockwise rotation (.right): landscape (sc, sr) -> upright (col = padX + scaledH - 1 - sr, row = padY + sc)
        scaledLandscapeScratch.withUnsafeBufferPointer { srcU32 in
            for sr in 0..<scaledH {
                let srcRowOff = sr * scaledW
                let dstCol = padX + (scaledH - 1 - sr)
                for sc in 0..<scaledW {
                    let dstRow = padY + sc
                    dstU32[dstRow * dstStrideU32 + dstCol] = srcU32[srcRowOff + sc]
                }
            }
        }

        // Every 6th frame, sample 48x36 top-down RGBA8 grid (2x2 box-averaged) directly from L1/L2 cache with zero GPU work
        if sampleVisualGrid {
            let gw = Self.gridW
            let gh = Self.gridH
            let dW = Double(drawW)
            let dH = Double(drawH)
            for gy in 0..<gh {
                let sy0 = padY + min(drawH - 1, max(0, Int(((Double(gy) + 0.25) * dH / Double(gh)).rounded(.down))))
                let sy1 = padY + min(drawH - 1, max(0, Int(((Double(gy) + 0.75) * dH / Double(gh)).rounded(.down))))
                let row0Off = sy0 * dstStrideU32
                let row1Off = sy1 * dstStrideU32
                let outRowOff = gy * gw
                for gx in 0..<gw {
                    let sx0 = padX + min(drawW - 1, max(0, Int(((Double(gx) + 0.25) * dW / Double(gw)).rounded(.down))))
                    let sx1 = padX + min(drawW - 1, max(0, Int(((Double(gx) + 0.75) * dW / Double(gw)).rounded(.down))))

                    let p00 = UInt32(littleEndian: dstU32[row0Off + sx0])
                    let p01 = UInt32(littleEndian: dstU32[row0Off + sx1])
                    let p10 = UInt32(littleEndian: dstU32[row1Off + sx0])
                    let p11 = UInt32(littleEndian: dstU32[row1Off + sx1])

                    let bSum = Int(p00 & 0xFF) + Int(p01 & 0xFF) + Int(p10 & 0xFF) + Int(p11 & 0xFF)
                    let gSum = Int((p00 >> 8) & 0xFF) + Int((p01 >> 8) & 0xFF) + Int((p10 >> 8) & 0xFF) + Int((p11 >> 8) & 0xFF)
                    let rSum = Int((p00 >> 16) & 0xFF) + Int((p01 >> 16) & 0xFF) + Int((p10 >> 16) & 0xFF) + Int((p11 >> 16) & 0xFF)

                    let outP = (outRowOff + gx) * 4
                    barrierRgbaScratch[outP] = UInt8((rSum + 2) >> 2)
                    barrierRgbaScratch[outP + 1] = UInt8((gSum + 2) >> 2)
                    barrierRgbaScratch[outP + 2] = UInt8((bSum + 2) >> 2)
                    barrierRgbaScratch[outP + 3] = 255
                }
            }
        }

        let cDim = Double(canvasDim)
        return LetterboxNormGeometry(
            padXNorm: Double(padX) / cDim,
            padYNorm: Double(padY) / cDim,
            drawWNorm: max(0.05, Double(drawW) / cDim),
            drawHNorm: max(0.05, Double(drawH) / cDim)
        )
    }

    private func renderVisualGridFallbackCi(
        upright: CIImage,
        srcW: CGFloat,
        srcH: CGFloat
    ) {
        let gw = Self.gridW
        let gh = Self.gridH
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: CGFloat(gw) / srcW, y: CGFloat(gh) / srcH))
        barrierRgbaScratch.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            yoloCiContext.render(
                scaled,
                toBitmap: base,
                rowBytes: gw * 4,
                bounds: CGRect(x: 0, y: 0, width: gw, height: gh),
                format: .RGBA8,
                colorSpace: Self.deviceRgbSpace
            )
        }
    }

    private func computeVisualFrameMetricsFromScratch(timestamp: Double) -> VisualFrameMetrics {
        let gw = Self.gridW
        let gh = Self.gridH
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

        // Note: CIContext toBitmap is bottom-up (row 0 = bottom edge of image, row gh-1 = top edge)
        let x1 = Int(Double(gw) * 0.25)
        let x2 = Int(Double(gw) * 0.75)
        let y1 = Int(Double(gh) * 0.24)
        let y2 = Int(Double(gh) * 0.72)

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

        // Bottom-strip finger-on-lens detector (lowest 12% of top-down toBitmap buffer: rows gh-botRows ..< gh):
        // A finger touching the lens creates a blurry, warm reddish-pink band (R > G + 16, R > B + 18)
        // with very low edge energy (<= 3.8) while the upper center scene has sharp edges (>= 6.0).
        let botRows = max(3, Int(Double(gh) * 0.12))
        let startBotY = max(0, gh - botRows)
        var botEdgeSum = 0.0
        var botEdgeCnt = 0
        var warmSkinPixels = 0
        var botPixels = 0
        for y in startBotY..<gh {
            let rowOff = y * gw
            for x in 4..<(gw - 4) {
                let p = (rowOff + x) * 4
                let r = Double(barrierRgbaScratch[p])
                let g = Double(barrierRgbaScratch[p + 1])
                let b = Double(barrierRgbaScratch[p + 2])
                if r >= 75.0 && (r - g) >= 16.0 && (r - b) >= 18.0 {
                    warmSkinPixels += 1
                }
                botPixels += 1
                if x + 1 < gw - 4 && y + 1 < gh {
                    let v = Double(luma[rowOff + x])
                    let gx = abs(Double(luma[rowOff + x + 1]) - v)
                    let gy = abs(Double(luma[(y + 1) * gw + x]) - v)
                    botEdgeSum += (gx + gy) * 0.5
                    botEdgeCnt += 1
                }
            }
        }
        let botEdge = botEdgeCnt > 0 ? botEdgeSum / Double(botEdgeCnt) : 99.0
        let warmSkinRatio = botPixels > 0 ? Double(warmSkinPixels) / Double(botPixels) : 0.0
        let bottomLensOccludedByFinger = !isDarkOrBlocked
            && cEdge >= 6.0
            && botEdge <= 3.8
            && warmSkinRatio >= 0.58

        return VisualFrameMetrics(
            visualMotionPercent: (motionPct * 10.0).rounded() / 10.0,
            centerEdgeEnergy: (cEdge * 100.0).rounded() / 100.0,
            centerLumaStd: (cStd * 100.0).rounded() / 100.0,
            centerMeanLuma: cMean.rounded(),
            isDarkOrBlocked: isDarkOrBlocked,
            bottomLensOccludedByFinger: bottomLensOccludedByFinger,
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

    /// Synchronously copies a non-planar 32BGRA camera CVPixelBuffer into a private reusable IOSurface buffer
    /// (<0.15 ms on A15) so AVCaptureVideoDataOutput's pixel buffer is returned to the camera pool immediately
    /// instead of being held for ~195 ms during asynchronous Metal GPU 3D-depth inference.
    private func copyCameraBufferForDepth(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src)
        let h = CVPixelBufferGetHeight(src)
        let fmt = CVPixelBufferGetPixelFormatType(src)
        guard w > 0, h > 0, !CVPixelBufferIsPlanar(src) else { return nil }

        if depthSourceCopyBuffer == nil
            || CVPixelBufferGetWidth(depthSourceCopyBuffer!) != w
            || CVPixelBufferGetHeight(depthSourceCopyBuffer!) != h
            || CVPixelBufferGetPixelFormatType(depthSourceCopyBuffer!) != fmt {
            var newBuf: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:]
            ]
            let status = CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt, attrs as CFDictionary, &newBuf)
            guard status == kCVReturnSuccess else { return nil }
            depthSourceCopyBuffer = newBuf
        }

        guard let dst = depthSourceCopyBuffer else { return nil }
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(dst, [])
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
        }

        guard let srcBase = CVPixelBufferGetBaseAddress(src),
              let dstBase = CVPixelBufferGetBaseAddress(dst)
        else { return nil }

        let srcBpr = CVPixelBufferGetBytesPerRow(src)
        let dstBpr = CVPixelBufferGetBytesPerRow(dst)
        if srcBpr == dstBpr {
            memcpy(dstBase, srcBase, srcBpr * h)
        } else {
            let rowBytes = min(srcBpr, dstBpr)
            for y in 0..<h {
                memcpy(dstBase.advanced(by: y * dstBpr), srcBase.advanced(by: y * srcBpr), rowBytes)
            }
        }
        return dst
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
        let dMs = depthInferEmaMs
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
            depthAvgInferMs: (dMs * 10).rounded() / 10,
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

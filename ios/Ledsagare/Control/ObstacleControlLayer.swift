import CoreGraphics
import Foundation
import QuartzCore

/// 50 Hz local motion sample from CoreMotion (signed vertical acceleration in m/s², tilt, gyro yaw, compass).
struct MotionReading: Sendable {
    let pitchDeg: Double
    /// Sideways portrait roll in degrees (+ = tilted right, - = tilted left, 0 = held level sideways).
    let rollDeg: Double
    /// Signed vertical linear acceleration projected along gravity (in m/s²), for sinusoidal step detection.
    let signedVerticalAccelMps2: Double
    /// |gravity.z| / |gravity| (near 1.0 when phone lies flat on a table or points straight down/up).
    let gravityZRatio: Double
    /// World-vertical yaw rotation rate in degrees/sec (positive = turning left, negative = turning right).
    let yawRateDegPerSec: Double
    /// Compass heading in degrees (0...360) if available, else -1.
    let headingDeg: Double
    let timestamp: Double
}

enum UserMotionState: String, Sendable {
    case standing
    case walking
    case turning
}

/// Snapshot of Layer 3 estimated user walking kinematics.
struct MotionEstimate: Sendable {
    let state: UserMotionState
    let walkingSpeedMps: Double
    let cadenceStepsPerSec: Double
    let totalSteps: Int
    let yawRateDegPerSec: Double
    let headingDeg: Double
    let pitchDeg: Double
    let rollDeg: Double
    let isCameraAimedForward: Bool
    /// Incremented whenever the user completes a significant >= 60° (90°/180°) turn so tracks reset cleanly.
    let turnResetCount: Int
    /// Last completed significant turn angle in degrees (signed: + left, - right).
    let lastCompletedTurnDeg: Double
    /// Incremented whenever the user pans/aims the camera (28°..59° yaw pan or >= 18° pitch-up horizon scan) and holds steady,
    /// triggering responsive outdoor/indoor camera-aim descriptions even when standing still!
    let aimExploreCount: Int
}

/// Actionable decision emitted by Layer 3 Control Layer.
struct ControlDecision: Sendable {
    enum Level: Int, Sendable {
        case none = 0
        case info = 1
        case caution = 2
        case acuteStop = 3
    }

    let level: Level
    let spokenMessage: String?
    let obstacleLabelSv: String?
    let sourceTag: String? // "c" = YOLO11s, "d" = 3D Depth, "v" = visual fallback
    let directionSv: String?
    let distanceM: Double?
    let timeToCollisionSec: Double?
    let confidence: Double?
    let shouldSpeakNow: Bool
    let shouldWarnFingerOnLens: Bool
    let safetyNoticeMessage: String?
    let didPassDoorway: Bool
    /// `true` = dark unlit room detected (turn on gentle torch), `false` = bright daylight/lit room returned (turn off auto-torch), `nil` = no change.
    let torchRequest: Bool?

    init(
        level: Level,
        spokenMessage: String?,
        obstacleLabelSv: String?,
        sourceTag: String?,
        directionSv: String?,
        distanceM: Double?,
        timeToCollisionSec: Double?,
        confidence: Double?,
        shouldSpeakNow: Bool,
        shouldWarnFingerOnLens: Bool = false,
        safetyNoticeMessage: String? = nil,
        didPassDoorway: Bool = false,
        torchRequest: Bool? = nil
    ) {
        self.level = level
        self.spokenMessage = spokenMessage
        self.obstacleLabelSv = obstacleLabelSv
        self.sourceTag = sourceTag
        self.directionSv = directionSv
        self.distanceM = distanceM
        self.timeToCollisionSec = timeToCollisionSec
        self.confidence = confidence
        self.shouldSpeakNow = shouldSpeakNow
        self.shouldWarnFingerOnLens = shouldWarnFingerOnLens
        self.safetyNoticeMessage = safetyNoticeMessage
        self.didPassDoorway = didPassDoorway
        self.torchRequest = torchRequest
    }
}

/// Layer 3 ("Beslutsfattaren"): 100% offline motion estimator and Time-to-Collision safety controller.
/// Fuses:
/// - 50 Hz CoreMotion signed vertical sinusoidal footstep detection (-0.24 / +0.42 m/s²), NEVER raw integration.
/// - 25 FPS YOLO11s-416 raw-confidence object tracking + optical Tau-margin TTC.
/// - 5 Hz Apple DepthAnythingV2SmallF16 3D depth for closed doors, walls, dressers, counters, stairs DOWN/UP,
///   AND per-box 3D depth floor-rug rejection (kills false "Säng" alerts on flat hallway/living-room carpets!).
/// - Strict standing-still silence, hysteresis locks, and anti-repeat spatial memory.
final class ObstacleControlLayer {
    private struct TrackMemory {
        var stopStreak: Int = 0
        var cautionStreak: Int = 0
        var clearStreak: Int = 0
        var riskState: Int = 0 // 0 = clear, 1 = caution, 2 = stop
        var cautionWarnedAt: Double = 0
        var stopWarnedAt: Double = 0
        var warnedScale: Double = 0
        var warnedMeters: Double = 99
        var lastTouchedAt: Double = 0
    }

    private struct StoppedStaticRegion {
        let box: CGRect
        let minMeters: Double
        let at: Double
    }

    private static let kitchenContextClasses: Set<String> = [
        "table", "counter", "oven", "chair", "couch", "bed"
    ]

    // Signed vertical step-wave thresholds (in m/s², verified on Lars's iPhone 13 mini)
    private let stepArmThresholdMps2: Double = -0.24
    private let stepTriggerThresholdMps2: Double = 0.42
    private let minStepIntervalSec: Double = 0.335
    private let stepWindowSec: Double = 3.2

    // Global audio pacing (v0.5.6: protects Gemini Live room descriptions from rapid side-furniture interruptions)
    private let globalStopCooldownSec: Double = 3.2
    private let postStopCautionGraceSec: Double = 4.8
    private let globalCautionCooldownSec: Double = 4.6
    private let startupStaticGraceSec: Double = 1.6

    private let lock = NSLock()

    // Gait detector state
    private var lastMotionTime: Double = 0
    private var vertSmoothMps2: Double = 0
    private var vertStepArmed = true
    private var recentVertSqWindow: [(t: Double, vSq: Double)] = []
    private var vertEnergyRms: Double = 0
    private var lastStepTime: Double = 0
    private var recentStepTimes: [Double] = []
    private var totalSteps = 0
    private var lastRealWalkTime: Double = 0
    private var lastTurnTime: Double = 0
    private var currentState: UserMotionState = .standing
    private var walkingSpeedMps: Double = 0
    private var cadenceHz: Double = 0

    // Attitude / tilt / 90° & 180° turn tracker / camera-aim exploration pan tracker / camera-aimed guard
    private var smoothedYawRateDegPerSec: Double = 0
    private var turnAccumDeg: Double = 0
    private var turnQuietSince: Double = 0
    private var postTurnSettleUntil: Double = 0
    private var turnResetCount: Int = 0
    private var lastCompletedTurnDeg: Double = 0
    private var aimAccumDeg: Double = 0
    private var aimQuietSince: Double = 0
    private var aimExploreCount: Int = 0
    private var lastAimBaselinePitchDeg: Double = -999
    private var pitchLiftSteadySince: Double = 0
    private var lastAimOrTurnTriggeredAt: Double = 0
    private var latestHeadingDeg: Double = -1
    private var latestPitchDeg: Double = 0
    private var latestRollDeg: Double = 0
    private var prevPitchDeg: Double = -999
    private var smoothedPitchRateDegPerSec: Double = 0
    private var isCameraAimedForward = true
    private var tiltChangeSince: Double = 0

    // Visual motion & flat wall/door backup state (only active when 3D depth is unavailable/stale)
    private var latestVisualMotionPercent: Double = 0
    private var visualBarrierStreak = 0
    private var visualBarrierClearStreak = 0
    private var visualBarrierLocked = false
    private var visualBarrierWarnedAt: Double = 0

    // 3D Depth (DepthAnythingV2SmallF16) state & hysteresis locks
    private var latestDepth: DepthFrameMetrics?
    private var latestDepthTime: Double = 0
    private var depthDropStreak = 0
    private var depthDropClearStreak = 0
    private var depthDropLocked = false
    private var depthDropWarnedAt: Double = 0
    private var depthUpStairStreak = 0
    private var depthUpStairClearStreak = 0
    private var depthUpStairLocked = false
    private var depthUpStairWarnedAt: Double = 0
    private var depthPoleStreak = 0
    private var depthPoleClearStreak = 0
    private var depthPoleLocked = false
    private var depthPoleWarnedAt: Double = 0
    private var depthDoorLeafStreak = 0
    private var depthDoorLeafClearStreak = 0
    private var depthDoorLeafLocked = false
    private var depthDoorLeafWarnedAt: Double = 0
    private var depthBarrierStreak = 0
    private var depthBarrierClearStreak = 0
    private var depthBarrierLocked = false
    private var depthBarrierWarnedAt: Double = 0
    private var depthCautionStreak = 0
    private var depthCautionClearStreak = 0
    private var depthCautionLocked = false
    private var depthCautionWarnedAt: Double = 0
    private var lastKitchenContextTime: Double = 0
    private var fingerOcclusionStreak = 0
    private var lastFingerWarnedAt: Double = 0
    private var blockedLensStreak = 0
    private var lastBlockedLensWarnedAt: Double = 0
    private var aimDownWalkSince: Double = 0
    private var lastAimForwardWarnedAt: Double = 0
    private var pendingAimForwardNotice = false
    private var doorwayJambStreak = 0
    private var armedDoorwayExitUntil: Double = 0
    private var lastDoorwayTriggeredAt: Double = 0
    private var darkRoomStreak = 0
    private var brightRoomStreak = 0
    private var lastAutoTorchChangedAt: Double = 0
    private var recentCloudDownwardStairHintUntil: Double = 0

    // Per-track hysteresis & anti-repeat state
    private var sessionStartTime: Double = 0
    private var trackMemory: [Int: TrackMemory] = [:]
    private var lastStoppedStaticRegion: StoppedStaticRegion?
    private var lastGlobalStopTime: Double = 0
    private var lastGlobalCautionTime: Double = 0
    private var lastWarningLabelSv: String?
    private var lastWarningDirectionEn: String = "center"
    private var lastWarningAt: Double = 0

    func reset() {
        lock.lock()
        defer { lock.unlock() }
        lastMotionTime = 0
        vertSmoothMps2 = 0
        vertStepArmed = true
        recentVertSqWindow.removeAll(keepingCapacity: true)
        vertEnergyRms = 0
        lastStepTime = 0
        recentStepTimes.removeAll(keepingCapacity: true)
        totalSteps = 0
        lastRealWalkTime = 0
        lastTurnTime = 0
        currentState = .standing
        walkingSpeedMps = 0
        cadenceHz = 0
        smoothedYawRateDegPerSec = 0
        turnAccumDeg = 0
        turnQuietSince = 0
        postTurnSettleUntil = 0
        turnResetCount = 0
        lastCompletedTurnDeg = 0
        aimAccumDeg = 0
        aimQuietSince = 0
        aimExploreCount = 0
        lastAimBaselinePitchDeg = -999
        pitchLiftSteadySince = 0
        lastAimOrTurnTriggeredAt = 0
        latestHeadingDeg = -1
        latestPitchDeg = 0
        latestRollDeg = 0
        prevPitchDeg = -999
        smoothedPitchRateDegPerSec = 0
        isCameraAimedForward = true
        tiltChangeSince = 0
        latestVisualMotionPercent = 0
        visualBarrierStreak = 0
        visualBarrierClearStreak = 0
        visualBarrierLocked = false
        visualBarrierWarnedAt = 0
        latestDepth = nil
        latestDepthTime = 0
        depthDropStreak = 0
        depthDropClearStreak = 0
        depthDropLocked = false
        depthDropWarnedAt = 0
        depthUpStairStreak = 0
        depthUpStairClearStreak = 0
        depthUpStairLocked = false
        depthUpStairWarnedAt = 0
        depthPoleStreak = 0
        depthPoleClearStreak = 0
        depthPoleLocked = false
        depthPoleWarnedAt = 0
        depthDoorLeafStreak = 0
        depthDoorLeafClearStreak = 0
        depthDoorLeafLocked = false
        depthDoorLeafWarnedAt = 0
        depthBarrierStreak = 0
        depthBarrierClearStreak = 0
        depthBarrierLocked = false
        depthBarrierWarnedAt = 0
        depthCautionStreak = 0
        depthCautionClearStreak = 0
        depthCautionLocked = false
        depthCautionWarnedAt = 0
        lastKitchenContextTime = 0
        fingerOcclusionStreak = 0
        lastFingerWarnedAt = 0
        blockedLensStreak = 0
        lastBlockedLensWarnedAt = 0
        aimDownWalkSince = 0
        lastAimForwardWarnedAt = 0
        pendingAimForwardNotice = false
        doorwayJambStreak = 0
        armedDoorwayExitUntil = 0
        lastDoorwayTriggeredAt = 0
        darkRoomStreak = 0
        brightRoomStreak = 0
        lastAutoTorchChangedAt = 0
        recentCloudDownwardStairHintUntil = 0
        sessionStartTime = CACurrentMediaTime()
        trackMemory.removeAll(keepingCapacity: true)
        lastStoppedStaticRegion = nil
        lastGlobalStopTime = 0
        lastGlobalCautionTime = 0
        lastWarningLabelSv = nil
        lastWarningDirectionEn = "center"
        lastWarningAt = 0
    }

    /// Records a 4.5s semantic hint when Layer 1 confirms a downward staircase right ahead,
    /// allowing enclosed L-shaped winder stairwells (walk snap-178) to speak "Stanna! Trappa nedåt!" with 3-pulse stair haptics
    /// while keeping the stop trigger itself 100% local and offline.
    func noteCloudDownwardStairHint(now: Double = CACurrentMediaTime()) {
        lock.lock()
        recentCloudDownwardStairHintUntil = now + 4.5
        lock.unlock()
    }

    /// Compact 3D depth telemetry readout for full diagnostic visibility.
    func latestDepthSummary() -> String {
        lock.lock()
        defer { lock.unlock() }
        guard let d = latestDepth else { return "ej-djup" }
        return String(
            format: "t2f=%.2f lm2f=%.2f tn=%.2f hv=%.2f pk=%d c2pk=%d dr=%d up=%d pl=%d dl=%d fr=%@ ms=%.0f",
            d.torsoToFloorRatio,
            d.lowMidToFloorRatio,
            d.torsoNorm,
            d.hvEdgeRatio,
            d.stepRowPeaks,
            d.subColTop2Peaks,
            d.hasDropOffTrough ? 1 : 0,
            d.hasRisingStepWall ? 1 : 0,
            d.hasNarrowVerticalPole ? 1 : 0,
            d.hasProtrudingDoorLeaf ? 1 : 0,
            d.freeSide,
            d.depthInferMs
        )
    }

    /// Builds a compact JSON-serializable syncContext matching server.ts formatDynamicSyncCue()
    /// so Layer 1 (Gemini Live) adapts verbosity to walking tempo and avoids repeating local warnings.
    func buildSyncContext(obstacles: [YoloObstacle], now: Double = CACurrentMediaTime()) -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }

        let tempo: String
        if currentState != .walking || walkingSpeedMps < 0.30 {
            tempo = "stationary"
        } else if walkingSpeedMps < 0.72 {
            tempo = "slow"
        } else if walkingSpeedMps >= 1.25 {
            tempo = "fast"
        } else {
            tempo = "normal"
        }

        var ctx: [String: Any] = [
            "tempo": tempo,
            "speedMps": (walkingSpeedMps * 100).rounded() / 100
        ]

        let sortedObs = obstacles
            .filter { $0.estimatedDistanceM <= 4.5 }
            .sorted { $0.estimatedDistanceM < $1.estimatedDistanceM }
            .prefix(3)
        if !sortedObs.isEmpty {
            let obsPayload: [[String: Any]] = sortedObs.map { obs in
                let dir: String
                if obs.centerX < 0.38 {
                    dir = "left"
                } else if obs.centerX > 0.62 {
                    dir = "right"
                } else {
                    dir = "center"
                }
                return [
                    "labelSv": obs.labelSv,
                    "direction": dir,
                    "approxMeters": (obs.estimatedDistanceM * 10).rounded() / 10
                ]
            }
            ctx["obstacles"] = obsPayload
        }

        if let dm = latestDepth, (now - latestDepthTime) <= 2.3 {
            if dm.hasDropOffTrough && dm.effectiveDownPeaks >= 4 {
                ctx["depthHint"] = "möjlig nivåskillnad eller trappa nedåt nära framför"
            } else if dm.hasRisingStepWall && dm.stepRowPeaks >= 4 && dm.hvEdgeRatio >= 1.15 {
                ctx["depthHint"] = "trappa uppåt nära framför"
            } else if dm.hasProtrudingDoorLeaf {
                ctx["depthHint"] = "halvöppen dörr / utstickande dörrblad nära framför"
            } else if dm.hasNarrowVerticalPole {
                ctx["depthHint"] = "smal stolpe rakt fram"
            } else if dm.torsoToFloorRatio >= 0.85 && dm.lowMidToFloorRatio >= 0.88 {
                ctx["depthHint"] = "vägg, dörr eller stort hinder nära rakt fram"
            } else if dm.torsoToFloorRatio < 0.55 && dm.lowMidToFloorRatio < 0.65 {
                ctx["depthHint"] = "fritt närmast rakt fram"
            }
        }

        if let wLabel = lastWarningLabelSv, lastWarningAt > 0, (now - lastWarningAt) <= 10.0 {
            ctx["recentLocalWarning"] = [
                "labelSv": wLabel,
                "direction": lastWarningDirectionEn,
                "ageSec": ((now - lastWarningAt) * 10).rounded() / 10
            ]
        }

        return ctx
    }

    /// Ingests a 50 Hz CoreMotion reading to update signed vertical gait, walking speed, turn state, and tilt guard.
    @discardableResult
    func ingestMotion(_ reading: MotionReading) -> MotionEstimate {
        lock.lock()
        defer { lock.unlock() }

        let now = reading.timestamp
        let dtSec = lastMotionTime > 0 ? max(0.005, min(0.08, now - lastMotionTime)) : 0.02
        lastMotionTime = now

        let rawPitchRate: Double
        if prevPitchDeg > -180.0 {
            rawPitchRate = max(-360.0, min(360.0, (reading.pitchDeg - prevPitchDeg) / dtSec))
        } else {
            rawPitchRate = 0.0
        }
        prevPitchDeg = reading.pitchDeg
        smoothedPitchRateDegPerSec = 0.35 * rawPitchRate + 0.65 * smoothedPitchRateDegPerSec
        let absPitchRate = abs(smoothedPitchRateDegPerSec)

        latestPitchDeg = reading.pitchDeg
        latestRollDeg = reading.rollDeg
        if reading.headingDeg >= 0 {
            latestHeadingDeg = reading.headingDeg
        }

        // Camera aimed forward guard (pause only if phone lies flat on table / pointed >=74° straight down/up)
        if isCameraAimedForward {
            if reading.gravityZRatio >= 0.96 {
                if tiltChangeSince == 0 {
                    tiltChangeSince = now
                } else if now - tiltChangeSince >= 1.2 {
                    isCameraAimedForward = false
                    tiltChangeSince = 0
                    recentStepTimes.removeAll(keepingCapacity: true)
                    currentState = .standing
                    walkingSpeedMps = 0
                    cadenceHz = 0
                }
            } else {
                tiltChangeSince = 0
            }
        } else {
            if reading.gravityZRatio <= 0.87 {
                if tiltChangeSince == 0 {
                    tiltChangeSince = now
                } else if now - tiltChangeSince >= 0.2 {
                    isCameraAimedForward = true
                    tiltChangeSince = 0
                }
            } else {
                tiltChangeSince = 0
            }
        }

        // Gyroscope turn tracker for calm & fast 90° and 180° turns (35–240 deg/s)
        smoothedYawRateDegPerSec = 0.30 * reading.yawRateDegPerSec + 0.70 * smoothedYawRateDegPerSec
        let absYaw = abs(smoothedYawRateDegPerSec)

        if absYaw >= 22.0 && absYaw <= 280.0 {
            turnQuietSince = 0
            // If turn direction reverses sharply, start fresh turn accumulation in new direction
            if (turnAccumDeg > 15.0 && smoothedYawRateDegPerSec < -28.0)
                || (turnAccumDeg < -15.0 && smoothedYawRateDegPerSec > 28.0) {
                if abs(turnAccumDeg) >= 60.0 {
                    completeSignificantTurnLocked(angleDeg: turnAccumDeg, now: now)
                }
                turnAccumDeg = 0
            }
            turnAccumDeg = max(-220.0, min(220.0, turnAccumDeg + smoothedYawRateDegPerSec * dtSec))
        } else {
            if turnQuietSince == 0 {
                turnQuietSince = now
            } else if now - turnQuietSince >= 0.30 {
                if abs(turnAccumDeg) >= 60.0 {
                    completeSignificantTurnLocked(angleDeg: turnAccumDeg, now: now)
                }
                turnAccumDeg = 0
                turnQuietSince = 0
            }
        }

        // Camera-aim exploration pan & symmetric two-way gyro pitch-tilt detector (v0.6.1):
        // Lets a blind user pan horizontally 28°..59° OR tilt the phone UP or DOWN >= 18° (e.g. down toward a counter/milk carton
        // or up toward the room/street) and hold steady to get a fresh view description without false walking stops!
        if isCameraAimedForward {
            if lastAimBaselinePitchDeg < -180.0 {
                lastAimBaselinePitchDeg = latestPitchDeg
            }

            if absYaw >= 12.0 && absYaw <= 280.0 {
                aimQuietSince = 0
                pitchLiftSteadySince = 0
                if (aimAccumDeg > 12.0 && smoothedYawRateDegPerSec < -18.0)
                    || (aimAccumDeg < -12.0 && smoothedYawRateDegPerSec > 18.0) {
                    aimAccumDeg = 0
                }
                aimAccumDeg = max(-220.0, min(220.0, aimAccumDeg + smoothedYawRateDegPerSec * dtSec))
            } else {
                if aimQuietSince == 0 {
                    aimQuietSince = now
                } else if (now - aimQuietSince) >= 0.42 {
                    let absAim = abs(aimAccumDeg)
                    if absAim >= 28.0 && absAim < 60.0 && (now - lastAimOrTurnTriggeredAt) >= 3.0 {
                        aimExploreCount += 1
                        lastAimOrTurnTriggeredAt = now
                        lastAimBaselinePitchDeg = latestPitchDeg
                        pitchLiftSteadySince = 0
                    }
                    aimAccumDeg = 0
                    aimQuietSince = 0
                }

                // Two-way vertical gyro tilt scan: tilting UP >= +18° OR tilting DOWN <= -18° and holding steady for 0.48s
                let pitchDelta = abs(latestPitchDeg - lastAimBaselinePitchDeg)
                if pitchDelta >= 18.0 && reading.gravityZRatio < 0.94 && absYaw < 14.0 && absPitchRate < 13.0 {
                    if pitchLiftSteadySince == 0 {
                        pitchLiftSteadySince = now
                    } else if (now - pitchLiftSteadySince) >= 0.48 && (now - lastAimOrTurnTriggeredAt) >= 3.4 {
                        aimExploreCount += 1
                        lastAimOrTurnTriggeredAt = now
                        lastAimBaselinePitchDeg = latestPitchDeg
                        pitchLiftSteadySince = 0
                    }
                } else if absPitchRate >= 13.0 || absYaw >= 14.0 {
                    pitchLiftSteadySince = 0
                } else if pitchDelta < 5.0 {
                    pitchLiftSteadySince = 0
                }
            }
        }

        // Trigger active turn on fast pivot (>= 52 deg/s) OR calm sustained 90°/180° turn (>= 28 deg/s after 28° turned)
        if absYaw >= 52.0 || (absYaw >= 28.0 && abs(turnAccumDeg) >= 28.0) {
            lastTurnTime = now
        }

        // Low-pass filter signed vertical acceleration (~3.5 Hz cutoff isolates 1.1–2.4 Hz human walking cadence)
        let alphaLP = min(0.45, max(0.15, dtSec / (0.045 + dtSec)))
        vertSmoothMps2 = vertSmoothMps2 * (1.0 - alphaLP) + reading.signedVerticalAccelMps2 * alphaLP

        // Rolling 1.4s RMS vertical gait energy (evaluated even when phone is lowered flat so we can gently remind walking users)
        recentVertSqWindow.append((t: now, vSq: vertSmoothMps2 * vertSmoothMps2))
        let energyCutoff = now - 1.4
        if let firstValid = recentVertSqWindow.firstIndex(where: { $0.t >= energyCutoff }) {
            if firstValid > 0 {
                recentVertSqWindow.removeFirst(firstValid)
            }
        } else {
            recentVertSqWindow.removeAll(keepingCapacity: true)
        }
        if !recentVertSqWindow.isEmpty {
            let sumSq = recentVertSqWindow.reduce(0.0) { $0 + $1.vSq }
            vertEnergyRms = sqrt(sumSq / Double(recentVertSqWindow.count))
        } else {
            vertEnergyRms = 0
        }

        if !isCameraAimedForward {
            if absYaw < 40.0 && vertEnergyRms >= 0.34 {
                if aimDownWalkSince == 0 {
                    aimDownWalkSince = now
                } else if (now - aimDownWalkSince) >= 2.2 && (now - lastAimForwardWarnedAt) >= 25.0 {
                    lastAimForwardWarnedAt = now
                    aimDownWalkSince = now
                    pendingAimForwardNotice = true
                }
            } else {
                aimDownWalkSince = 0
            }
            return makeEstimateLocked()
        }
        aimDownWalkSince = 0

        // Signed zero-crossing footstep detector (-0.24 / +0.42 m/s²)
        // Suppress hand/arm jolt false steps during rapid vertical camera tilts (>= 24 deg/s) or fast yaw turns (>= 45 deg/s)
        let alreadyWalking = (currentState == .walking)
        let activeVerticalTilt = absPitchRate >= 24.0
        if activeVerticalTilt && !alreadyWalking {
            vertStepArmed = false
            depthBarrierStreak = 0
            depthCautionStreak = 0
            visualBarrierStreak = 0
        } else if !activeVerticalTilt && absYaw < 45.0 {
            if vertSmoothMps2 <= stepArmThresholdMps2 {
                vertStepArmed = true
            }
            if vertStepArmed && vertSmoothMps2 >= stepTriggerThresholdMps2 && (now - lastStepTime) >= minStepIntervalSec {
                let dtStep = now - lastStepTime
                lastStepTime = now
                vertStepArmed = false
                totalSteps += 1
                if recentStepTimes.isEmpty || dtStep <= 1.55 {
                    recentStepTimes.append(now)
                } else {
                    recentStepTimes = [now]
                }
            }
        }

        let stepCutoff = now - stepWindowSec
        recentStepTimes.removeAll { $0 < stepCutoff }

        // v0.6.1 Standing-Still Safe Zone ("Stillastående frizon"):
        // Transitioning from .standing to .walking STRICTLY requires >= 2 real rhythmic footsteps (recentStepTimes.count >= 2).
        // A single arm bump, hand raise, or phone tilt while standing still NEVER triggers .walking or false "Stanna!" alerts!
        let turningNow = (now - lastTurnTime) <= 0.32
        let inPostTurnSettle = now < postTurnSettleUntil
        let recentStepActive = lastStepTime > 0 && (now - lastStepTime) <= 1.20

        let imuWalking = recentStepActive
            && !activeVerticalTilt
            && (vertEnergyRms >= 0.22 || latestVisualMotionPercent >= 9.0)
            && recentStepTimes.count >= 2

        let energeticWalk = alreadyWalking
            && !activeVerticalTilt
            && recentStepTimes.count >= 2
            && vertEnergyRms >= 0.44
            && latestVisualMotionPercent >= 8.5

        let realWalkNow = !turningNow && (imuWalking || energeticWalk)
        if realWalkNow {
            lastRealWalkTime = now
        }

        // Non-recursive 1.10s bridge between strides once ALREADY walking (>= 2 footsteps taken) so slow walkers stay protected mid-stride
        let stepBridgeWalking = alreadyWalking && !turningNow && !inPostTurnSettle && lastRealWalkTime > 0 && (now - lastRealWalkTime) <= 1.10
        let walkingNow = !turningNow && (realWalkNow || stepBridgeWalking)

        if turningNow {
            currentState = .turning
            // Clear partial depth/visual streaks mid-turn so swept walls never accumulate into false stops
            depthBarrierStreak = 0
            depthCautionStreak = 0
            depthDropStreak = 0
            depthUpStairStreak = 0
            depthPoleStreak = 0
            depthDoorLeafStreak = 0
            visualBarrierStreak = 0
            doorwayJambStreak = 0
            armedDoorwayExitUntil = 0
        } else if walkingNow {
            currentState = .walking
        } else {
            currentState = .standing
        }

        // Compute cadence-adaptive forward walking speed in m/s (0.0 when standing/turning)
        var targetSpeed = 0.0
        var newCadence = 0.0
        if currentState == .walking {
            if recentStepTimes.count >= 2 {
                let n = recentStepTimes.count
                let rawSpan = max(0.36, recentStepTimes[n - 1] - recentStepTimes[0])
                let avgInterval = rawSpan / Double(n - 1)
                let sinceLast = max(0.0, now - recentStepTimes[n - 1])
                let trailingExtra = sinceLast > avgInterval * 1.15 ? (sinceLast - avgInterval * 1.15) * 0.85 : 0.0
                let effectiveSpan = max(0.38, rawSpan + trailingExtra)
                let maxCadence = n >= 3 ? 2.55 : 1.82
                newCadence = min(maxCadence, Double(n - 1) / effectiveSpan)
                let strideM = max(0.38, min(0.68, 0.30 + 0.14 * newCadence))
                targetSpeed = newCadence * strideM
            } else if vertEnergyRms >= 0.32 {
                targetSpeed = max(0.48, min(1.05, 0.34 + vertEnergyRms * 0.50))
            } else {
                targetSpeed = 0.50
            }
            targetSpeed = max(0.42, min(1.85, targetSpeed))
        }

        cadenceHz = newCadence
        if targetSpeed == 0 {
            walkingSpeedMps = 0
        } else {
            let alpha = targetSpeed > walkingSpeedMps ? 0.55 : 0.35
            walkingSpeedMps = walkingSpeedMps * (1.0 - alpha) + targetSpeed * alpha
        }

        return makeEstimateLocked()
    }

    func currentMotionEstimate() -> MotionEstimate {
        lock.lock()
        defer { lock.unlock() }
        return makeEstimateLocked()
    }

    /// Evaluates tracked YOLOE-11s obstacles + DepthAnythingV2 3D depth (with 16-Ray Virtual White Cane) + visual backup against real locomotion & TTC.
    func evaluate(
        obstacles: [YoloObstacle],
        visualMetrics: VisualFrameMetrics? = nil,
        depthMetrics: DepthFrameMetrics? = nil,
        isCloudLiveReady: Bool = false,
        now: Double = CACurrentMediaTime()
    ) -> ControlDecision {
        lock.lock()
        defer { lock.unlock() }

        if let vm = visualMetrics {
            latestVisualMotionPercent = vm.visualMotionPercent
        }
        if let dm = depthMetrics {
            latestDepth = dm
            latestDepthTime = now
        }

        // Prune expired track memory (> 12s untouched)
        trackMemory = trackMemory.filter { now - $0.value.lastTouchedAt <= 12.0 }

        guard isCameraAimedForward else {
            visualBarrierStreak = 0
            depthDropStreak = 0
            depthUpStairStreak = 0
            depthPoleStreak = 0
            depthDoorLeafStreak = 0
            depthBarrierStreak = 0
            depthCautionStreak = 0
            doorwayJambStreak = 0
            armedDoorwayExitUntil = 0
            let notice: String? = pendingAimForwardNotice ? "Rikta kameran framåt." : nil
            pendingAimForwardNotice = false
            return ControlDecision(
                level: .none,
                spokenMessage: nil,
                obstacleLabelSv: nil,
                sourceTag: nil,
                directionSv: nil,
                distanceM: nil,
                timeToCollisionSec: nil,
                confidence: nil,
                shouldSpeakNow: false,
                safetyNoticeMessage: notice
            )
        }
        pendingAimForwardNotice = false

        let inStartupGrace = sessionStartTime > 0 && (now - sessionStartTime) < startupStaticGraceSec
        let inPostTurnSettle = now < postTurnSettleUntil
        let isTurning = (currentState == .turning) || inPostTurnSettle
        let isActivelyWalking = !isTurning && (currentState == .walking) && walkingSpeedMps >= 0.22
        let speedMps = isActivelyWalking ? max(0.50, walkingSpeedMps) : 0.0

        let canFireStop = (now - lastGlobalStopTime) >= globalStopCooldownSec
        let canFireCaution = !isTurning
            && (now - lastGlobalStopTime) >= postStopCautionGraceSec
            && (now - lastGlobalCautionTime) >= globalCautionCooldownSec

        // Dynamic forward corridor center shifted gently into active turn direction
        let turnShift = max(-0.08, min(0.08, -smoothedYawRateDegPerSec * 0.0018))
        let stopLeft = 0.33 + turnShift
        let stopRight = 0.67 + turnShift
        let cautLeft = 0.30 + turnShift
        let cautRight = 0.70 + turnShift

        // Track covered-lens vs unlit dark room (auto-torch assist for blind users walking in unlit rooms!) and finger-on-bottom-of-lens
        var triggerFingerAlert = false
        var safetyNotice: String? = nil
        var pendingTorchRequest: Bool? = nil
        if let vm = visualMetrics, !inStartupGrace, !isTurning {
            let trulyCoveredLens = vm.isDarkOrBlocked && vm.centerMeanLuma < 11.0 && vm.centerLumaStd < 3.2
            let dimUnlitRoom = !trulyCoveredLens && vm.centerMeanLuma < 22.0 && vm.centerLumaStd >= 3.0

            if isActivelyWalking && trulyCoveredLens {
                blockedLensStreak += 1
                if blockedLensStreak >= 3 && (now - lastBlockedLensWarnedAt) >= 25.0 {
                    lastBlockedLensWarnedAt = now
                    blockedLensStreak = 0
                    safetyNotice = "Kameran är skymd."
                }
            } else {
                blockedLensStreak = 0
            }

            if dimUnlitRoom {
                darkRoomStreak += 1
                brightRoomStreak = 0
                if darkRoomStreak >= 5 && (now - lastAutoTorchChangedAt) >= 12.0 {
                    lastAutoTorchChangedAt = now
                    darkRoomStreak = 0
                    pendingTorchRequest = true
                }
            } else if vm.centerMeanLuma >= 118.0 {
                brightRoomStreak += 1
                darkRoomStreak = 0
                if brightRoomStreak >= 15 && (now - lastAutoTorchChangedAt) >= 25.0 {
                    lastAutoTorchChangedAt = now
                    brightRoomStreak = 0
                    pendingTorchRequest = false
                }
            } else {
                darkRoomStreak = max(0, darkRoomStreak - 1)
                brightRoomStreak = 0
            }

            if vm.bottomLensOccludedByFinger {
                fingerOcclusionStreak += 1
                if fingerOcclusionStreak >= 6 && (now - lastFingerWarnedAt) >= 45.0 {
                    lastFingerWarnedAt = now
                    fingerOcclusionStreak = 0
                    triggerFingerAlert = true
                }
            } else {
                fingerOcclusionStreak = max(0, fingerOcclusionStreak - 2)
            }
        } else {
            fingerOcclusionStreak = 0
            blockedLensStreak = 0
            darkRoomStreak = 0
            brightRoomStreak = 0
        }

        // Step 1: Filter static floor boxes & wide-open doorway frames using true 3D depth:
        // - v0.5.8 Doorway Walk-Through Safety Rule: When YOLOE-11s outputs a "door" / "open door" bounding box framing a wide-open doorway
        //   where 3D depth sees open space straight ahead (`centerSeesOpenDoorway`) AND the 16-ray virtual white cane sees NO protruding door leaf,
        //   suppress the open doorframe box so the blind walker passes cleanly through open doorways!
        // - For "bed" ("Säng"), apply rug rejection up to conf < 0.78 so flat patterned carpets NEVER trigger "Säng".
        let freshDepthForBoxes: DepthFrameMetrics? = (latestDepth != nil && (now - latestDepthTime) <= 2.3) ? latestDepth : nil
        let centerSeesOpenDoorway: Bool = {
            guard let dm = freshDepthForBoxes else { return false }
            let openJamb = dm.torso25 > 0 && dm.torso25 < dm.floorNear50 * 0.76 && dm.torso25 < dm.torso50 * 0.78
            let wideOpenPortal = dm.torso25 > 0 && dm.torso25 < dm.floorNear50 * 0.60 && dm.torsoToFloorRatio < 0.62 && dm.lowMidToFloorRatio < 0.86
            return openJamb || wideOpenPortal
        }()

        let verifiedObstacles: [YoloObstacle] = obstacles.filter { obs in
            if obs.isDoorClass, let dm = freshDepthForBoxes, centerSeesOpenDoorway, !dm.hasProtrudingDoorLeaf {
                return false
            }
            let maxRugCheckConf: Float = obs.className == "bed" ? 0.78 : 0.42
            guard obs.isStaticFurniture, obs.confidence < maxRugCheckConf, let dm = freshDepthForBoxes else {
                return true
            }
            let maxFloorY: CGFloat = obs.className == "bed" ? 0.66 : 0.58
            let isLowFloorBox = obs.boundingBox.maxY <= maxFloorY
            let openAirAbove = dm.torsoToFloorRatio < 0.64 && dm.lowMidToFloorRatio < 0.88
            guard isLowFloorBox && openAirAbove else { return true }
            let ratios = dm.sampleBoxDepthRatios(visionBox: obs.boundingBox)
            let recedesAlongNearFloorPlane = ratios.boxToFloor >= 0.70
                && ratios.boxToFloor <= 1.08
                && ratios.upperToFloor <= ratios.boxToFloor * 0.78
            return !recedesAlongNearFloorPlane
        }
        var centerHasFurniture = false
        var centerBlocksDownStairs = false

        for obs in verifiedObstacles {
            if !obs.isMovingClass && !obs.isDoorClass && !obs.isStairClass {
                let cx = obs.centerX
                let ov = max(0.0, min(Double(obs.boundingBox.maxX), 0.72) - max(Double(obs.boundingBox.minX), 0.28))
                if ov >= 0.14 && cx >= 0.24 && cx <= 0.76 && obs.boundingBox.minY <= 0.65 {
                    centerHasFurniture = true
                }
                let stairOv = max(0.0, min(Double(obs.boundingBox.maxX), 0.66) - max(Double(obs.boundingBox.minX), 0.34))
                if obs.confidence >= 0.62 && stairOv >= 0.22 && cx >= 0.34 && cx <= 0.66, let dm = freshDepthForBoxes {
                    let ratios = dm.sampleBoxDepthRatios(visionBox: obs.boundingBox)
                    if ratios.boxToFloor >= 1.08 {
                        centerBlocksDownStairs = true
                    }
                }
                if Self.kitchenContextClasses.contains(obs.className) && cx >= 0.14 && cx <= 0.86 {
                    lastKitchenContextTime = now
                }
            }
        }
        let hasRecentKitchenContext = (now - lastKitchenContextTime) <= 2.8

        // Step 2: Evaluate fresh 3D Depth frame (when a new depth frame arrived this tick)
        var pendingDepthStop: ControlDecision?
        var pendingDepthCaution: ControlDecision?
        var didPassDoorwayThisTick = false
        if let dm = depthMetrics, !isTurning, !inStartupGrace {
            let depthEval = evaluateDepthFrameLocked(
                dm: dm,
                isActivelyWalking: isActivelyWalking,
                speedMps: speedMps,
                canFireStop: canFireStop,
                canFireCaution: canFireCaution,
                centerHasFurniture: centerHasFurniture,
                centerBlocksDownStairs: centerBlocksDownStairs,
                hasRecentKitchenContext: hasRecentKitchenContext,
                isCloudLiveReady: isCloudLiveReady,
                now: now
            )
            pendingDepthStop = depthEval.stop
            pendingDepthCaution = depthEval.caution
            didPassDoorwayThisTick = depthEval.passedDoorway
            // Priority 1A/1B/1B-2: Downward/upward stairs AND 16-Ray Virtual White Cane protruding door leaves / narrow poles
            // ALWAYS take highest immediate safety priority!
            if let depthDecision = pendingDepthStop,
               let lbl = depthDecision.obstacleLabelSv,
               ["Trappa nedåt", "Trappa uppåt", "Dörrblad", "Stolpe"].contains(lbl) {
                return depthDecision
            }
        }

        // Step 3: Evaluate YOLOE-11s tracked obstacles
        let staticStopTtcEnter = 1.65
        let staticStopMetersEnter = max(1.02, min(1.48, 0.68 + speedMps * 0.56))
        let movingStopTtcEnter = 2.15
        let movingStopMetersEnter = max(1.35, min(2.30, 0.95 + speedMps * 0.85))
        let cautionTtcEnter = 2.65
        let cautionMetersEnter = max(2.05, min(2.80, staticStopMetersEnter + 1.05))

        struct Candidate {
            let obs: YoloObstacle
            let resolvedLabelSv: String
            let effectiveDistM: Double
            let ttcSec: Double
            let directionSv: String
        }

        var bestStop: Candidate?
        var bestCaution: Candidate?
        var closestInfo: (obs: YoloObstacle, labelSv: String, distM: Double, ttc: Double, dir: String)?

        for obs in verifiedObstacles {
            let box = obs.boundingBox
            let cx = obs.centerX
            let bw = Double(box.width)
            let bh = Double(box.height)
            let area = bw * bh

            // Late-2026 3D-Depth + Bounding-Box Distance Fusion:
            // When an obstacle (e.g. a chair tucked partly under a dining table) has a clipped vertical box height,
            // pure pinhole height overestimates distance. If 3D depth inside the box proves its surface is closer
            // than the ~1.05 m near-floor reference (`boxToFloor >= 1.18`), fuse the distance closer!
            var effectiveDistM = obs.estimatedDistanceM
            if let dm = freshDepthForBoxes, box.minY <= 0.55 {
                let ratios = dm.sampleBoxDepthRatios(visionBox: box)
                if ratios.boxToFloor >= 1.18 {
                    let depthImpliedM = max(0.55, 1.12 / min(2.2, ratios.boxToFloor))
                    let blended = (obs.estimatedDistanceM * 0.35) + (depthImpliedM * 0.65)
                    effectiveDistM = min(obs.estimatedDistanceM, blended)
                }
            }

            let overlapStop = max(0.0, min(Double(box.maxX), stopRight) - max(Double(box.minX), stopLeft))
            let inStopCorridor: Bool
            if obs.isMovingClass {
                inStopCorridor = box.minY <= 0.60
                    && ((overlapStop >= 0.18 && cx >= (0.35 + turnShift) && cx <= (0.65 + turnShift)) || overlapStop >= 0.27)
            } else {
                // Static indoor furniture off to the side ("till vänster" / "till höger") should emit stereo CAUTION rather than hard STOP
                // unless its center sits directly in the body corridor [0.38..0.62] or it blocks >= 0.30 of the center at <= 0.85 m.
                inStopCorridor = box.minY <= 0.60
                    && ((overlapStop >= 0.18 && cx >= (0.38 + turnShift) && cx <= (0.62 + turnShift))
                        || (overlapStop >= 0.30 && effectiveDistM <= 0.85))
            }

            let overlapCaution = max(0.0, min(Double(box.maxX), cautRight) - max(Double(box.minX), cautLeft))
            let inCautionCorridor = box.minY <= 0.62
                && ((overlapCaution >= 0.14 && cx >= (0.28 + turnShift) && cx <= (0.72 + turnShift)) || overlapCaution >= 0.20)

            let dirSv = Self.directionLabelSv(cx: cx, center: 0.50 + turnShift)

            // Resolve 3D-fused label for YOLO doors (upgrade to "Dörrblad" on protruding 3D cliff) and YOLO stairs (fuse direction with 3D slope!)
            var resolvedLabelSv = obs.labelSv
            var doorTooFarIn3DForHardStop = false
            if let dm = freshDepthForBoxes {
                if obs.isDoorClass {
                    if dm.hasProtrudingDoorLeaf && obs.className == "door" {
                        resolvedLabelSv = "Dörrblad"
                    }
                    if !dm.hasProtrudingDoorLeaf && dm.torsoToFloorRatio < 0.78 {
                        let boxRatios = dm.sampleBoxDepthRatios(visionBox: box)
                        if boxRatios.boxToFloor < 0.88 {
                            doorTooFarIn3DForHardStop = true
                        }
                    }
                } else if obs.className == "stairs" {
                    let s0 = dm.strips.first ?? 0
                    let s3 = dm.strips.count > 3 ? dm.strips[3] : s0
                    if dm.hasDropOffTrough || (dm.torsoToFloorRatio <= 0.62 && s0 > s3 * 1.35 && latestPitchDeg <= -6.0) {
                        resolvedLabelSv = "Trappa nedåt"
                    } else if dm.hasRisingStepWall || (dm.torsoToFloorRatio >= 0.70 && s3 >= s0 * 0.55) {
                        resolvedLabelSv = "Trappa uppåt"
                    } else {
                        resolvedLabelSv = "Trappa"
                    }
                }
            }

            let expRate = obs.opticalExpansionRatePerSec
            let opticalTtc = expRate > 0.07 ? max(0.25, min(12.0, 1.0 / expRate)) : 99.0
            let opticalClosingMps = opticalTtc < 12.0 ? min(12.0, effectiveDistM / opticalTtc) : 0.0

            if closestInfo == nil || effectiveDistM < closestInfo!.distM {
                let infoSpeed = max(0.5, max(speedMps, opticalClosingMps))
                closestInfo = (obs, resolvedLabelSv, effectiveDistM, min(opticalTtc, effectiveDistM / infoSpeed), dirSv)
            }

            var mem = trackMemory[obs.trackId] ?? TrackMemory()
            mem.lastTouchedAt = now

            if !inCautionCorridor {
                mem.stopStreak = 0
                mem.cautionStreak = 0
                mem.clearStreak += 1
                if mem.clearStreak >= 3 { mem.riskState = 0 }
                trackMemory[obs.trackId] = mem
                continue
            }

            let maxStopMeters = obs.isVehicle ? 3.8 : (obs.isMovingClass ? 1.9 : 1.55)
            let maxCautionMeters = obs.isVehicle ? 4.8 : (obs.isMovingClass ? 3.5 : 2.30)

            // CASE A: STANDING-STILL SAFE ZONE ("STILLASTÅENDE FRIZON") OR TURNING
            // While standing still, the user can talk freely with Ledsagare, tilt the camera up/down, or hold up fingers/packages
            // without YOLO ever yelling "Stanna!" on furniture, tables, walls, doors, or a raised hand ("person").
            // Only a genuine fast-approaching vehicle/cyclist (`obs.isVehicle`) can trigger an emergency warning while stationary!
            if !isActivelyWalking {
                mem.cautionStreak = 0
                if !inStopCorridor || !obs.isVehicle {
                    mem.stopStreak = 0
                    trackMemory[obs.trackId] = mem
                    continue
                }

                if mem.stopWarnedAt > 0 {
                    let sinceStop = now - mem.stopWarnedAt
                    if sinceStop < 4.5 || obs.scale < mem.warnedScale * 1.28 {
                        trackMemory[obs.trackId] = mem
                        continue
                    }
                }

                let fastVehicleApproaching = obs.isVehicle
                    && obs.confidence >= 0.54
                    && obs.consecutiveFrames >= 4
                    && effectiveDistM <= 3.2
                    && opticalTtc <= 1.6
                    && obs.totalGrowth >= 1.28
                    && (bh >= 0.28 || area >= 0.12)

                let fastBypass = obs.isVehicle && opticalTtc <= 1.2
                if (canFireStop || fastBypass) && fastVehicleApproaching {
                    mem.stopStreak += 1
                    if mem.stopStreak >= 2 {
                        let ttcVal = min(opticalTtc, 1.5)
                        if bestStop == nil || ttcVal < bestStop!.ttcSec {
                            bestStop = Candidate(obs: obs, resolvedLabelSv: resolvedLabelSv, effectiveDistM: effectiveDistM, ttcSec: ttcVal, directionSv: dirSv)
                        }
                    }
                } else {
                    mem.stopStreak = 0
                }
                trackMemory[obs.trackId] = mem
                continue
            }

            // CASE B: ACTIVELY WALKING -> Two-tier fused TTC evaluation
            if area > 0.88 && expRate < 0.06 && !obs.isDoorClass && !obs.isStairClass {
                trackMemory[obs.trackId] = mem
                continue
            }

            let closingSpeedMps = opticalClosingMps > speedMps
                ? min(3.5, opticalClosingMps * 0.55 + speedMps * 0.45)
                : speedMps
            let kinematicTtc = effectiveDistM / max(0.45, closingSpeedMps)
            let fusedTtc = min(kinematicTtc, opticalTtc)

            if fusedTtc > 4.6 && effectiveDistM > cautionMetersEnter + 0.5 {
                mem.stopStreak = 0
                mem.cautionStreak = 0
                mem.clearStreak += 1
                if mem.clearStreak >= 3 { mem.riskState = 0 }
                trackMemory[obs.trackId] = mem
                continue
            }
            mem.clearStreak = 0

            let effStopTtc = obs.isMovingClass ? movingStopTtcEnter : staticStopTtcEnter
            let effStopMeters = obs.isMovingClass ? movingStopMetersEnter : staticStopMetersEnter
            let clearlyApproaching = expRate >= 0.05 || obs.totalGrowth >= 1.06 || effectiveDistM <= effStopMeters
            let canBeAcuteStop = obs.className != "plant" && !doorTooFarIn3DForHardStop

            let inStopZone = canBeAcuteStop
                && inStopCorridor
                && effectiveDistM <= maxStopMeters
                && clearlyApproaching
                && (fusedTtc <= effStopTtc || effectiveDistM <= effStopMeters)

            let isSideCaution = abs(cx - (0.50 + turnShift)) > 0.10
            let cautionTtcTriggered: Bool
            if isSideCaution {
                let maxSideMeters = obs.isMovingClass ? 2.05 : 1.55
                cautionTtcTriggered = effectiveDistM <= maxSideMeters && fusedTtc <= 2.35
            } else {
                cautionTtcTriggered = fusedTtc <= cautionTtcEnter || (obs.isMovingClass && effectiveDistM <= 2.15)
            }

            // v0.5.9 Pure Reflex Mode: When Gemini Live is online, Layer 3 NEVER emits caution alerts or object names;
            // it stays completely silent until an actual acute "Stanna!" is needed. Offline mode retains full spoken cautions.
            let inCautionZone = !isCloudLiveReady
                && !inStopZone
                && inCautionCorridor
                && !inStartupGrace
                && effectiveDistM <= maxCautionMeters
                && effectiveDistM >= 0.75
                && cautionTtcTriggered

            let overlapsRecentStaticStop: Bool
            if !obs.isMovingClass, let prevRegion = lastStoppedStaticRegion, (now - prevRegion.at) <= 8.0 {
                let regionOverlap = Self.iou(prevRegion.box, box) >= 0.18
                    || (cx >= Double(prevRegion.box.minX) - 0.14 && cx <= Double(prevRegion.box.maxX) + 0.14)
                let steppedMuchCloser = effectiveDistM <= prevRegion.minMeters * 0.72
                overlapsRecentStaticStop = regionOverlap && !steppedMuchCloser
            } else {
                overlapsRecentStaticStop = false
            }

            if inStopZone {
                mem.stopStreak += 1
                mem.cautionStreak = 0

                var suppressed = false
                if mem.stopWarnedAt > 0 {
                    let sinceStop = now - mem.stopWarnedAt
                    if !obs.isMovingClass {
                        let escalated = sinceStop >= 4.5
                            && effectiveDistM <= mem.warnedMeters * 0.72
                            && obs.scale >= mem.warnedScale * 1.25
                        suppressed = !escalated
                    } else {
                        suppressed = sinceStop < 4.5 || obs.scale < mem.warnedScale * 1.28
                    }
                } else if overlapsRecentStaticStop {
                    suppressed = true
                }

                let fastVehicleBypass = obs.isVehicle && fusedTtc <= 1.2
                if (canFireStop || fastVehicleBypass) && !suppressed && mem.stopStreak >= 2 {
                    if bestStop == nil || fusedTtc < bestStop!.ttcSec {
                        bestStop = Candidate(obs: obs, resolvedLabelSv: resolvedLabelSv, effectiveDistM: effectiveDistM, ttcSec: fusedTtc, directionSv: dirSv)
                    }
                }
                trackMemory[obs.trackId] = mem
                continue
            }

            mem.stopStreak = 0

            if inCautionZone {
                mem.cautionStreak += 1
                let alreadyWarned = mem.riskState != 0
                    || mem.cautionWarnedAt > 0
                    || mem.stopWarnedAt > 0
                    || overlapsRecentStaticStop
                if canFireCaution && !alreadyWarned && mem.cautionStreak >= 3 {
                    if bestCaution == nil || fusedTtc < bestCaution!.ttcSec {
                        bestCaution = Candidate(obs: obs, resolvedLabelSv: resolvedLabelSv, effectiveDistM: effectiveDistM, ttcSec: fusedTtc, directionSv: dirSv)
                    }
                }
            } else {
                mem.cautionStreak = 0
            }

            trackMemory[obs.trackId] = mem
        }

        // Priority 1C: YOLOE-11s ACUTE STOP (Smart Reflex-to-Cloud Speech Division:
        // - Named safety hazards (doors, door leaves, glass/elevator doors, stairs, escalators, poles, moving actors/vehicles)
        //   ALWAYS speak "Stanna! <Fara>!" immediately both online and offline!
        // - Generic static furniture/appliances speak crisp 0.35s "Stanna!" when Gemini Live is online so Gemini Live
        //   names the exact object ~0.5s later without wrong guesses, and full Swedish name when offline!)
        if let stop = bestStop {
            let obs = stop.obs
            let resolvedLabel = stop.resolvedLabelSv
            let fusedM = stop.effectiveDistM
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            var mem = trackMemory[obs.trackId] ?? TrackMemory()
            mem.riskState = 2
            mem.stopWarnedAt = now
            mem.cautionWarnedAt = now
            mem.warnedScale = obs.scale
            mem.warnedMeters = fusedM
            mem.lastTouchedAt = now
            trackMemory[obs.trackId] = mem

            if !obs.isMovingClass {
                let minM: Double
                if let prev = lastStoppedStaticRegion, (now - prev.at) <= 8.0, Self.iou(prev.box, obs.boundingBox) >= 0.18 {
                    minM = min(prev.minMeters, fusedM)
                } else {
                    minM = fusedM
                }
                lastStoppedStaticRegion = StoppedStaticRegion(box: obs.boundingBox, minMeters: minM, at: now)
            }

            if isCloudLiveReady {
                lastWarningLabelSv = nil
            } else {
                lastWarningLabelSv = resolvedLabel
                lastWarningDirectionEn = stop.directionSv == "till vänster" ? "left" : (stop.directionSv == "till höger" ? "right" : "center")
                lastWarningAt = now
            }

            let spoken = Self.formatAcuteStopUtterance(
                labelSv: resolvedLabel,
                isCloudLiveReady: isCloudLiveReady
            )
            return ControlDecision(
                level: .acuteStop,
                spokenMessage: spoken,
                obstacleLabelSv: resolvedLabel,
                sourceTag: obs.sourceTag,
                directionSv: stop.directionSv,
                distanceM: (fusedM * 10).rounded() / 10,
                timeToCollisionSec: (min(9.9, max(0.2, stop.ttcSec)) * 10).rounded() / 10,
                confidence: (Double(obs.confidence) * 100).rounded() / 100,
                shouldSpeakNow: true,
                torchRequest: pendingTorchRequest
            )
        }

        // Priority 1D: 3D Depth Solid Barrier (closed doors, walls, wardrobes, dressers, kitchen counters)
        if let depthBarrier = pendingDepthStop {
            return depthBarrier
        }

        // Priority 1E: Close flat wall / closed door visual backup (ONLY when 3D depth is unavailable or >2.8s stale)
        let depthIsFresh = latestDepth != nil && (now - latestDepthTime) <= 2.8
        if !depthIsFresh, let vm = visualMetrics, !isTurning, !inStartupGrace {
            let closeFlatWallOrDoor = !vm.isDarkOrBlocked
                && vm.centerMeanLuma >= 28.0
                && vm.centerEdgeEnergy <= 5.2
                && vm.centerLumaStd <= 18.0

            if isActivelyWalking && closeFlatWallOrDoor {
                visualBarrierStreak += 1
                visualBarrierClearStreak = 0
            } else {
                visualBarrierStreak = 0
                if !closeFlatWallOrDoor {
                    visualBarrierClearStreak += 1
                    if visualBarrierClearStreak >= 3 {
                        visualBarrierLocked = false
                    }
                }
            }

            if canFireStop
                && !visualBarrierLocked
                && (now - visualBarrierWarnedAt) >= 5.5
                && visualBarrierStreak >= 3 {
                visualBarrierLocked = true
                visualBarrierWarnedAt = now
                visualBarrierStreak = 0
                visualBarrierClearStreak = 0
                lastGlobalStopTime = now
                lastGlobalCautionTime = now
                let approxM = 0.8
                let ttc = max(0.4, approxM / max(0.55, speedMps))
                let spoken = isCloudLiveReady ? "Stanna!" : "Stanna! Vägg eller dörr!"
                return ControlDecision(
                    level: .acuteStop,
                    spokenMessage: spoken,
                    obstacleLabelSv: "Vägg eller dörr",
                    sourceTag: "v",
                    directionSv: "framför",
                    distanceM: approxM,
                    timeToCollisionSec: (ttc * 10).rounded() / 10,
                    confidence: 0.85,
                    shouldSpeakNow: true
                )
            }
        } else if depthIsFresh {
            visualBarrierStreak = 0
        }

        // Priority 2A: Named YOLO CAUTION (calm forward guidance while walking)
        if let caution = bestCaution {
            let obs = caution.obs
            let resolvedLabel = caution.resolvedLabelSv
            let fusedM = caution.effectiveDistM
            lastGlobalCautionTime = now
            var mem = trackMemory[obs.trackId] ?? TrackMemory()
            mem.riskState = 1
            mem.cautionWarnedAt = now
            mem.warnedScale = obs.scale
            mem.warnedMeters = fusedM
            mem.lastTouchedAt = now
            trackMemory[obs.trackId] = mem

            let distText = Self.spokenMetersSv(fusedM)
            let msg = "\(resolvedLabel), \(caution.directionSv), \(distText)."
            lastWarningLabelSv = resolvedLabel
            lastWarningDirectionEn = caution.directionSv == "till vänster" ? "left" : (caution.directionSv == "till höger" ? "right" : "center")
            lastWarningAt = now
            return ControlDecision(
                level: .caution,
                spokenMessage: msg,
                obstacleLabelSv: resolvedLabel,
                sourceTag: obs.sourceTag,
                directionSv: caution.directionSv,
                distanceM: (fusedM * 10).rounded() / 10,
                timeToCollisionSec: (min(9.9, max(0.2, caution.ttcSec)) * 10).rounded() / 10,
                confidence: (Double(obs.confidence) * 100).rounded() / 100,
                shouldSpeakNow: true,
                didPassDoorway: didPassDoorwayThisTick,
                torchRequest: pendingTorchRequest
            )
        }

        // Priority 2B: 3D-Depth Medium-Range Caution (~1.8–2.0 m closed door or wall ahead before acute stop)
        if let depthCaution = pendingDepthCaution {
            return depthCaution
        }

        // Priority 3: Quiet UI / telemetry info (plus optional calm lens/aim notices, auto-torch request, or doorway trigger)
        if let info = closestInfo {
            return ControlDecision(
                level: .info,
                spokenMessage: nil,
                obstacleLabelSv: info.labelSv,
                sourceTag: info.obs.sourceTag,
                directionSv: info.dir,
                distanceM: (info.distM * 10).rounded() / 10,
                timeToCollisionSec: (min(9.9, max(0.2, info.ttc)) * 10).rounded() / 10,
                confidence: (Double(info.obs.confidence) * 100).rounded() / 100,
                shouldSpeakNow: false,
                shouldWarnFingerOnLens: triggerFingerAlert,
                safetyNoticeMessage: safetyNotice,
                didPassDoorway: didPassDoorwayThisTick,
                torchRequest: pendingTorchRequest
            )
        }

        if triggerFingerAlert || safetyNotice != nil || didPassDoorwayThisTick || pendingTorchRequest != nil {
            return ControlDecision(
                level: .none,
                spokenMessage: nil,
                obstacleLabelSv: nil,
                sourceTag: nil,
                directionSv: nil,
                distanceM: nil,
                timeToCollisionSec: nil,
                confidence: nil,
                shouldSpeakNow: false,
                shouldWarnFingerOnLens: triggerFingerAlert,
                safetyNoticeMessage: safetyNotice,
                didPassDoorway: didPassDoorwayThisTick,
                torchRequest: pendingTorchRequest
            )
        }

        return Self.emptyDecision()
    }

    // MARK: - 3D Depth Evaluation (Simulator-Verified Stairs DOWN/UP + Solid Barriers + Medium-Range Caution + Doorways)

    private func evaluateDepthFrameLocked(
        dm: DepthFrameMetrics,
        isActivelyWalking: Bool,
        speedMps: Double,
        canFireStop: Bool,
        canFireCaution: Bool,
        centerHasFurniture: Bool,
        centerBlocksDownStairs: Bool,
        hasRecentKitchenContext: Bool,
        isCloudLiveReady: Bool,
        now: Double
    ) -> (stop: ControlDecision?, caution: ControlDecision?, passedDoorway: Bool) {
        // 1A: Downward stairs / stairwell drop-off (straight, diagonal, and open outdoor stairs!)
        let pitchInStairRange = latestPitchDeg <= -3.0 && latestPitchDeg >= -58.0
        let dropCondition = !centerBlocksDownStairs
            && pitchInStairRange
            && dm.hasDropOffTrough
            && dm.effectiveDownPeaks >= 4
            && (dm.effectiveDownHv >= 1.32 || (dm.effectiveDownPeaks >= 5 && dm.effectiveDownHv >= 1.15))

        if isActivelyWalking && dropCondition {
            depthDropStreak += 1
            depthDropClearStreak = 0
        } else {
            depthDropStreak = 0
            if !dropCondition {
                depthDropClearStreak += 1
                if depthDropClearStreak >= 3 {
                    depthDropLocked = false
                }
            }
        }

        // High-certainty downward stair brink fires in 1 depth frame (~0.25s) so a walker NEVER steps over the top step!
        let highCertaintyDropBrink = dm.effectiveDownPeaks >= 8
            || dm.torsoToFloorRatio <= 0.36
            || now < recentCloudDownwardStairHintUntil
        let requiredDropStreak = highCertaintyDropBrink ? 1 : 2

        if canFireStop
            && !depthDropLocked
            && (now - depthDropWarnedAt) >= 8.5
            && depthDropStreak >= requiredDropStreak {
            depthDropLocked = true
            depthDropWarnedAt = now
            depthDropStreak = 0
            depthDropClearStreak = 0
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            let approxM = 1.0
            let ttc = max(0.4, approxM / max(0.50, speedMps))
            if isCloudLiveReady {
                lastWarningLabelSv = nil
            } else {
                lastWarningLabelSv = "Trappa nedåt"
                lastWarningDirectionEn = "center"
                lastWarningAt = now
            }
            let spoken = Self.formatAcuteStopUtterance(labelSv: "Trappa nedåt", isCloudLiveReady: isCloudLiveReady)
            let dec = ControlDecision(
                level: .acuteStop,
                spokenMessage: spoken,
                obstacleLabelSv: "Trappa nedåt",
                sourceTag: "d",
                directionSv: "framför",
                distanceM: approxM,
                timeToCollisionSec: (ttc * 10).rounded() / 10,
                confidence: 0.90,
                shouldSpeakNow: true
            )
            return (dec, nil, false)
        }

        // 1B: Upward stairs (medium range snap-242 AND <0.9m close wooden stairs walk ios-20261229-153315 #831!)
        let upCondition = !centerHasFurniture
            && !hasRecentKitchenContext
            && dm.hasRisingStepWall
            && dm.stepRowPeaks >= 4
            && dm.hvEdgeRatio >= 1.15
            && latestPitchDeg >= -38.0

        if isActivelyWalking && upCondition {
            depthUpStairStreak += 1
            depthUpStairClearStreak = 0
        } else {
            depthUpStairStreak = 0
            if !dm.hasRisingStepWall {
                depthUpStairClearStreak += 1
                if depthUpStairClearStreak >= 3 {
                    depthUpStairLocked = false
                }
            }
        }

        let closeCertainUpStairs = dm.torsoToFloorRatio >= 1.15 && dm.subColTop2Peaks >= 6 && dm.hvEdgeRatio >= 1.38
        let requiredUpStreak = closeCertainUpStairs ? 1 : 2

        if canFireStop
            && !depthUpStairLocked
            && (now - depthUpStairWarnedAt) >= 7.5
            && depthUpStairStreak >= requiredUpStreak {
            depthUpStairLocked = true
            depthUpStairWarnedAt = now
            depthUpStairStreak = 0
            depthUpStairClearStreak = 0
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            let approxM = closeCertainUpStairs ? 0.9 : 1.2
            let ttc = max(0.4, approxM / max(0.50, speedMps))
            if isCloudLiveReady {
                lastWarningLabelSv = nil
            } else {
                lastWarningLabelSv = "Trappa uppåt"
                lastWarningDirectionEn = "center"
                lastWarningAt = now
            }
            let spoken = Self.formatAcuteStopUtterance(labelSv: "Trappa uppåt", isCloudLiveReady: isCloudLiveReady)
            let dec = ControlDecision(
                level: .acuteStop,
                spokenMessage: spoken,
                obstacleLabelSv: "Trappa uppåt",
                sourceTag: "d",
                directionSv: "framför",
                distanceM: approxM,
                timeToCollisionSec: (ttc * 10).rounded() / 10,
                confidence: 0.89,
                shouldSpeakNow: true
            )
            return (dec, nil, false)
        }

        // Never let generic barrier steal the alert while a downward stairwell trough is confirming
        if dropCondition || depthDropStreak > 0 {
            depthBarrierStreak = 0
            depthCautionStreak = 0
            return (nil, nil, false)
        }

        let steepDownPitch = latestPitchDeg <= -28.0
        // Note: A full-height plumb-line door leaf (`dm.hasProtrudingDoorLeaf`, where upper frame >= 0.80 * mid)
        // is NEVER a low reaching hand/arm!
        let looksLikeSideHandReach = !dm.hasProtrudingDoorLeaf
            && dm.torsoToFloorRatio < 0.85
            && (dm.right50 > dm.torso50 * 1.55
                || dm.left50 > dm.torso50 * 1.55
                || (dm.right50 > dm.left50 * 3.8 && dm.right50 > dm.torso50 * 1.12)
                || (dm.left50 > dm.right50 * 3.8 && dm.left50 > dm.torso50 * 1.12))
        let looksLikeForwardReachArm = !dm.hasProtrudingDoorLeaf
            && dm.torsoToFloorRatio < 0.65
            && dm.torso25 < dm.floorNear50 * 0.72
            && (dm.right50 > dm.left50 * 1.65 || dm.left50 > dm.right50 * 1.65)
        let looksLikeOpenDoorway = dm.torso25 > 0
            && dm.torso25 < dm.floorNear50 * 0.76
            && dm.torso25 < dm.torso50 * 0.78

        // 1B-2: 16-Ray 3D "Virtual White Cane" — Narrow Vertical Pole ("Stanna! Stolpe!") & Close Center-Corridor Protruding Door Leaf ("Stanna! Dörrblad!")
        let poleCondition = !steepDownPitch
            && !looksLikeSideHandReach
            && !looksLikeForwardReachArm
            && dm.hasNarrowVerticalPole
        if isActivelyWalking && poleCondition {
            depthPoleStreak += 1
            depthPoleClearStreak = 0
        } else {
            depthPoleStreak = 0
            if !dm.hasNarrowVerticalPole {
                depthPoleClearStreak += 1
                if depthPoleClearStreak >= 2 {
                    depthPoleLocked = false
                }
            }
        }
        if canFireStop
            && !depthPoleLocked
            && (now - depthPoleWarnedAt) >= 6.0
            && depthPoleStreak >= 2 {
            depthPoleLocked = true
            depthPoleWarnedAt = now
            depthPoleStreak = 0
            depthPoleClearStreak = 0
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            let approxM = 0.9
            let ttc = max(0.4, approxM / max(0.50, speedMps))
            let dirSv = dm.poleRayIndex < 6 ? "till vänster" : (dm.poleRayIndex > 9 ? "till höger" : "framför")
            if isCloudLiveReady {
                lastWarningLabelSv = nil
            } else {
                lastWarningLabelSv = "Stolpe"
                lastWarningDirectionEn = dirSv == "till vänster" ? "left" : (dirSv == "till höger" ? "right" : "center")
                lastWarningAt = now
            }
            let spoken = Self.formatAcuteStopUtterance(labelSv: "Stolpe", isCloudLiveReady: isCloudLiveReady)
            let dec = ControlDecision(
                level: .acuteStop,
                spokenMessage: spoken,
                obstacleLabelSv: "Stolpe",
                sourceTag: "d",
                directionSv: dirSv,
                distanceM: approxM,
                timeToCollisionSec: (ttc * 10).rounded() / 10,
                confidence: 0.87,
                shouldSpeakNow: true
            )
            return (dec, nil, false)
        }

        let centerDoorLeafCondition = !steepDownPitch
            && !looksLikeSideHandReach
            && !looksLikeForwardReachArm
            && dm.hasProtrudingDoorLeaf
            && dm.protrudingDoorLeafInCenter
        if isActivelyWalking && centerDoorLeafCondition {
            depthDoorLeafStreak += 1
            depthDoorLeafClearStreak = 0
        } else {
            depthDoorLeafStreak = 0
            if !dm.hasProtrudingDoorLeaf {
                depthDoorLeafClearStreak += 1
                if depthDoorLeafClearStreak >= 2 {
                    depthDoorLeafLocked = false
                }
            }
        }
        let requiredDoorLeafStreak = dm.protrudingDoorLeafRatio >= 1.18 ? 1 : 2
        if canFireStop
            && !depthDoorLeafLocked
            && (now - depthDoorLeafWarnedAt) >= 5.5
            && depthDoorLeafStreak >= requiredDoorLeafStreak {
            depthDoorLeafLocked = true
            depthDoorLeafWarnedAt = now
            depthDoorLeafStreak = 0
            depthDoorLeafClearStreak = 0
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            let approxM = dm.protrudingDoorLeafRatio >= 1.18 ? 0.8 : 1.0
            let ttc = max(0.4, approxM / max(0.50, speedMps))
            let dirSv = dm.protrudingDoorLeafOpenSide == "right" ? "till vänster" : (dm.protrudingDoorLeafOpenSide == "left" ? "till höger" : "framför")
            if isCloudLiveReady {
                lastWarningLabelSv = nil
            } else {
                lastWarningLabelSv = "Dörrblad"
                lastWarningDirectionEn = dirSv == "till vänster" ? "left" : (dirSv == "till höger" ? "right" : "center")
                lastWarningAt = now
            }
            let spoken = Self.formatAcuteStopUtterance(labelSv: "Dörrblad", isCloudLiveReady: isCloudLiveReady)
            let dec = ControlDecision(
                level: .acuteStop,
                spokenMessage: spoken,
                obstacleLabelSv: "Dörrblad",
                sourceTag: "d",
                directionSv: dirSv,
                distanceM: approxM,
                timeToCollisionSec: (ttc * 10).rounded() / 10,
                confidence: 0.89,
                shouldSpeakNow: true
            )
            return (dec, nil, false)
        }

        // Detect walking through a doorway frame (both side jambs close while center opens into next room)
        let isDoorwayJambFrame = looksLikeOpenDoorway
            && !dm.hasProtrudingDoorLeaf
            && dm.left50 >= 0.36
            && dm.right50 >= 0.36
            && dm.left50 > dm.torso25 * 1.42
            && dm.right50 > dm.torso25 * 1.42
        var passedDoorway = false
        if isActivelyWalking {
            if isDoorwayJambFrame {
                doorwayJambStreak += 1
                if doorwayJambStreak >= 2 {
                    armedDoorwayExitUntil = now + 3.5
                }
            } else {
                if armedDoorwayExitUntil > now && (now - lastDoorwayTriggeredAt) >= 18.0 {
                    passedDoorway = true
                    lastDoorwayTriggeredAt = now
                }
                armedDoorwayExitUntil = 0
                doorwayJambStreak = 0
            }
        } else {
            doorwayJambStreak = 0
            armedDoorwayExitUntil = 0
        }

        let s0 = dm.strips.first ?? 0
        let s1 = dm.strips.count > 1 ? dm.strips[1] : s0
        let s2 = dm.strips.count > 2 ? dm.strips[2] : s0
        let s5 = dm.strips.last ?? 0

        // Half-open doorway detection (verified on walk snap-239, snap-252, snap-260 + 16-ray off-center protruding door leaf):
        let rightOpensPastDoorLeaf = !steepDownPitch
            && dm.torsoToFloorRatio >= 0.74
            && dm.torsoToFloorRatio < 1.38
            && dm.left50 >= 0.46
            && dm.right50 > 0.05
            && dm.right50 <= 0.44
            && dm.right50 <= dm.torso50 * 0.72
            && dm.right50 <= dm.left50 * 0.58
        let leftOpensPastDoorLeaf = !steepDownPitch
            && dm.torsoToFloorRatio >= 0.74
            && dm.torsoToFloorRatio < 1.38
            && dm.right50 >= 0.46
            && dm.left50 > 0.05
            && dm.left50 <= 0.44
            && dm.left50 <= dm.torso50 * 0.72
            && dm.left50 <= dm.right50 * 0.58
        let looksLikeHalfOpenDoorway = rightOpensPastDoorLeaf
            || leftOpensPastDoorLeaf
            || (!steepDownPitch && dm.hasProtrudingDoorLeaf && !dm.protrudingDoorLeafInCenter)

        let minFlatWallT2f = steepDownPitch ? 1.05 : 0.82
        let minFlatWallLm2f = steepDownPitch ? 1.02 : 0.88
        let minBroadT2fA = steepDownPitch ? 1.08 : 0.90
        let minBroadT2fB = steepDownPitch ? 1.16 : 1.04
        let minWaistLm2fA = steepDownPitch ? 1.28 : 1.05
        let minWaistLm2fB = steepDownPitch ? 1.20 : 0.88
        let minWaistT2fB = steepDownPitch ? 0.96 : 0.70
        let elevatedLowObstacle = s1 >= s0 * 1.02 || s2 >= s0 * 0.92
        let minWaistT2fA = steepDownPitch ? (elevatedLowObstacle ? 0.44 : 0.82) : 0.40

        let flatSolidWallOrDoor = dm.torsoToFloorRatio >= minFlatWallT2f
            && dm.lowMidToFloorRatio >= minFlatWallLm2f
            && s0 > 0.05
            && s5 >= s0 * 0.60
            && dm.torso25 >= dm.torso50 * 0.78
        let broadTorsoBarrier = flatSolidWallOrDoor
            || (dm.torsoToFloorRatio >= minBroadT2fA && dm.torso50 >= 0.45 && dm.torsoNorm >= 0.42)
            || (dm.torsoToFloorRatio >= minBroadT2fB && dm.lowMidToFloorRatio >= 0.98 && dm.torso50 >= 0.40 && dm.torsoNorm >= 0.22)
        let waistKneeBarrier = (dm.torsoToFloorRatio >= minWaistT2fA && dm.lowMidToFloorRatio >= minWaistLm2fA && dm.lowMid80 >= 0.56 && dm.torsoNorm >= 0.35)
            || (dm.torsoToFloorRatio >= minWaistT2fB && dm.lowMidToFloorRatio >= minWaistLm2fB && dm.lowMid80 >= 0.58 && dm.torsoNorm >= 0.44)

        let barrierPresent = !looksLikeSideHandReach
            && !looksLikeForwardReachArm
            && !looksLikeOpenDoorway
            && !looksLikeHalfOpenDoorway
            && (broadTorsoBarrier || waistKneeBarrier)

        if isActivelyWalking && barrierPresent {
            depthBarrierStreak += 1
            depthBarrierClearStreak = 0
            depthCautionStreak = 0
        } else {
            depthBarrierStreak = 0
            if !barrierPresent {
                depthBarrierClearStreak += 1
                if depthBarrierClearStreak >= 3 {
                    depthBarrierLocked = false
                }
            }
        }

        let cloudStairwellConfirmed = now < recentCloudDownwardStairHintUntil && dm.torsoToFloorRatio >= 1.10
        let unambiguousCloseBarrier = (dm.torsoToFloorRatio >= 1.22 && dm.lowMidToFloorRatio >= 1.16)
            || (dm.lowMidToFloorRatio >= 1.34 && dm.lowMid80 >= 0.62 && elevatedLowObstacle)
            || cloudStairwellConfirmed
        let requiredBarrierStreak = unambiguousCloseBarrier ? 1 : 2

        if canFireStop
            && !depthBarrierLocked
            && (now - depthBarrierWarnedAt) >= 5.0
            && depthBarrierStreak >= requiredBarrierStreak {
            depthBarrierLocked = true
            depthBarrierWarnedAt = now
            depthBarrierStreak = 0
            depthBarrierClearStreak = 0
            depthCautionLocked = true
            depthCautionStreak = 0
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            let approxM = dm.torsoToFloorRatio >= 1.22 ? 0.8 : 1.0
            let ttc = max(0.4, approxM / max(0.50, speedMps))
            let label = cloudStairwellConfirmed ? "Trappa nedåt" : (flatSolidWallOrDoor ? "Vägg eller dörr" : "Hinder")
            let spoken: String
            if isCloudLiveReady {
                // v0.5.9: Always speak crisp 0.35s "Stanna!" online so Gemini Live steps in ~0.7s later and names the exact object/stairs/door!
                spoken = "Stanna!"
                lastWarningLabelSv = nil
            } else if cloudStairwellConfirmed {
                spoken = "Stanna! Trappa nedåt!"
                lastWarningLabelSv = label
                lastWarningDirectionEn = "center"
                lastWarningAt = now
            } else {
                spoken = flatSolidWallOrDoor ? "Stanna! Vägg eller dörr!" : "Stanna! Hinder framför!"
                lastWarningLabelSv = label
                lastWarningDirectionEn = "center"
                lastWarningAt = now
            }
            let dec = ControlDecision(
                level: .acuteStop,
                spokenMessage: spoken,
                obstacleLabelSv: label,
                sourceTag: "d",
                directionSv: "framför",
                distanceM: approxM,
                timeToCollisionSec: (ttc * 10).rounded() / 10,
                confidence: (min(0.95, 0.68 + dm.torsoNorm * 0.27) * 100).rounded() / 100,
                shouldSpeakNow: true
            )
            return (dec, nil, false)
        }

        // 2B: Half-open doorway stereo caution OR Medium-range (~1.8–2.0 m) flat wall/closed door caution while walking
        let minCautT2f = steepDownPitch ? 0.90 : 0.72
        let maxCautT2f = minFlatWallT2f
        let mediumRangeWallOrDoor = !barrierPresent
            && !centerHasFurniture
            && !looksLikeForwardReachArm
            && !looksLikeOpenDoorway
            && (looksLikeHalfOpenDoorway
                || (!looksLikeSideHandReach
                    && dm.torsoToFloorRatio >= minCautT2f
                    && dm.torsoToFloorRatio < maxCautT2f
                    && dm.lowMidToFloorRatio >= 0.84
                    && s0 > 0.05
                    && s5 >= s0 * 0.65
                    && dm.torso25 >= dm.torso50 * 0.86))

        if isActivelyWalking && mediumRangeWallOrDoor {
            depthCautionStreak += 1
            depthCautionClearStreak = 0
        } else {
            depthCautionStreak = 0
            if dm.torsoToFloorRatio < 0.68 && !dm.hasProtrudingDoorLeaf {
                depthCautionClearStreak += 1
                if depthCautionClearStreak >= 2 {
                    depthCautionLocked = false
                }
            }
        }

        if !isCloudLiveReady
            && canFireCaution
            && !depthBarrierLocked
            && !depthCautionLocked
            && (now - depthBarrierWarnedAt) >= 5.0
            && (now - depthCautionWarnedAt) >= 11.0
            && depthCautionStreak >= 2 {
            depthCautionLocked = true
            depthCautionWarnedAt = now
            depthCautionStreak = 0
            depthCautionClearStreak = 0
            lastGlobalCautionTime = now
            let approxM = looksLikeHalfOpenDoorway ? 1.2 : 1.8
            let ttc = max(0.8, approxM / max(0.55, speedMps))
            let cautLabel: String
            let cautDirSv: String
            let cautSpoken: String
            if looksLikeHalfOpenDoorway {
                cautLabel = "Dörrblad"
                let openRight = rightOpensPastDoorLeaf || dm.protrudingDoorLeafOpenSide == "right"
                if openRight {
                    cautDirSv = "till vänster"
                    cautSpoken = "Dörrblad till vänster, öppning snett till höger."
                    lastWarningDirectionEn = "left"
                } else {
                    cautDirSv = "till höger"
                    cautSpoken = "Dörrblad till höger, öppning snett till vänster."
                    lastWarningDirectionEn = "right"
                }
            } else {
                cautLabel = "Vägg eller dörr"
                cautDirSv = "framför"
                cautSpoken = "Vägg eller dörr framför, två meter."
                lastWarningDirectionEn = "center"
            }
            lastWarningLabelSv = cautLabel
            lastWarningAt = now
            let cautDec = ControlDecision(
                level: .caution,
                spokenMessage: cautSpoken,
                obstacleLabelSv: cautLabel,
                sourceTag: "d",
                directionSv: cautDirSv,
                distanceM: approxM,
                timeToCollisionSec: (ttc * 10).rounded() / 10,
                confidence: 0.84,
                shouldSpeakNow: true,
                didPassDoorway: passedDoorway
            )
            return (nil, cautDec, passedDoorway)
        }

        return (nil, nil, passedDoorway)
    }

    /// Resets spatial locks & old-direction track memory after a real >= 60° (90°/180°) turn
    /// so the brand-new walking direction ahead is protected immediately after a brief 0.30s settle.
    private func completeSignificantTurnLocked(angleDeg: Double, now: Double) {
        turnResetCount += 1
        lastCompletedTurnDeg = angleDeg.rounded()
        postTurnSettleUntil = now + 0.30

        lastStoppedStaticRegion = nil
        trackMemory.removeAll(keepingCapacity: true)
        depthBarrierLocked = false
        depthBarrierStreak = 0
        depthBarrierClearStreak = 0
        depthBarrierWarnedAt = 0
        depthCautionLocked = false
        depthCautionStreak = 0
        depthCautionClearStreak = 0
        depthCautionWarnedAt = 0
        depthDropLocked = false
        depthDropStreak = 0
        depthDropClearStreak = 0
        depthDropWarnedAt = 0
        depthUpStairLocked = false
        depthUpStairStreak = 0
        depthUpStairClearStreak = 0
        depthUpStairWarnedAt = 0
        depthPoleLocked = false
        depthPoleStreak = 0
        depthPoleClearStreak = 0
        depthPoleWarnedAt = 0
        depthDoorLeafLocked = false
        depthDoorLeafStreak = 0
        depthDoorLeafClearStreak = 0
        depthDoorLeafWarnedAt = 0
        visualBarrierLocked = false
        visualBarrierStreak = 0
        visualBarrierClearStreak = 0
        visualBarrierWarnedAt = 0
        doorwayJambStreak = 0
        armedDoorwayExitUntil = 0
        lastKitchenContextTime = 0
        recentCloudDownwardStairHintUntil = 0
        aimAccumDeg = 0
        aimQuietSince = 0
        pitchLiftSteadySince = 0
        lastAimBaselinePitchDeg = latestPitchDeg
        lastAimOrTurnTriggeredAt = now
        // Allow immediate stop/caution in the brand-new heading direction once turn settles
        lastGlobalStopTime = min(lastGlobalStopTime, now - globalStopCooldownSec)
        lastGlobalCautionTime = min(lastGlobalCautionTime, now - globalCautionCooldownSec)
    }

    private static func formatAcuteStopUtterance(
        labelSv: String,
        isCloudLiveReady: Bool
    ) -> String {
        if isCloudLiveReady {
            return "Stanna!"
        }
        return "Stanna! \(labelSv)!"
    }

    private func makeEstimateLocked() -> MotionEstimate {
        MotionEstimate(
            state: currentState,
            walkingSpeedMps: (walkingSpeedMps * 100).rounded() / 100,
            cadenceStepsPerSec: (cadenceHz * 10).rounded() / 10,
            totalSteps: totalSteps,
            yawRateDegPerSec: smoothedYawRateDegPerSec.rounded(),
            headingDeg: latestHeadingDeg.rounded(),
            pitchDeg: latestPitchDeg.rounded(),
            rollDeg: latestRollDeg.rounded(),
            isCameraAimedForward: isCameraAimedForward,
            turnResetCount: turnResetCount,
            lastCompletedTurnDeg: lastCompletedTurnDeg,
            aimExploreCount: aimExploreCount
        )
    }

    private static func emptyDecision() -> ControlDecision {
        ControlDecision(
            level: .none,
            spokenMessage: nil,
            obstacleLabelSv: nil,
            sourceTag: nil,
            directionSv: nil,
            distanceM: nil,
            timeToCollisionSec: nil,
            confidence: nil,
            shouldSpeakNow: false
        )
    }

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        if inter.isNull || inter.isEmpty { return 0 }
        let interArea = inter.width * inter.height
        let unionArea = (a.width * a.height) + (b.width * b.height) - interArea
        guard unionArea > 0 else { return 0 }
        return interArea / unionArea
    }

    private static func directionLabelSv(cx: Double, center: Double) -> String {
        let offset = cx - center
        if offset < -0.10 {
            return "till vänster"
        } else if offset > 0.10 {
            return "till höger"
        }
        return "framför"
    }

    private static func spokenMetersSv(_ meters: Double) -> String {
        if meters < 1.25 {
            return "en meter"
        } else if meters < 1.75 {
            return "en och en halv meter"
        } else if meters < 2.5 {
            return "två meter"
        } else if meters < 3.5 {
            return "tre meter"
        }
        return "\(Int(meters.rounded())) meter"
    }
}

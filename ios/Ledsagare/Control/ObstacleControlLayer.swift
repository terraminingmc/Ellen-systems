import CoreGraphics
import Foundation
import QuartzCore

/// 50 Hz local motion sample from CoreMotion (signed vertical acceleration in m/s², tilt, gyro yaw, compass).
struct MotionReading: Sendable {
    let pitchDeg: Double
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
    let isCameraAimedForward: Bool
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
    let sourceTag: String?
    let directionSv: String?
    let distanceM: Double?
    let timeToCollisionSec: Double?
    let confidence: Double?
    let shouldSpeakNow: Bool
}

/// Layer 3 ("Beslutsfattaren"): 100% offline motion estimator and Time-to-Collision safety controller.
/// Ports the battle-tested physics from Safari WalkingGaitDetector + ControlLayer to native 30 FPS Swift:
/// - Signed gravity-projected sinusoidal footstep detection (-0.24 / +0.42 m/s²), NEVER raw integration.
/// - Cadence-adaptive stride length + 650 ms step bridge so walking speed stays steady between steps.
/// - 100% silent for stationary furniture when standing still (zero standing-still spam!).
/// - Speed-adapted stopping margins (1.05–1.50m static, 1.35–2.30m moving) fused with optical Tau-margin TTC.
/// - Per-track + spatial-region anti-repeat memory so acknowledged obstacles never nag unless stepping much closer.
/// - Lightweight close flat wall / closed door backup guard when walking straight into an unlabelled surface.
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

    // Signed vertical step-wave thresholds (in m/s², exact match to Safari WalkingGaitDetector)
    private let stepArmThresholdMps2: Double = -0.24
    private let stepTriggerThresholdMps2: Double = 0.42
    private let minStepIntervalSec: Double = 0.335
    private let stepWindowSec: Double = 3.2

    // Global audio pacing (matches GuideStateMachine locks + Safari cadence)
    private let globalStopCooldownSec: Double = 3.2
    private let postStopCautionGraceSec: Double = 4.2
    private let globalCautionCooldownSec: Double = 3.0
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

    // Attitude / tilt / camera-aimed guard
    private var smoothedYawRateDegPerSec: Double = 0
    private var latestHeadingDeg: Double = -1
    private var latestPitchDeg: Double = 0
    private var isCameraAimedForward = true
    private var tiltChangeSince: Double = 0

    // Visual motion & flat wall/door backup state
    private var latestVisualMotionPercent: Double = 0
    private var visualBarrierStreak = 0
    private var visualBarrierClearStreak = 0
    private var visualBarrierLocked = false
    private var visualBarrierWarnedAt: Double = 0

    // Per-track hysteresis & anti-repeat state
    private var sessionStartTime: Double = 0
    private var trackMemory: [Int: TrackMemory] = [:]
    private var lastStoppedStaticRegion: StoppedStaticRegion?
    private var lastGlobalStopTime: Double = 0
    private var lastGlobalCautionTime: Double = 0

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
        latestHeadingDeg = -1
        latestPitchDeg = 0
        isCameraAimedForward = true
        tiltChangeSince = 0
        latestVisualMotionPercent = 0
        visualBarrierStreak = 0
        visualBarrierClearStreak = 0
        visualBarrierLocked = false
        visualBarrierWarnedAt = 0
        sessionStartTime = CACurrentMediaTime()
        trackMemory.removeAll(keepingCapacity: true)
        lastStoppedStaticRegion = nil
        lastGlobalStopTime = 0
        lastGlobalCautionTime = 0
    }

    /// Ingests a 50 Hz CoreMotion reading to update signed vertical gait, walking speed, turn state, and tilt guard.
    @discardableResult
    func ingestMotion(_ reading: MotionReading) -> MotionEstimate {
        lock.lock()
        defer { lock.unlock() }

        let now = reading.timestamp
        let dtSec = lastMotionTime > 0 ? max(0.005, min(0.08, now - lastMotionTime)) : 0.02
        lastMotionTime = now

        latestPitchDeg = reading.pitchDeg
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

        // Gyroscope turn rate (smoothed)
        smoothedYawRateDegPerSec = 0.30 * reading.yawRateDegPerSec + 0.70 * smoothedYawRateDegPerSec
        if abs(smoothedYawRateDegPerSec) >= 95.0 {
            lastTurnTime = now
        }

        guard isCameraAimedForward else {
            return makeEstimateLocked()
        }

        // Low-pass filter signed vertical acceleration (~3.5 Hz cutoff isolates 1.1–2.4 Hz human walking cadence)
        let alphaLP = min(0.45, max(0.15, dtSec / (0.045 + dtSec)))
        vertSmoothMps2 = vertSmoothMps2 * (1.0 - alphaLP) + reading.signedVerticalAccelMps2 * alphaLP

        // Signed zero-crossing footstep detector (-0.24 / +0.42 m/s², catches soft indoor steps cleanly!)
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

        let stepCutoff = now - stepWindowSec
        recentStepTimes.removeAll { $0 < stepCutoff }

        // Rolling 1.4s RMS vertical gait energy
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

        // Determine locomotion state: walking / turning / standing
        let turningNow = (now - lastTurnTime) <= 0.28
        let recentStepActive = lastStepTime > 0 && (now - lastStepTime) <= 1.20
        let alreadyWalking = (currentState == .walking)

        let imuWalking = recentStepActive
            && (vertEnergyRms >= 0.22 || latestVisualMotionPercent >= 9.0)
            && (recentStepTimes.count >= 2
                || (recentStepTimes.count >= 1 && vertEnergyRms >= 0.34 && (latestVisualMotionPercent >= 8.0 || alreadyWalking)))

        let energeticWalk = vertEnergyRms >= 0.44 && latestVisualMotionPercent >= 8.5

        let realWalkNow = imuWalking || energeticWalk
        if realWalkNow {
            lastRealWalkTime = now
        }

        // Non-recursive 650 ms bridge between steps so walking never drops to 0.0 m/s mid-stride
        let stepBridgeWalking = alreadyWalking && !turningNow && lastRealWalkTime > 0 && (now - lastRealWalkTime) <= 0.65
        let walkingNow = realWalkNow || stepBridgeWalking

        if walkingNow {
            currentState = .walking
        } else if turningNow {
            currentState = .turning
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

    /// Evaluates tracked YOLO obstacles + optional 10 Hz visual barrier metrics against real locomotion & TTC.
    func evaluate(
        obstacles: [YoloObstacle],
        visualMetrics: VisualFrameMetrics? = nil,
        now: Double = CACurrentMediaTime()
    ) -> ControlDecision {
        lock.lock()
        defer { lock.unlock() }

        if let vm = visualMetrics {
            latestVisualMotionPercent = vm.visualMotionPercent
        }

        // Prune expired track memory (> 12s untouched)
        trackMemory = trackMemory.filter { now - $0.value.lastTouchedAt <= 12.0 }

        guard isCameraAimedForward else {
            visualBarrierStreak = 0
            return Self.emptyDecision()
        }

        let inStartupGrace = sessionStartTime > 0 && (now - sessionStartTime) < startupStaticGraceSec
        let isTurning = (currentState == .turning)
        let isActivelyWalking = (currentState == .walking) && walkingSpeedMps >= 0.35
        let speedMps = isActivelyWalking ? max(0.55, walkingSpeedMps) : 0.0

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

        // Safari-calibrated speed-adapted stopping margins
        let staticStopTtcEnter = 1.55
        let staticStopMetersEnter = max(1.05, min(1.50, 0.80 + speedMps * 0.48))
        let movingStopTtcEnter = 2.15
        let movingStopMetersEnter = max(1.35, min(2.30, 0.95 + speedMps * 0.85))
        let cautionTtcEnter = 2.60
        let cautionMetersEnter = max(2.00, min(2.80, staticStopMetersEnter + 0.95))

        struct Candidate {
            let obs: YoloObstacle
            let ttcSec: Double
            let directionSv: String
        }

        var bestStop: Candidate?
        var bestCaution: Candidate?
        var closestInfo: (obs: YoloObstacle, ttc: Double, dir: String)?

        for obs in obstacles {
            let box = obs.boundingBox
            let cx = obs.centerX
            let bw = Double(box.width)
            let bh = Double(box.height)
            let area = bw * bh

            // Body-width collision corridor [0.33..0.67] + bottom reaches below top 40% (Vision minY <= 0.60)
            let overlapStop = max(0.0, min(Double(box.maxX), stopRight) - max(Double(box.minX), stopLeft))
            let inStopCorridor = box.minY <= 0.60
                && ((overlapStop >= 0.18 && cx >= (0.35 + turnShift) && cx <= (0.65 + turnShift)) || overlapStop >= 0.27)

            let overlapCaution = max(0.0, min(Double(box.maxX), cautRight) - max(Double(box.minX), cautLeft))
            let inCautionCorridor = box.minY <= 0.62
                && ((overlapCaution >= 0.15 && cx >= (0.31 + turnShift) && cx <= (0.69 + turnShift)) || overlapCaution >= 0.22)

            let dirSv = Self.directionLabelSv(cx: cx, center: 0.50 + turnShift)

            // Scale-invariant optical Tau-margin TTC = 1 / ((ds/dt) / s)
            let expRate = obs.opticalExpansionRatePerSec
            let opticalTtc = expRate > 0.07 ? max(0.25, min(12.0, 1.0 / expRate)) : 99.0
            let opticalClosingMps = opticalTtc < 12.0 ? min(12.0, obs.estimatedDistanceM / opticalTtc) : 0.0

            if closestInfo == nil || obs.estimatedDistanceM < closestInfo!.obs.estimatedDistanceM {
                let infoSpeed = max(0.5, max(speedMps, opticalClosingMps))
                closestInfo = (obs, min(opticalTtc, obs.estimatedDistanceM / infoSpeed), dirSv)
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

            // CASE A: STANDING STILL OR TURNING
            // 100% silent for stationary furniture unless user is taking real soft steps with strong optical loom!
            // Moving hazards (person/bike/car/dog) STILL alert if genuinely approaching.
            if !isActivelyWalking {
                mem.cautionStreak = 0
                if !inStopCorridor {
                    mem.stopStreak = 0
                    trackMemory[obs.trackId] = mem
                    continue
                }

                if mem.stopWarnedAt > 0 {
                    let sinceStop = now - mem.stopWarnedAt
                    if !obs.isMovingClass || sinceStop < 4.5 || obs.scale < mem.warnedScale * 1.28 {
                        trackMemory[obs.trackId] = mem
                        continue
                    }
                }

                let movingActorApproaching = obs.isMovingClass
                    && obs.confidence >= (obs.className == "person" ? 0.70 : 0.54)
                    && obs.consecutiveFrames >= 4
                    && obs.estimatedDistanceM <= (obs.isVehicle ? 3.2 : 2.2)
                    && opticalTtc <= 1.8
                    && obs.totalGrowth >= 1.25
                    && (bh >= 0.32 || area >= 0.14)

                // Soft indoor carpet steps that stayed below step trigger still catch close approaching furniture
                let softStepOpticalApproach = !obs.isMovingClass
                    && !isTurning
                    && !inStartupGrace
                    && vertEnergyRms >= 0.22
                    && latestVisualMotionPercent >= 10.0
                    && obs.consecutiveFrames >= 3
                    && obs.estimatedDistanceM <= 1.20
                    && (opticalTtc <= 1.65 || (obs.estimatedDistanceM <= 0.90 && obs.totalGrowth >= 1.15))
                    && area <= 0.85

                let fastBypass = obs.isVehicle && opticalTtc <= 1.2
                if (canFireStop || fastBypass) && (movingActorApproaching || softStepOpticalApproach) {
                    mem.stopStreak += 1
                    if mem.stopStreak >= 2 {
                        let ttcVal = min(opticalTtc, 1.5)
                        if bestStop == nil || ttcVal < bestStop!.ttcSec {
                            bestStop = Candidate(obs: obs, ttcSec: ttcVal, directionSv: dirSv)
                        }
                    }
                } else {
                    mem.stopStreak = 0
                }
                trackMemory[obs.trackId] = mem
                continue
            }

            // CASE B: ACTIVELY WALKING -> Two-tier fused TTC evaluation
            if area > 0.88 && expRate < 0.06 {
                trackMemory[obs.trackId] = mem
                continue
            }

            let closingSpeedMps = opticalClosingMps > speedMps
                ? min(3.5, opticalClosingMps * 0.55 + speedMps * 0.45)
                : speedMps
            let kinematicTtc = obs.estimatedDistanceM / max(0.45, closingSpeedMps)
            let fusedTtc = min(kinematicTtc, opticalTtc)

            if fusedTtc > 4.6 && obs.estimatedDistanceM > cautionMetersEnter + 0.5 {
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
            let clearlyApproaching = expRate >= 0.05 || obs.totalGrowth >= 1.06 || obs.estimatedDistanceM <= effStopMeters

            let inStopZone = inStopCorridor
                && obs.estimatedDistanceM <= maxStopMeters
                && clearlyApproaching
                && (fusedTtc <= effStopTtc || obs.estimatedDistanceM <= effStopMeters)

            let inCautionZone = !inStopZone
                && inCautionCorridor
                && !inStartupGrace
                && obs.estimatedDistanceM <= maxCautionMeters
                && obs.estimatedDistanceM >= 1.05
                && (fusedTtc <= cautionTtcEnter || obs.estimatedDistanceM <= min(2.0, cautionMetersEnter))

            // Spatial-region anti-repeat check (survives track ID changes / class flicker for 8s)
            let overlapsRecentStaticStop: Bool
            if !obs.isMovingClass, let prevRegion = lastStoppedStaticRegion, (now - prevRegion.at) <= 8.0 {
                let regionOverlap = Self.iou(prevRegion.box, box) >= 0.18
                    || (cx >= Double(prevRegion.box.minX) - 0.14 && cx <= Double(prevRegion.box.maxX) + 0.14)
                let steppedMuchCloser = obs.estimatedDistanceM <= prevRegion.minMeters * 0.72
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
                            && obs.estimatedDistanceM <= mem.warnedMeters * 0.72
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
                        bestStop = Candidate(obs: obs, ttcSec: fusedTtc, directionSv: dirSv)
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
                        bestCaution = Candidate(obs: obs, ttcSec: fusedTtc, directionSv: dirSv)
                    }
                }
            } else {
                mem.cautionStreak = 0
            }

            trackMemory[obs.trackId] = mem
        }

        // Priority 1: YOLO ACUTE STOP
        if let stop = bestStop {
            let obs = stop.obs
            lastGlobalStopTime = now
            lastGlobalCautionTime = now
            var mem = trackMemory[obs.trackId] ?? TrackMemory()
            mem.riskState = 2
            mem.stopWarnedAt = now
            mem.cautionWarnedAt = now
            mem.warnedScale = obs.scale
            mem.warnedMeters = obs.estimatedDistanceM
            mem.lastTouchedAt = now
            trackMemory[obs.trackId] = mem

            if !obs.isMovingClass {
                let minM: Double
                if let prev = lastStoppedStaticRegion, (now - prev.at) <= 8.0, Self.iou(prev.box, obs.boundingBox) >= 0.18 {
                    minM = min(prev.minMeters, obs.estimatedDistanceM)
                } else {
                    minM = obs.estimatedDistanceM
                }
                lastStoppedStaticRegion = StoppedStaticRegion(box: obs.boundingBox, minMeters: minM, at: now)
            }

            return ControlDecision(
                level: .acuteStop,
                spokenMessage: "Stanna! \(obs.labelSv)!",
                obstacleLabelSv: obs.labelSv,
                sourceTag: obs.sourceTag,
                directionSv: stop.directionSv,
                distanceM: (obs.estimatedDistanceM * 10).rounded() / 10,
                timeToCollisionSec: (min(9.9, max(0.2, stop.ttcSec)) * 10).rounded() / 10,
                confidence: (Double(obs.confidence) * 100).rounded() / 100,
                shouldSpeakNow: true
            )
        }

        // Priority 1B: Close flat wall / closed door backup guard (exact Safari RoomChangeDetector thresholds)
        // Catches uniform walls and closed doors when actively walking straight into them!
        if let vm = visualMetrics, !isTurning, !inStartupGrace {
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
                return ControlDecision(
                    level: .acuteStop,
                    spokenMessage: "Stanna! Vägg eller dörr!",
                    obstacleLabelSv: "Vägg eller dörr",
                    sourceTag: "v",
                    directionSv: "framför",
                    distanceM: approxM,
                    timeToCollisionSec: (ttc * 10).rounded() / 10,
                    confidence: 0.85,
                    shouldSpeakNow: true
                )
            }
        }

        // Priority 2: YOLO CAUTION (calm forward guidance while walking)
        if let caution = bestCaution {
            let obs = caution.obs
            lastGlobalCautionTime = now
            var mem = trackMemory[obs.trackId] ?? TrackMemory()
            mem.riskState = 1
            mem.cautionWarnedAt = now
            mem.warnedScale = obs.scale
            mem.warnedMeters = obs.estimatedDistanceM
            mem.lastTouchedAt = now
            trackMemory[obs.trackId] = mem

            let distText = Self.spokenMetersSv(obs.estimatedDistanceM)
            let msg = "\(obs.labelSv), \(caution.directionSv), \(distText)."
            return ControlDecision(
                level: .caution,
                spokenMessage: msg,
                obstacleLabelSv: obs.labelSv,
                sourceTag: obs.sourceTag,
                directionSv: caution.directionSv,
                distanceM: (obs.estimatedDistanceM * 10).rounded() / 10,
                timeToCollisionSec: (min(9.9, max(0.2, caution.ttcSec)) * 10).rounded() / 10,
                confidence: (Double(obs.confidence) * 100).rounded() / 100,
                shouldSpeakNow: true
            )
        }

        // Priority 3: Quiet UI / telemetry info
        if let info = closestInfo {
            return ControlDecision(
                level: .info,
                spokenMessage: nil,
                obstacleLabelSv: info.obs.labelSv,
                sourceTag: info.obs.sourceTag,
                directionSv: info.dir,
                distanceM: (info.obs.estimatedDistanceM * 10).rounded() / 10,
                timeToCollisionSec: (min(9.9, max(0.2, info.ttc)) * 10).rounded() / 10,
                confidence: (Double(info.obs.confidence) * 100).rounded() / 100,
                shouldSpeakNow: false
            )
        }

        return Self.emptyDecision()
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
            isCameraAimedForward: isCameraAimedForward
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

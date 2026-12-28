import Foundation
import QuartzCore

/// 50 Hz local motion sample from CoreMotion (accelerometer + gyroscope + compass).
struct MotionReading: Sendable {
    let pitchDeg: Double
    /// Vertical user acceleration projected along gravity (in g), used for step detection (never raw integration).
    let verticalAccelG: Double
    /// Yaw rotation rate in degrees/sec (positive = turning left, negative = turning right).
    let yawRateDegPerSec: Double
    /// Compass heading in degrees (0...360) if available, else -1.
    let headingDeg: Double
    let timestamp: Double
}

/// Snapshot of Layer 3 estimated user walking kinematics.
struct MotionEstimate: Sendable {
    let walkingSpeedMps: Double
    let cadenceStepsPerSec: Double
    let totalSteps: Int
    let yawRateDegPerSec: Double
    let headingDeg: Double
    let pitchDeg: Double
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
    let directionSv: String?
    let distanceM: Double?
    let timeToCollisionSec: Double?
    let shouldSpeakNow: Bool
}

/// Layer 3 ("Beslutsfattaren"): 100% local offline motion estimator and time-to-collision safety controller.
/// Calibrated after first real iPhone 13 mini walk (v0.2.0 -> v0.2.1):
/// - Estimates walking speed via step detection (steps * stride length), NEVER raw accelerometer integration.
/// - Uses gyro yaw rate + heading to bias the forward hazard corridor along walking direction.
/// - Fuses walking speed with YOLO visual box-growth closing speed via a complementary filter.
/// - Stops nagging on static furniture once the user has already stopped; re-arms when walking resumes or obstacle clears.
/// - Groups indoor furniture classes into one anti-flicker cooldown zone so sofa/bed/chair flips never spam "Stanna!".
/// - Always allows immediate acute warnings for moving hazards (cars, bikes, people) approaching the user.
final class ObstacleControlLayer {
    /// Initial baseline stride length in meters (calibrated for indoor + outdoor walks).
    private let strideLengthM: Double = 0.65
    /// Lowered from 0.16g -> 0.12g (with trough check) so gentle indoor footsteps are counted without tremor false-positives.
    private let stepPeakThresholdG: Double = 0.12
    private let stepTroughThresholdG: Double = 0.06
    /// Minimum interval between consecutive footsteps (prevents double-counting one impact).
    private let minStepIntervalSec: Double = 0.34
    /// Sliding time window for cadence calculation.
    private let cadenceWindowSec: Double = 2.6

    /// Calibrated Time-to-Collision & distance thresholds.
    private let movingStopTtcTriggerSec: Double = 1.20
    private let movingStopTtcReleaseSec: Double = 1.65
    private let movingStopDistanceTriggerM: Double = 0.85
    private let movingStopDistanceReleaseM: Double = 1.25

    private let staticStopTtcTriggerSec: Double = 1.00
    private let staticStopTtcReleaseSec: Double = 1.50
    private let staticStopDistanceTriggerM: Double = 0.70
    private let staticStopDistanceReleaseM: Double = 1.15

    private let cautionTtcTriggerSec: Double = 2.25
    private let cautionTtcReleaseSec: Double = 2.85
    private let cautionDistanceTriggerM: Double = 2.40

    private let stopCooldownSameGroupSec: Double = 4.5
    private let globalStopGapSec: Double = 2.4
    private let cautionCooldownSameGroupSec: Double = 5.5
    private let globalCautionGapSec: Double = 2.6
    private let postStopCautionGraceSec: Double = 2.2
    /// Static obstacle must remain out of the stop zone for 1.2s continuously before clearing the anti-nag latch.
    private let staticLatchAbsenceClearSec: Double = 1.2
    /// Grace window right after tapping Start so lifting the phone doesn't immediately nag on a nearby desk/sofa.
    private let startupStaticGraceSec: Double = 1.6

    private let lock = NSLock()

    // Step detector state
    private var filteredAccelG: Double = 0
    private var prevFilteredAccelG: Double = 0
    private var wasRising = false
    private var armedByTrough = true
    private var lastStepTime: Double = 0
    private var recentStepTimes: [Double] = []
    private var totalSteps = 0
    private var walkingSpeedMps: Double = 0
    private var cadenceHz: Double = 0

    // Attitude / turn state
    private var smoothedYawRateDegPerSec: Double = 0
    private var latestHeadingDeg: Double = -1
    private var latestPitchDeg: Double = 0

    // Hysteresis, latch & cooldown state
    private var sessionStartTime: Double = 0
    private var activeStopGroup: String?
    /// Static obstacle group latched after speaking "Stanna!".
    /// Cleared only when the obstacle stays out of the stop zone >= 1.2s OR user starts walking again (new steps after braking).
    private var latchedStaticStopGroup: String?
    private var latchedStaticStopTime: Double = 0
    private var lastStaticStopSeenTime: Double = 0
    private var activeCautionGroup: String?
    private var lastStopSpokenByGroup: [String: Double] = [:]
    private var lastGlobalStopTime: Double = 0
    private var lastCautionSpokenByGroup: [String: Double] = [:]
    private var lastGlobalCautionTime: Double = 0

    func reset() {
        lock.lock()
        defer { lock.unlock() }
        filteredAccelG = 0
        prevFilteredAccelG = 0
        wasRising = false
        armedByTrough = true
        lastStepTime = 0
        recentStepTimes.removeAll(keepingCapacity: true)
        totalSteps = 0
        walkingSpeedMps = 0
        cadenceHz = 0
        smoothedYawRateDegPerSec = 0
        latestHeadingDeg = -1
        latestPitchDeg = 0
        sessionStartTime = CACurrentMediaTime()
        activeStopGroup = nil
        latchedStaticStopGroup = nil
        latchedStaticStopTime = 0
        lastStaticStopSeenTime = 0
        activeCautionGroup = nil
        lastStopSpokenByGroup.removeAll()
        lastGlobalStopTime = 0
        lastCautionSpokenByGroup.removeAll()
        lastGlobalCautionTime = 0
    }

    /// Ingests a 50 Hz CoreMotion reading to update step-derived walking speed and turn direction.
    @discardableResult
    func ingestMotion(_ reading: MotionReading) -> MotionEstimate {
        lock.lock()
        defer { lock.unlock() }

        latestPitchDeg = reading.pitchDeg
        if reading.headingDeg >= 0 {
            latestHeadingDeg = reading.headingDeg
        }
        smoothedYawRateDegPerSec = 0.30 * reading.yawRateDegPerSec + 0.70 * smoothedYawRateDegPerSec

        prevFilteredAccelG = filteredAccelG
        filteredAccelG = 0.35 * reading.verticalAccelG + 0.65 * filteredAccelG

        if filteredAccelG <= stepTroughThresholdG {
            armedByTrough = true
        }

        let isRising = filteredAccelG > prevFilteredAccelG
        if armedByTrough && wasRising && !isRising && prevFilteredAccelG >= stepPeakThresholdG {
            if reading.timestamp - lastStepTime >= minStepIntervalSec {
                lastStepTime = reading.timestamp
                totalSteps += 1
                recentStepTimes.append(reading.timestamp)
                armedByTrough = false
            }
        }
        wasRising = isRising

        recentStepTimes.removeAll { reading.timestamp - $0 > cadenceWindowSec }

        let targetSpeed: Double
        if recentStepTimes.count >= 2 && (reading.timestamp - lastStepTime) <= 1.65 {
            cadenceHz = Double(recentStepTimes.count) / cadenceWindowSec
            targetSpeed = min(2.2, cadenceHz * strideLengthM)
        } else if recentStepTimes.count == 1 && (reading.timestamp - lastStepTime) <= 1.25 {
            cadenceHz = 0.55
            targetSpeed = 0.40
        } else {
            cadenceHz = 0
            targetSpeed = 0
        }

        walkingSpeedMps = 0.25 * targetSpeed + 0.75 * walkingSpeedMps
        if walkingSpeedMps < 0.08 {
            walkingSpeedMps = 0
        }

        return MotionEstimate(
            walkingSpeedMps: (walkingSpeedMps * 100).rounded() / 100,
            cadenceStepsPerSec: (cadenceHz * 10).rounded() / 10,
            totalSteps: totalSteps,
            yawRateDegPerSec: smoothedYawRateDegPerSec.rounded(),
            headingDeg: latestHeadingDeg.rounded(),
            pitchDeg: latestPitchDeg.rounded()
        )
    }

    func currentMotionEstimate() -> MotionEstimate {
        lock.lock()
        defer { lock.unlock() }
        return MotionEstimate(
            walkingSpeedMps: (walkingSpeedMps * 100).rounded() / 100,
            cadenceStepsPerSec: (cadenceHz * 10).rounded() / 10,
            totalSteps: totalSteps,
            yawRateDegPerSec: smoothedYawRateDegPerSec.rounded(),
            headingDeg: latestHeadingDeg.rounded(),
            pitchDeg: latestPitchDeg.rounded()
        )
    }

    /// Evaluates tracked YOLO obstacles against current walking speed, turn direction, TTC, and hysteresis.
    func evaluate(obstacles: [YoloObstacle], now: Double = CACurrentMediaTime()) -> ControlDecision {
        lock.lock()
        defer { lock.unlock() }

        guard !obstacles.isEmpty else {
            activeStopGroup = nil
            if latchedStaticStopGroup != nil && (now - lastStaticStopSeenTime) >= staticLatchAbsenceClearSec {
                latchedStaticStopGroup = nil
            }
            activeCautionGroup = nil
            return ControlDecision(
                level: .none,
                spokenMessage: nil,
                obstacleLabelSv: nil,
                directionSv: nil,
                distanceM: nil,
                timeToCollisionSec: nil,
                shouldSpeakNow: false
            )
        }

        let inStartupGrace = sessionStartTime > 0 && (now - sessionStartTime) < startupStaticGraceSec
        let turnShift = max(-0.10, min(0.10, -smoothedYawRateDegPerSec * 0.0022))
        let corridorCenter = 0.50 + turnShift
        let userIsWalking = walkingSpeedMps >= 0.20

        struct Candidate {
            let obstacle: YoloObstacle
            let groupKey: String
            let ttcSec: Double
            let offsetFromCenter: Double
            let visualClosing: Double
            let isStopThreat: Bool
            let isCautionThreat: Bool
        }

        var bestStop: Candidate?
        var bestCaution: Candidate?
        var closestInfo: (obs: YoloObstacle, ttc: Double)?

        for obs in obstacles {
            let groupKey = Self.cooldownGroupKey(for: obs.className)
            let offset = obs.centerX - corridorCenter
            let absOffset = abs(offset)
            let boxHalfWidth = Double(obs.boundingBox.width) * 0.5
            let edgeOffset = max(0.0, absOffset - boxHalfWidth * 0.50)

            let inStopCorridor = edgeOffset <= 0.22
            let inCautionCorridor = edgeOffset <= 0.34

            let visualClosing = max(0.0, obs.visualClosingSpeedMps)
            let effectiveSpeed: Double
            if obs.isMovingClass {
                let fusedClosing = 0.60 * walkingSpeedMps + 0.40 * visualClosing
                effectiveSpeed = max(0.35, max(fusedClosing, visualClosing * 0.90))
            } else if userIsWalking {
                let fusedClosing = 0.65 * walkingSpeedMps + 0.35 * visualClosing
                effectiveSpeed = max(0.35, fusedClosing)
            } else {
                // Static obstacle while user is standing still: ignore minor box jitter,
                // only count strong sustained visual approach (>= 0.55 m/s).
                effectiveSpeed = visualClosing >= 0.55 ? visualClosing * 0.80 : 0.10
            }
            let ttc = obs.estimatedDistanceM / effectiveSpeed

            if closestInfo == nil || obs.estimatedDistanceM < closestInfo!.obs.estimatedDistanceM {
                closestInfo = (obs, ttc)
            }

            let isActiveStopSame = (activeStopGroup == groupKey)
            let isStopThreat: Bool
            if obs.isMovingClass {
                let ttcLim = isActiveStopSame ? movingStopTtcReleaseSec : movingStopTtcTriggerSec
                let distLim = isActiveStopSame ? movingStopDistanceReleaseM : movingStopDistanceTriggerM
                let approachingFast = visualClosing >= 0.35
                isStopThreat = inStopCorridor && (
                    obs.estimatedDistanceM <= distLim
                    || ((userIsWalking || approachingFast) && ttc <= ttcLim)
                )
            } else {
                let ttcLim = isActiveStopSame ? staticStopTtcReleaseSec : staticStopTtcTriggerSec
                let distLim = isActiveStopSame ? staticStopDistanceReleaseM : staticStopDistanceTriggerM
                let fillsVertical = obs.boundingBox.height >= 0.74 && obs.boundingBox.minY <= 0.10
                isStopThreat = inStopCorridor && (
                    obs.estimatedDistanceM <= distLim
                    || (userIsWalking && ttc <= ttcLim)
                    || fillsVertical
                )
            }

            let isActiveCautionSame = (activeCautionGroup == groupKey)
            let cautionTtcLimit = isActiveCautionSame ? cautionTtcReleaseSec : cautionTtcTriggerSec
            let isCautionThreat = inCautionCorridor
                && obs.consecutiveFrames >= 3
                && (obs.estimatedDistanceM <= cautionDistanceTriggerM || (userIsWalking && ttc <= cautionTtcLimit))

            let cand = Candidate(
                obstacle: obs,
                groupKey: groupKey,
                ttcSec: ttc,
                offsetFromCenter: offset,
                visualClosing: visualClosing,
                isStopThreat: isStopThreat,
                isCautionThreat: isCautionThreat
            )

            if isStopThreat {
                if bestStop == nil || cand.ttcSec < bestStop!.ttcSec {
                    bestStop = cand
                }
            } else if isCautionThreat {
                if bestCaution == nil || cand.ttcSec < bestCaution!.ttcSec {
                    bestCaution = cand
                }
            }
        }

        // Priority 1: ACUTE STOP
        if let stop = bestStop {
            let obs = stop.obstacle
            let group = stop.groupKey
            let lastGroupSpoken = lastStopSpokenByGroup[group] ?? 0
            let groupReady = (now - lastGroupSpoken) >= stopCooldownSameGroupSec
            let fastApproachingHazard = obs.isMovingClass && stop.visualClosing >= 0.75
            let globalReady = fastApproachingHazard || (now - lastGlobalStopTime) >= globalStopGapSec

            if !obs.isMovingClass {
                lastStaticStopSeenTime = now
            }

            // Anti-nagging rule: if user already stopped for this static obstacle/furniture group,
            // stay silent until user genuinely resumes walking (new steps AFTER natural 1.2s braking window)
            // OR strong sustained forward approach after 1.5s, OR obstacle leaves stop zone >= 1.2s.
            let blockedByStaticLatch: Bool
            if !obs.isMovingClass && latchedStaticStopGroup == group {
                let resumedWalkingAfterBrake = userIsWalking
                    && recentStepTimes.count >= 2
                    && lastStepTime > (latchedStaticStopTime + 1.2)
                let strongApproachAfterWait = (now - latchedStaticStopTime) >= 1.5 && stop.visualClosing >= 0.45
                if resumedWalkingAfterBrake || strongApproachAfterWait {
                    latchedStaticStopGroup = nil
                    blockedByStaticLatch = false
                } else {
                    blockedByStaticLatch = true
                }
            } else {
                blockedByStaticLatch = false
            }

            // During the first 1.6s right after pressing Start, don't blast static furniture stop while lifting phone
            let blockedByStartup = !obs.isMovingClass && inStartupGrace && !userIsWalking

            let shouldSpeak = !blockedByStaticLatch && !blockedByStartup && groupReady && globalReady
            activeStopGroup = group
            activeCautionGroup = nil

            if shouldSpeak {
                lastStopSpokenByGroup[group] = now
                lastGlobalStopTime = now
                if !obs.isMovingClass {
                    latchedStaticStopGroup = group
                    latchedStaticStopTime = now
                    lastStaticStopSeenTime = now
                }
            }

            let dir = Self.directionLabelSv(offset: stop.offsetFromCenter)
            return ControlDecision(
                level: .acuteStop,
                spokenMessage: "Stanna! \(obs.labelSv)!",
                obstacleLabelSv: obs.labelSv,
                directionSv: dir,
                distanceM: (obs.estimatedDistanceM * 10).rounded() / 10,
                timeToCollisionSec: (stop.ttcSec * 10).rounded() / 10,
                shouldSpeakNow: shouldSpeak
            )
        } else {
            activeStopGroup = nil
            if latchedStaticStopGroup != nil && (now - lastStaticStopSeenTime) >= staticLatchAbsenceClearSec {
                latchedStaticStopGroup = nil
            }
        }

        // Priority 2: CAUTION (calm early warning — primary indoor guidance)
        if let caution = bestCaution {
            let obs = caution.obstacle
            let group = caution.groupKey
            let lastClassSpoken = lastCautionSpokenByGroup[group] ?? 0
            let classReady = (now - lastClassSpoken) >= cautionCooldownSameGroupSec
            let globalReady = (now - lastGlobalCautionTime) >= globalCautionGapSec
            // Never burn a caution cooldown while the 2.2s acute-stop state lock is still active
            let stopGracePassed = (now - lastGlobalStopTime) >= postStopCautionGraceSec
            // Only speak caution if user is walking OR obstacle hasn't been announced in the last 9s
            let stationaryQuiet = !obs.isMovingClass && !userIsWalking && (now - lastClassSpoken) < 9.0
            let startupQuiet = !obs.isMovingClass && inStartupGrace
            let shouldSpeak = !startupQuiet && !stationaryQuiet && stopGracePassed && classReady && globalReady

            activeCautionGroup = group
            if shouldSpeak {
                lastCautionSpokenByGroup[group] = now
                lastGlobalCautionTime = now
            }

            let dir = Self.directionLabelSv(offset: caution.offsetFromCenter)
            let distText = Self.spokenMetersSv(obs.estimatedDistanceM)
            let msg = "\(obs.labelSv), \(dir), \(distText)."

            return ControlDecision(
                level: .caution,
                spokenMessage: msg,
                obstacleLabelSv: obs.labelSv,
                directionSv: dir,
                distanceM: (obs.estimatedDistanceM * 10).rounded() / 10,
                timeToCollisionSec: (caution.ttcSec * 10).rounded() / 10,
                shouldSpeakNow: shouldSpeak
            )
        } else {
            activeCautionGroup = nil
        }

        // Priority 3: INFO (tracked quietly for UI & metrics)
        if let info = closestInfo {
            let dir = Self.directionLabelSv(offset: info.obs.centerX - corridorCenter)
            return ControlDecision(
                level: .info,
                spokenMessage: nil,
                obstacleLabelSv: info.obs.labelSv,
                directionSv: dir,
                distanceM: (info.obs.estimatedDistanceM * 10).rounded() / 10,
                timeToCollisionSec: (info.ttc * 10).rounded() / 10,
                shouldSpeakNow: false
            )
        }

        return ControlDecision(
            level: .none,
            spokenMessage: nil,
            obstacleLabelSv: nil,
            directionSv: nil,
            distanceM: nil,
            timeToCollisionSec: nil,
            shouldSpeakNow: false
        )
    }

    /// Groups visually confusable indoor furniture classes together so sofa/bed/chair flips
    /// on the same piece of furniture share a single cooldown & static stop latch.
    private static func cooldownGroupKey(for className: String) -> String {
        switch className {
        case "chair", "couch", "dining table", "bed", "bench", "tv":
            return "indoor_furniture"
        case "car", "bus", "truck", "motorcycle":
            return "motor_vehicle"
        default:
            return className
        }
    }

    private static func directionLabelSv(offset: Double) -> String {
        if offset < -0.14 {
            return "till vänster"
        } else if offset > 0.14 {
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

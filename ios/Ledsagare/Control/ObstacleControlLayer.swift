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
/// - Estimates walking speed via step detection (steps * stride length), NEVER raw accelerometer integration.
/// - Uses gyro yaw rate + heading to bias the forward hazard corridor along walking direction.
/// - Fuses walking speed with YOLO visual box-growth closing speed via a complementary filter.
/// - Applies hysteresis and per-class cooldowns so warnings never chatter.
/// - Never disables YOLO.
final class ObstacleControlLayer {
    /// Initial baseline stride length in meters (starting estimate to be calibrated on real walks).
    private let strideLengthM: Double = 0.65
    /// Minimum vertical acceleration peak (g) to count as a walking footstep.
    private let stepPeakThresholdG: Double = 0.16
    /// Minimum interval between consecutive footsteps (prevents double-counting one impact).
    private let minStepIntervalSec: Double = 0.32
    /// Sliding time window for cadence calculation.
    private let cadenceWindowSec: Double = 2.6

    /// Baseline Time-to-Collision thresholds (starting values to calibrate on iPhone 13 mini).
    private let stopTtcTriggerSec: Double = 1.15
    private let stopTtcReleaseSec: Double = 1.60
    private let stopDistanceTriggerM: Double = 0.90
    private let stopDistanceReleaseM: Double = 1.25

    private let cautionTtcTriggerSec: Double = 2.15
    private let cautionTtcReleaseSec: Double = 2.75
    private let cautionDistanceTriggerM: Double = 2.35

    private let stopCooldownSameClassSec: Double = 2.8
    private let cautionCooldownSameClassSec: Double = 4.6
    private let globalCautionGapSec: Double = 2.4

    private let lock = NSLock()

    // Step detector state
    private var filteredAccelG: Double = 0
    private var prevFilteredAccelG: Double = 0
    private var wasRising = false
    private var lastStepTime: Double = 0
    private var recentStepTimes: [Double] = []
    private var totalSteps = 0
    private var walkingSpeedMps: Double = 0
    private var cadenceHz: Double = 0

    // Attitude / turn state
    private var smoothedYawRateDegPerSec: Double = 0
    private var latestHeadingDeg: Double = -1
    private var latestPitchDeg: Double = 0

    // Hysteresis & cooldown state
    private var activeStopClass: String?
    private var activeCautionClass: String?
    private var lastStopSpokenByClass: [String: Double] = [:]
    private var lastCautionSpokenByClass: [String: Double] = [:]
    private var lastGlobalCautionTime: Double = 0

    func reset() {
        lock.lock()
        defer { lock.unlock() }
        filteredAccelG = 0
        prevFilteredAccelG = 0
        wasRising = false
        lastStepTime = 0
        recentStepTimes.removeAll(keepingCapacity: true)
        totalSteps = 0
        walkingSpeedMps = 0
        cadenceHz = 0
        smoothedYawRateDegPerSec = 0
        latestHeadingDeg = -1
        latestPitchDeg = 0
        activeStopClass = nil
        activeCautionClass = nil
        lastStopSpokenByClass.removeAll()
        lastCautionSpokenByClass.removeAll()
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
        // Smooth gyro turn rate (complementary low-pass)
        smoothedYawRateDegPerSec = 0.30 * reading.yawRateDegPerSec + 0.70 * smoothedYawRateDegPerSec

        // Low-pass filter vertical acceleration for clean footstep peak detection
        prevFilteredAccelG = filteredAccelG
        filteredAccelG = 0.35 * reading.verticalAccelG + 0.65 * filteredAccelG

        let isRising = filteredAccelG > prevFilteredAccelG
        // Local peak just occurred when slope changes from rising -> falling above threshold
        if wasRising && !isRising && prevFilteredAccelG >= stepPeakThresholdG {
            if reading.timestamp - lastStepTime >= minStepIntervalSec {
                lastStepTime = reading.timestamp
                totalSteps += 1
                recentStepTimes.append(reading.timestamp)
            }
        }
        wasRising = isRising

        // Keep only footsteps inside the sliding cadence window
        recentStepTimes.removeAll { reading.timestamp - $0 > cadenceWindowSec }

        let targetSpeed: Double
        if recentStepTimes.count >= 2 && (reading.timestamp - lastStepTime) <= 1.65 {
            cadenceHz = Double(recentStepTimes.count) / cadenceWindowSec
            targetSpeed = min(2.2, cadenceHz * strideLengthM)
        } else if recentStepTimes.count == 1 && (reading.timestamp - lastStepTime) <= 1.25 {
            cadenceHz = 0.6
            targetSpeed = 0.45
        } else {
            cadenceHz = 0
            targetSpeed = 0
        }

        // Smooth walking speed estimate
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
            activeStopClass = nil
            activeCautionClass = nil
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

        // Shift forward corridor center slightly into the direction the user is actively turning
        let turnShift = max(-0.10, min(0.10, -smoothedYawRateDegPerSec * 0.0022))
        let corridorCenter = 0.50 + turnShift

        // Score each obstacle by Time-to-Collision along walking corridor
        struct Candidate {
            let obstacle: YoloObstacle
            let ttcSec: Double
            let offsetFromCenter: Double
            let inStopCorridor: Bool
            let inCautionCorridor: Bool
            let isStopThreat: Bool
            let isCautionThreat: Bool
        }

        var bestStop: Candidate?
        var bestCaution: Candidate?
        var closestInfo: (obs: YoloObstacle, ttc: Double)?

        for obs in obstacles {
            let offset = obs.centerX - corridorCenter
            let absOffset = abs(offset)
            let boxHalfWidth = Double(obs.boundingBox.width) * 0.5
            // Effective lateral distance from walking path centerline to nearest edge of obstacle
            let edgeOffset = max(0.0, absOffset - boxHalfWidth * 0.55)

            let inStopCorridor = edgeOffset <= 0.24
            let inCautionCorridor = edgeOffset <= 0.34

            // Complementary filter fusing step-derived walking speed + visual box-growth closing speed.
            // If an external object (bike, car, person) approaches faster than user walks, honor it immediately.
            let visualClosing = max(0.0, obs.visualClosingSpeedMps)
            let fusedClosing = 0.55 * walkingSpeedMps + 0.45 * visualClosing
            // Minimum baseline closing speed of 0.45 m/s so static close obstacles still warn when user shifts slowly.
            let effectiveSpeed = max(0.45, max(fusedClosing, visualClosing * 0.85))
            let ttc = obs.estimatedDistanceM / effectiveSpeed

            if closestInfo == nil || obs.estimatedDistanceM < closestInfo!.obs.estimatedDistanceM {
                closestInfo = (obs, ttc)
            }

            let isActiveStopSame = (activeStopClass == obs.className)
            let stopTtcLimit = isActiveStopSame ? stopTtcReleaseSec : stopTtcTriggerSec
            let stopDistLimit = isActiveStopSame ? stopDistanceReleaseM : stopDistanceTriggerM

            let fillsScreen = obs.boundingBox.height >= 0.62 || (obs.boundingBox.width * obs.boundingBox.height) >= 0.38
            let isStopThreat = inStopCorridor && (ttc <= stopTtcLimit || obs.estimatedDistanceM <= stopDistLimit || fillsScreen)

            let isActiveCautionSame = (activeCautionClass == obs.className)
            let cautionTtcLimit = isActiveCautionSame ? cautionTtcReleaseSec : cautionTtcTriggerSec
            let isCautionThreat = inCautionCorridor
                && obs.consecutiveFrames >= 3
                && (ttc <= cautionTtcLimit || obs.estimatedDistanceM <= cautionDistanceTriggerM)

            let cand = Candidate(
                obstacle: obs,
                ttcSec: ttc,
                offsetFromCenter: offset,
                inStopCorridor: inStopCorridor,
                inCautionCorridor: inCautionCorridor,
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

        // Priority 1: ACUTE STOP (always overrides everything)
        if let stop = bestStop {
            let obs = stop.obstacle
            let lastSpoken = lastStopSpokenByClass[obs.className] ?? 0
            let shouldSpeak = (now - lastSpoken) >= stopCooldownSameClassSec
            activeStopClass = obs.className
            activeCautionClass = nil
            if shouldSpeak {
                lastStopSpokenByClass[obs.className] = now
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
            activeStopClass = nil
        }

        // Priority 2: CAUTION (short calm Swedish guidance)
        if let caution = bestCaution {
            let obs = caution.obstacle
            let lastClassSpoken = lastCautionSpokenByClass[obs.className] ?? 0
            let classReady = (now - lastClassSpoken) >= cautionCooldownSameClassSec
            let globalReady = (now - lastGlobalCautionTime) >= globalCautionGapSec
            let shouldSpeak = classReady && globalReady

            activeCautionClass = obs.className
            if shouldSpeak {
                lastCautionSpokenByClass[obs.className] = now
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
            activeCautionClass = nil
        }

        // Priority 3: INFO (tracked quietly for UI & metrics; never speaks unprompted)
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

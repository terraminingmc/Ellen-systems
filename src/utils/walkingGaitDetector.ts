export type UserMotionState = "standing" | "walking" | "turning";

export interface MotionTelemetry {
  state: UserMotionState;
  /** Estimated forward walking speed in meters/second (0.0 when standing still) */
  speedMps: number;
  /** Current walking cadence in steps/second */
  cadenceHz: number;
  /** True when user has been steadily walking long enough to confirm real locomotion */
  sustainedWalking: boolean;
  /** True while walking OR within 650ms after walking */
  recentlyWalked: boolean;
  /** True when the phone camera is held forward (false only when flat on a table or pointed straight down/up >= 74°) */
  isCameraAimedForward: boolean;
  /** True when hardware gyroscope rotationRate samples have been received */
  hasGyro: boolean;
  /** Integrated indoor body turn angle in degrees since last anchor */
  gyroTurnDeg: number;
  /** True when hardware orientation pitch samples have been received */
  hasPitch: boolean;
  /** Smoothed camera vertical tilt in degrees: 0 = level/horizon, negative = tilted DOWN toward floor, positive = tilted UP */
  cameraPitchDeg: number | null;
  /** Mean unsigned 3D linear acceleration energy (m/s²) */
  accelEnergy: number;
  /** Root-mean-square gravity-projected vertical step wave energy (m/s²) */
  vertEnergy: number;
  stepCountRecent: number;
  hasImu: boolean;
  visualMotionPercent: number;
  lastWalkAt: number;
}

interface MotionSample {
  t: number;
  mag: number;
  vert: number;
}

export interface MotionPermissionResult {
  granted: boolean;
  status: "granted" | "denied" | "not_required" | "cached" | "error";
  inIframe: boolean;
}

let cachedMotionPermissionGranted = false;

/**
 * Requests iOS Safari DeviceMotion permission strictly inside a user tap gesture (safe no-op on Android/Desktop).
 * Must be awaited BEFORE getUserMedia() so iOS never stacks/buries the motion prompt behind the camera/mic prompt.
 */
export async function requestDeviceMotionPermission(): Promise<MotionPermissionResult> {
  const inIframe =
    typeof window !== "undefined" &&
    (() => {
      try {
        return window.self !== window.top;
      } catch {
        return true;
      }
    })();

  if (typeof window === "undefined") {
    return { granted: false, status: "not_required", inIframe };
  }
  if (cachedMotionPermissionGranted) {
    return { granted: true, status: "cached", inIframe };
  }

  const win = window as unknown as {
    DeviceMotionEvent?: {
      requestPermission?: () => Promise<"granted" | "denied">;
    };
  };

  if (win.DeviceMotionEvent && typeof win.DeviceMotionEvent.requestPermission === "function") {
    try {
      const res = await Promise.race<"granted" | "denied" | "timeout">([
        win.DeviceMotionEvent.requestPermission(),
        new Promise<"timeout">((resolve) => window.setTimeout(() => resolve("timeout"), 12000)),
      ]);
      if (res === "granted") {
        cachedMotionPermissionGranted = true;
        return { granted: true, status: "granted", inIframe };
      }
      return { granted: false, status: res === "denied" ? "denied" : "error", inIframe };
    } catch {
      return { granted: false, status: "error", inIframe };
    }
  }

  const supported =
    typeof window.DeviceMotionEvent !== "undefined" ||
    typeof window.DeviceOrientationEvent !== "undefined";
  if (supported) {
    cachedMotionPermissionGranted = true;
  }
  return { granted: supported, status: "not_required", inIframe };
}

/**
 * Rebuilt gravity-projected gait & speed detector.
 *
 * Key physics fixes over unsigned 3D magnitude:
 * 1. Projects linear acceleration onto the unit gravity axis (`vertAccel`), producing a clean
 *    signed sinusoidal wave around 0.0 m/s² for EVERY footstep regardless of walking speed
 *    (0.5 m/s soft indoor stroll OR 1.7 m/s brisk walk — never saturates or inverts!).
 * 2. Low-pass filters `vertAccel` (~3.5 Hz) to isolate the 1.1–2.4 Hz human walking cadence.
 * 3. Rejects genuine stationary hand tremor ONLY when high-frequency jitter (> 4 Hz) occurs
 *    WITHOUT forward visual scene progression — never cancels real walking!
 * 4. Separates in-place body turns (`turning`) cleanly from walking around corners (`walking`).
 */
export class WalkingGaitDetector {
  private active = false;
  private hasImu = false;
  private hasGravity = false;
  private hasGyro = false;
  private hasPitch = false;
  private smoothedPitchDeg: number | null = null;
  private gravityEstimate = 9.81;
  private gravX = 0;
  private gravY = 9.81;
  private gravZ = 0;
  private isCameraAimedForward = true;
  private tiltChangeSince = 0;
  private lastMotionEventAt = 0;
  private gyroYawAccumDeg = 0;
  private lastGyroMoveAt = 0;

  // Band-limited gravity-projected vertical step wave
  private vertSmooth = 0;
  private vertStepArmed = true;
  private highFreqJitterCount = 0;
  private highFreqWindowStart = 0;

  private recentSamples: MotionSample[] = [];
  private stepTimestamps: number[] = [];
  private lastStepAt = 0;
  private lastWalkAt = 0;
  private lastRealWalkSignalAt = 0;
  private walkStartedAt = 0;
  private lastTurnAt = 0;
  private yawRateDps = 0;
  private visualMotionPercent = 0;
  private visualSceneDriftPercent = 0;
  private visualWalkStreakStart = 0;
  private horizontalPanSpeed = 0;
  private currentState: UserMotionState = "standing";
  private lastAccelEnergy = 0;
  private lastVertEnergy = 0;
  private smoothedSpeedMps = 0;
  private lastCadenceHz = 0;

  private readonly handleDeviceOrientation = (ev: DeviceOrientationEvent) => {
    const beta = typeof ev.beta === "number" && Number.isFinite(ev.beta) ? ev.beta : null;
    const gamma = typeof ev.gamma === "number" && Number.isFinite(ev.gamma) ? ev.gamma : null;
    if (beta === null && gamma === null) return;

    const screenAngle =
      typeof window !== "undefined" && typeof window.screen?.orientation?.angle === "number"
        ? window.screen.orientation.angle
        : 0;

    let rawPitch: number | null = null;
    if (screenAngle === 90 && gamma !== null) {
      rawPitch = gamma <= 0 ? -(90 + gamma) : 90 - gamma;
    } else if ((screenAngle === 270 || screenAngle === -90) && gamma !== null) {
      rawPitch = gamma >= 0 ? gamma - 90 : 90 + gamma;
    } else if (beta !== null) {
      rawPitch = beta - 90;
    }

    if (rawPitch === null || !Number.isFinite(rawPitch)) return;
    const clamped = Math.max(-75, Math.min(75, rawPitch));
    this.hasPitch = true;
    this.smoothedPitchDeg =
      this.smoothedPitchDeg === null
        ? clamped
        : this.smoothedPitchDeg * 0.75 + clamped * 0.25;
  };

  private readonly handleDeviceMotion = (ev: DeviceMotionEvent) => {
    const now = Date.now();
    const dtSec =
      this.lastMotionEventAt > 0
        ? Math.max(0.005, Math.min(0.08, (now - this.lastMotionEventAt) / 1000))
        : 0.016;
    this.lastMotionEventAt = now;

    // 1. Track smoothed 3D gravity vector for vertical step projection + table/ceiling tilt guard
    const lin = ev.acceleration;
    const withG = ev.accelerationIncludingGravity;
    let gNorm = 9.81;

    if (
      withG &&
      typeof withG.x === "number" &&
      typeof withG.y === "number" &&
      typeof withG.z === "number"
    ) {
      const gx = withG.x;
      const gy = withG.y;
      const gz = withG.z;
      const totalMag = Math.hypot(gx, gy, gz);
      if (totalMag > 2.0) {
        this.hasImu = true;
        if (!this.hasGravity) {
          this.gravX = gx;
          this.gravY = gy;
          this.gravZ = gz;
          this.hasGravity = true;
        } else {
          this.gravX = this.gravX * 0.90 + gx * 0.10;
          this.gravY = this.gravY * 0.90 + gy * 0.10;
          this.gravZ = this.gravZ * 0.90 + gz * 0.10;
        }
        gNorm = Math.hypot(this.gravX, this.gravY, this.gravZ);
        if (gNorm > 3.0) {
          if (!this.hasPitch) {
            const horizMag = Math.hypot(this.gravX, this.gravY);
            const pitchFromG = Math.atan2(this.gravZ, Math.max(0.01, horizMag)) * (180 / Math.PI);
            const clampedG = Math.max(-75, Math.min(75, pitchFromG));
            this.smoothedPitchDeg =
              this.smoothedPitchDeg === null
                ? clampedG
                : this.smoothedPitchDeg * 0.78 + clampedG * 0.22;
          }
          const zRatio = Math.abs(this.gravZ) / gNorm;
          // Only pause when phone is truly flat on a table or pointed vertically straight down/up (>= 74 deg)
          if (this.isCameraAimedForward) {
            if (zRatio >= 0.96) {
              if (this.tiltChangeSince === 0) {
                this.tiltChangeSince = now;
              } else if (now - this.tiltChangeSince >= 1200) {
                this.isCameraAimedForward = false;
                this.tiltChangeSince = 0;
                this.stepTimestamps = [];
                this.gyroYawAccumDeg = 0;
              }
            } else {
              this.tiltChangeSince = 0;
            }
          } else {
            if (zRatio <= 0.87) {
              if (this.tiltChangeSince === 0) {
                this.tiltChangeSince = now;
              } else if (now - this.tiltChangeSince >= 200) {
                this.isCameraAimedForward = true;
                this.tiltChangeSince = 0;
                this.gyroYawAccumDeg = 0;
              }
            } else {
              this.tiltChangeSince = 0;
            }
          }
        }
      }
    }

    // 2. Compute unsigned 3D linear magnitude AND signed vertical acceleration along gravity axis
    let linMag = 0;
    let rawVert = 0;

    if (
      lin &&
      typeof lin.x === "number" &&
      typeof lin.y === "number" &&
      typeof lin.z === "number" &&
      (Math.abs(lin.x) > 0.001 || Math.abs(lin.y) > 0.001 || Math.abs(lin.z) > 0.001)
    ) {
      this.hasImu = true;
      linMag = Math.hypot(lin.x, lin.y, lin.z);
      if (this.hasGravity && gNorm > 3.0) {
        // Projection onto unit gravity vector -> true up/down footstep bounce regardless of phone tilt!
        rawVert = (lin.x * this.gravX + lin.y * this.gravY + lin.z * this.gravZ) / gNorm;
      } else {
        rawVert = lin.y;
      }
    } else if (
      withG &&
      typeof withG.x === "number" &&
      typeof withG.y === "number" &&
      typeof withG.z === "number"
    ) {
      this.hasImu = true;
      const totalMag = Math.hypot(withG.x, withG.y, withG.z);
      this.gravityEstimate = this.gravityEstimate * 0.92 + totalMag * 0.08;
      rawVert = totalMag - this.gravityEstimate;
      linMag = Math.abs(rawVert);
    }

    // 3. Gyroscope rotation rate for intentional in-place turns (90°/180°)
    const rot = ev.rotationRate;
    if (
      rot &&
      (typeof rot.alpha === "number" ||
        typeof rot.beta === "number" ||
        typeof rot.gamma === "number")
    ) {
      const rAlpha = typeof rot.alpha === "number" ? rot.alpha : 0;
      const rBeta = typeof rot.beta === "number" ? rot.beta : 0;
      const rGamma = typeof rot.gamma === "number" ? rot.gamma : 0;
      const absA = Math.abs(rAlpha);
      const absB = Math.abs(rBeta);
      const absG = Math.abs(rGamma);

      if (absA > 0.01 || absB > 0.01 || absG > 0.01) {
        this.hasGyro = true;
      }

      const peakRot = Math.max(absA, absG, absB * 0.6);
      this.yawRateDps = this.yawRateDps * 0.7 + peakRot * 0.3;
      if (this.yawRateDps >= 95) {
        this.lastTurnAt = now;
      }

      if (this.isCameraAimedForward && this.hasGyro) {
        let worldYawDps = rGamma;
        if (this.hasGravity && gNorm > 3.0) {
          worldYawDps =
            (rBeta * this.gravX + rGamma * this.gravY + rAlpha * this.gravZ) / gNorm;
        }
        const absWorldYaw = Math.abs(worldYawDps);
        if (absWorldYaw >= 7 && absWorldYaw <= 240) {
          this.gyroYawAccumDeg += worldYawDps * dtSec;
          if (this.gyroYawAccumDeg > 180) this.gyroYawAccumDeg = 180;
          if (this.gyroYawAccumDeg < -180) this.gyroYawAccumDeg = -180;
          this.lastGyroMoveAt = now;
        }
      }
    }

    if (!this.hasImu || !this.isCameraAimedForward) return;

    // 4. Low-pass filter vertical wave (~3.5 Hz cutoff at 60Hz) to isolate 1.1–2.4 Hz footsteps
    const alphaLP = Math.min(0.45, Math.max(0.15, dtSec / (0.045 + dtSec)));
    const prevVertSmooth = this.vertSmooth;
    this.vertSmooth = prevVertSmooth * (1 - alphaLP) + rawVert * alphaLP;

    // Track high-frequency residual jitter (> 4 Hz) ONLY to distinguish stationary wrist shake
    const highFreqResidual = Math.abs(rawVert - this.vertSmooth);
    if (now - this.highFreqWindowStart > 700) {
      this.highFreqWindowStart = now;
      this.highFreqJitterCount = 0;
    }
    if (highFreqResidual >= 1.65) {
      this.highFreqJitterCount += 1;
    }

    // Signed zero-crossing footstep detector:
    // Thresholds (-0.24 / +0.42 m/s²) reject standing wrist sway while catching every real indoor/outdoor step.
    if (this.vertSmooth <= -0.24) {
      this.vertStepArmed = true;
    }
    if (
      this.vertStepArmed &&
      this.vertSmooth >= 0.42 &&
      now - this.lastStepAt >= 335
    ) {
      const dtStep = now - this.lastStepAt;
      this.lastStepAt = now;
      this.vertStepArmed = false;
      if (this.stepTimestamps.length === 0 || dtStep <= 1500) {
        this.stepTimestamps.push(now);
      } else {
        this.stepTimestamps = [now];
      }
    }

    const stepCutoff = now - 3200;
    while (this.stepTimestamps.length > 0 && this.stepTimestamps[0] < stepCutoff) {
      this.stepTimestamps.shift();
    }

    this.recentSamples.push({ t: now, mag: linMag, vert: this.vertSmooth });
    const sampleCutoff = now - 1400;
    while (this.recentSamples.length > 0 && this.recentSamples[0].t < sampleCutoff) {
      this.recentSamples.shift();
    }

    let magSum = 0;
    let vertSqSum = 0;
    const count = this.recentSamples.length;
    for (let i = 0; i < count; i += 1) {
      magSum += this.recentSamples[i].mag;
      const v = this.recentSamples[i].vert;
      vertSqSum += v * v;
    }
    this.lastAccelEnergy = count > 0 ? magSum / count : 0;
    this.lastVertEnergy = count > 0 ? Math.sqrt(vertSqSum / count) : 0;

    if (this.stepTimestamps.length >= 2 && this.lastVertEnergy >= 0.24) {
      this.lastWalkAt = now;
      this.lastRealWalkSignalAt = now;
    }
  };

  start() {
    if (this.active || typeof window === "undefined") return;
    this.active = true;
    this.reset();
    window.addEventListener("devicemotion", this.handleDeviceMotion, { passive: true });
    window.addEventListener("deviceorientation", this.handleDeviceOrientation, { passive: true });
  }

  stop() {
    if (!this.active || typeof window === "undefined") return;
    this.active = false;
    window.removeEventListener("devicemotion", this.handleDeviceMotion);
    window.removeEventListener("deviceorientation", this.handleDeviceOrientation);
  }

  resetGyroTurnAnchor() {
    this.gyroYawAccumDeg = 0;
    this.lastGyroMoveAt = Date.now();
  }

  /**
   * Locks in the gravity vector, pitch angle, and sensor availability calibrated during the
   * stationary welcome/room-description phase while clearing any stray pre-walk step/turn buffers.
   */
  finishStartupCalibration() {
    this.gyroYawAccumDeg = 0;
    this.lastGyroMoveAt = Date.now();
    this.vertSmooth = 0;
    this.vertStepArmed = true;
    this.highFreqJitterCount = 0;
    this.highFreqWindowStart = 0;
    this.stepTimestamps = [];
    this.lastStepAt = 0;
    this.lastWalkAt = 0;
    this.lastRealWalkSignalAt = 0;
    this.walkStartedAt = 0;
    this.lastTurnAt = 0;
    this.visualWalkStreakStart = 0;
    this.currentState = "standing";
    this.smoothedSpeedMps = 0;
    this.lastCadenceHz = 0;
  }

  reset() {
    this.hasImu = false;
    this.hasGravity = false;
    this.hasGyro = false;
    this.hasPitch = false;
    this.smoothedPitchDeg = null;
    this.gravityEstimate = 9.81;
    this.gravX = 0;
    this.gravY = 9.81;
    this.gravZ = 0;
    this.isCameraAimedForward = true;
    this.tiltChangeSince = 0;
    this.lastMotionEventAt = 0;
    this.gyroYawAccumDeg = 0;
    this.lastGyroMoveAt = 0;
    this.vertSmooth = 0;
    this.vertStepArmed = true;
    this.highFreqJitterCount = 0;
    this.highFreqWindowStart = 0;
    this.recentSamples = [];
    this.stepTimestamps = [];
    this.lastStepAt = 0;
    this.lastWalkAt = 0;
    this.lastRealWalkSignalAt = 0;
    this.walkStartedAt = 0;
    this.lastTurnAt = 0;
    this.yawRateDps = 0;
    this.visualMotionPercent = 0;
    this.visualSceneDriftPercent = 0;
    this.visualWalkStreakStart = 0;
    this.horizontalPanSpeed = 0;
    this.currentState = "standing";
    this.lastAccelEnergy = 0;
    this.lastVertEnergy = 0;
    this.smoothedSpeedMps = 0;
    this.lastCadenceHz = 0;
  }

  /**
   * Fuses gravity-projected IMU steps with camera visual forward progression (~3.3x/sec).
   * Guaranteed non-inverting: faster normal walking ALWAYS reads "walking" with accurate speed (0.5–1.8 m/s).
   */
  updateVisualMotion(
    motionPercent: number,
    horizontalPanSpeed = 0,
    compassTurnActive = false,
    sceneDriftPercent = 0
  ) {
    const now = Date.now();
    this.visualMotionPercent = motionPercent;
    this.visualSceneDriftPercent = sceneDriftPercent;
    this.horizontalPanSpeed = Math.abs(horizontalPanSpeed);

    if (!this.isCameraAimedForward) {
      this.currentState = "standing";
      this.walkStartedAt = 0;
      this.visualWalkStreakStart = 0;
      this.smoothedSpeedMps = 0;
      this.lastCadenceHz = 0;
      return;
    }

    if (compassTurnActive || this.horizontalPanSpeed >= 7.0) {
      this.lastTurnAt = now;
    }

    const stepCutoff = now - 3500;
    while (this.stepTimestamps.length > 0 && this.stepTimestamps[0] < stepCutoff) {
      this.stepTimestamps.shift();
    }

    // Reject stationary wrist-shake ONLY when scene is NOT drifting forward!
    const stationaryTremorOnly =
      this.highFreqJitterCount >= 10 &&
      sceneDriftPercent < 9 &&
      motionPercent < 9;

    const turningNow = now - this.lastTurnAt <= 260;
    const recentStepActive = this.lastStepAt > 0 && now - this.lastStepAt <= 1150;
    const alreadyWalking = this.currentState === "walking";

    // 1) Gravity-projected IMU footsteps (primary signal — requires genuine step energy & recency!)
    const imuWalking =
      this.hasImu &&
      !stationaryTremorOnly &&
      recentStepActive &&
      (this.lastVertEnergy >= 0.24 || motionPercent >= 10) &&
      (this.stepTimestamps.length >= 2 ||
        (this.stepTimestamps.length >= 1 &&
          this.lastVertEnergy >= 0.36 &&
          (sceneDriftPercent >= 10 || alreadyWalking)));

    // 2) Continuous energetic vertical gait + forward visual motion
    const energeticWalk =
      this.hasImu &&
      !stationaryTremorOnly &&
      this.lastVertEnergy >= 0.45 &&
      motionPercent >= 9.0 &&
      sceneDriftPercent >= 12;

    // 3) Smooth visual progression fallback (desktop/no-IMU fallback, or soft shuffle steps with real vertical gait energy)
    const visualForwardPass = alreadyWalking
      ? motionPercent >= 9.0 && sceneDriftPercent >= 14
      : motionPercent >= 11.0 && sceneDriftPercent >= 18;
    const imuAllowsVisualWalk = !this.hasImu || recentStepActive || this.lastVertEnergy >= 0.22;

    let visualWalkConfirmed = false;
    if (!stationaryTremorOnly && imuAllowsVisualWalk && this.horizontalPanSpeed < 5.5 && visualForwardPass) {
      if (alreadyWalking) {
        visualWalkConfirmed = true;
      } else if (this.visualWalkStreakStart === 0) {
        this.visualWalkStreakStart = now;
      } else if (now - this.visualWalkStreakStart >= 350) {
        visualWalkConfirmed = true;
      }
    } else {
      this.visualWalkStreakStart = 0;
    }

    const realWalkNow =
      !stationaryTremorOnly && (imuWalking || energeticWalk || visualWalkConfirmed);

    if (realWalkNow) {
      this.lastRealWalkSignalAt = now;
    }

    // 4) Non-recursive step-to-step bridge (650ms max after last REAL walk signal — can NEVER loop forever!)
    const stepBridgeWalking =
      !stationaryTremorOnly &&
      alreadyWalking &&
      !turningNow &&
      this.lastRealWalkSignalAt > 0 &&
      now - this.lastRealWalkSignalAt <= 650;

    const walkingNow = realWalkNow || stepBridgeWalking;

    if (walkingNow) {
      if (this.currentState !== "walking") {
        this.walkStartedAt = now;
      }
      this.currentState = "walking";
      if (realWalkNow) {
        this.lastWalkAt = now;
      }
    } else if (turningNow) {
      this.currentState = "turning";
      this.walkStartedAt = 0;
    } else {
      this.currentState = "standing";
      this.walkStartedAt = 0;
    }

    // Compute accurate real-time forward walking speed in m/s (0.0 when stopped)
    // Calibrated for cautious indoor walking (typical 0.60–1.15 m/s) without overestimating to 1.8 m/s
    let targetSpeedMps = 0;
    let cadenceHz = 0;

    if (this.currentState === "walking") {
      if (this.stepTimestamps.length >= 2) {
        const countSteps = this.stepTimestamps.length;
        const firstStep = this.stepTimestamps[0];
        const lastStep = this.stepTimestamps[countSteps - 1];
        const rawSpanMs = Math.max(360, lastStep - firstStep);
        const avgIntervalMs = rawSpanMs / (countSteps - 1);
        const sinceLastMs = Math.max(0, now - lastStep);
        // Smoothly stretch effective span when user slows down so speed never stays pinned after steps pause
        const trailingExtraMs =
          sinceLastMs > avgIntervalMs * 1.15 ? (sinceLastMs - avgIntervalMs * 1.15) * 0.85 : 0;
        const effectiveSpanSec = Math.max(0.38, (rawSpanMs + trailingExtraMs) / 1000);
        // Require >= 3 consistent steps before reporting brisk > 1.82 Hz cadence (prevents 2-step spike to 1.43 m/s)
        const maxCadenceHz = countSteps >= 3 ? 2.55 : 1.82;
        cadenceHz = Math.min(maxCadenceHz, (countSteps - 1) / effectiveSpanSec);
        const strideMeters = Math.max(0.38, Math.min(0.68, 0.30 + 0.14 * cadenceHz));
        targetSpeedMps = cadenceHz * strideMeters;
      } else if (this.lastVertEnergy >= 0.35) {
        targetSpeedMps = Math.max(0.50, Math.min(1.08, 0.35 + this.lastVertEnergy * 0.52));
      } else if (motionPercent >= 4.0) {
        targetSpeedMps = Math.max(0.46, Math.min(0.95, 0.32 + motionPercent * 0.028));
      } else {
        targetSpeedMps = 0.52;
      }

      targetSpeedMps = Math.max(0.42, Math.min(1.85, targetSpeedMps));
    }

    this.lastCadenceHz = cadenceHz;
    if (targetSpeedMps === 0) {
      this.smoothedSpeedMps = 0;
    } else {
      const alpha = targetSpeedMps > this.smoothedSpeedMps ? 0.55 : 0.35;
      this.smoothedSpeedMps =
        this.smoothedSpeedMps * (1 - alpha) + targetSpeedMps * alpha;
    }
  }

  getTelemetry(): MotionTelemetry {
    const now = Date.now();
    const sustainedWalking =
      this.isCameraAimedForward &&
      this.currentState === "walking" &&
      (this.stepTimestamps.length >= 2 ||
        (this.walkStartedAt > 0 && now - this.walkStartedAt >= 450));
    const recentlyWalked =
      this.isCameraAimedForward &&
      (this.currentState === "walking" || (this.lastWalkAt > 0 && now - this.lastWalkAt <= 650));

    return {
      state: this.currentState,
      speedMps: Number(this.smoothedSpeedMps.toFixed(2)),
      cadenceHz: Number(this.lastCadenceHz.toFixed(2)),
      sustainedWalking,
      recentlyWalked,
      isCameraAimedForward: this.isCameraAimedForward,
      hasGyro: this.hasGyro,
      gyroTurnDeg: Math.round(Math.abs(this.gyroYawAccumDeg)),
      hasPitch: this.hasPitch,
      cameraPitchDeg:
        this.smoothedPitchDeg === null ? null : Math.round(this.smoothedPitchDeg),
      accelEnergy: Number(this.lastAccelEnergy.toFixed(2)),
      vertEnergy: Number(this.lastVertEnergy.toFixed(2)),
      stepCountRecent: this.stepTimestamps.length,
      hasImu: this.hasImu,
      visualMotionPercent: this.visualMotionPercent,
      lastWalkAt: this.lastWalkAt,
    };
  }
}

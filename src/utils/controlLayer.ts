import type { MotionTelemetry } from "./walkingGaitDetector";
import type { DepthFrameMetrics, WorkerRawBox } from "../workers/visionWorker";
import type { CenterBarrierMetrics } from "./roomChangeDetector";

export type ObstacleDirection = "left" | "center" | "right";
export type FreeSideHint = "left" | "right" | "unknown";
export type ControlRiskLevel = "none" | "caution" | "acute_stop";
export type ControlDecisionSource = "yolo" | "depth" | "barrier";
export type WalkingTempo = "stationary" | "slow" | "normal" | "fast";

export interface CloudSyncObstacle {
  labelSv: string;
  direction: ObstacleDirection;
  approxMeters: number;
  ttcSeconds: number;
}

export interface RecentLocalWarningSummary {
  level: "stop" | "caution";
  labelSv: string;
  direction: ObstacleDirection;
  approxMeters: number;
  ageSec: number;
}

export interface CloudSyncContext {
  tempo: WalkingTempo;
  speedMps: number;
  motionState: MotionTelemetry["state"];
  obstacles: CloudSyncObstacle[];
  depthHint: string | null;
  recentLocalWarning: RecentLocalWarningSummary | null;
}

export interface CloudHoldbackStatus {
  holdBack: boolean;
  reason: string | null;
}

export interface ControlDecision {
  action: ControlRiskLevel;
  source?: ControlDecisionSource;
  trackId: number;
  labelSv: string;
  direction: ObstacleDirection;
  suggestedFreeSide: FreeSideHint;
  approxMeters: number;
  ttcSeconds: number;
  closingSpeedMps: number;
  confidence: number;
  box: { x1: number; y1: number; x2: number; y2: number };
}

export interface TopObstacleSummary {
  labelSv: string;
  direction: ObstacleDirection;
  approxMeters: number;
  confidence: number;
  ttcSeconds: number;
  inCorridor: boolean;
}

export interface NearMissDiagnostic {
  labelSv: string;
  classId: number;
  direction: ObstacleDirection;
  approxMeters: number;
  confidence: number;
  ttcSeconds: number;
  inStopCorridor: boolean;
  inCautionCorridor: boolean;
  seenFrames: number;
  reason: string;
  motionState: MotionTelemetry["state"];
  speedMps: number;
  box: { x1: number; y1: number; x2: number; y2: number };
}

interface ObstacleClassSpec {
  name: string;
  sv: string;
  movingActor: boolean;
  vehicle: boolean;
  realHeightM: number;
  minWalkConf: number;
}

type TrackHysteresisState = "clear" | "caution" | "stop";

interface TrackedObstacle {
  id: number;
  classId: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  firstArea: number;
  area: number;
  scale: number;
  /** Smoothed optical expansion rate (ds/dt) / s in 1/seconds (= 1 / opticalTTC), FOV-independent */
  emaExpansionRatePerSec: number;
  seenFrames: number;
  cautionStreak: number;
  stopStreak: number;
  clearStreak: number;
  riskState: TrackHysteresisState;
  lastSeenAt: number;
  confidence: number;
  cautionWarnedAt: number;
  stopWarnedAt: number;
  warnedScale: number;
  warnedMeters: number;
}

// Calibrated for smartphone wide-angle lenses (real height -> pinhole distance)
const WIDE_FOCAL_FACTOR = 0.68;

const OBSTACLE_SPECS: Record<number, ObstacleClassSpec> = {
  0: { name: "person", sv: "person", movingActor: true, vehicle: false, realHeightM: 1.68, minWalkConf: 0.76 },
  1: { name: "bicycle", sv: "cykel", movingActor: true, vehicle: true, realHeightM: 1.05, minWalkConf: 0.48 },
  2: { name: "car", sv: "bil", movingActor: true, vehicle: true, realHeightM: 1.48, minWalkConf: 0.48 },
  3: { name: "motorcycle", sv: "motorcykel", movingActor: true, vehicle: true, realHeightM: 1.15, minWalkConf: 0.48 },
  5: { name: "bus", sv: "buss", movingActor: true, vehicle: true, realHeightM: 2.85, minWalkConf: 0.48 },
  7: { name: "truck", sv: "lastbil", movingActor: true, vehicle: true, realHeightM: 2.55, minWalkConf: 0.48 },
  10: { name: "fire hydrant", sv: "stolpe", movingActor: false, vehicle: false, realHeightM: 0.75, minWalkConf: 0.44 },
  11: { name: "stop sign", sv: "skylt", movingActor: false, vehicle: false, realHeightM: 0.75, minWalkConf: 0.46 },
  12: { name: "parking meter", sv: "stolpe", movingActor: false, vehicle: false, realHeightM: 1.2, minWalkConf: 0.44 },
  13: { name: "bench", sv: "bänk", movingActor: false, vehicle: false, realHeightM: 0.8, minWalkConf: 0.44 },
  16: { name: "dog", sv: "hund", movingActor: true, vehicle: false, realHeightM: 0.55, minWalkConf: 0.48 },
  17: { name: "horse", sv: "häst", movingActor: true, vehicle: false, realHeightM: 1.65, minWalkConf: 0.50 },
  24: { name: "backpack", sv: "väska", movingActor: false, vehicle: false, realHeightM: 0.48, minWalkConf: 0.46 },
  25: { name: "umbrella", sv: "paraply", movingActor: false, vehicle: false, realHeightM: 0.9, minWalkConf: 0.48 },
  28: { name: "suitcase", sv: "resväska", movingActor: false, vehicle: false, realHeightM: 0.65, minWalkConf: 0.46 },
  36: { name: "skateboard", sv: "sparkcykel", movingActor: true, vehicle: true, realHeightM: 0.95, minWalkConf: 0.48 },
  56: { name: "chair", sv: "stol", movingActor: false, vehicle: false, realHeightM: 0.82, minWalkConf: 0.44 },
  57: { name: "couch", sv: "fåtölj eller soffa", movingActor: false, vehicle: false, realHeightM: 0.85, minWalkConf: 0.42 },
  58: { name: "potted plant", sv: "kruka", movingActor: false, vehicle: false, realHeightM: 0.75, minWalkConf: 0.48 },
  59: { name: "bed", sv: "säng", movingActor: false, vehicle: false, realHeightM: 0.60, minWalkConf: 0.46 },
  60: { name: "dining table", sv: "bord", movingActor: false, vehicle: false, realHeightM: 0.72, minWalkConf: 0.40 },
  61: { name: "toilet", sv: "toalett", movingActor: false, vehicle: false, realHeightM: 0.75, minWalkConf: 0.60 },
  62: { name: "tv", sv: "skärm", movingActor: false, vehicle: false, realHeightM: 0.72, minWalkConf: 0.50 },
  69: { name: "oven", sv: "spis", movingActor: false, vehicle: false, realHeightM: 0.88, minWalkConf: 0.48 },
  71: { name: "sink", sv: "diskbänk eller handfat", movingActor: false, vehicle: false, realHeightM: 0.40, minWalkConf: 0.42 },
  72: { name: "refrigerator", sv: "kylskåp", movingActor: false, vehicle: false, realHeightM: 1.78, minWalkConf: 0.62 },
};

// Static indoor furniture classes that may flicker between each other across frames on the exact same physical object
// (e.g. a dining table flickering between dining table / couch / bed, or a counter flickering sink / oven / table).
const STATIC_FURNITURE_CLASS_IDS = new Set<number>([13, 56, 57, 58, 59, 60, 61, 62, 69, 71, 72]);

// Indoor COCO classes that YOLO11n frequently confuses with doors, dressers, shelves, or carpets at moderate confidence.
// Below threshold we still preserve the local stop/caution, but speak trustworthy "hinder" instead of a wrong furniture name.
const HIGH_CONF_APPLIANCE_CLASSES = new Set<number>([58, 61, 69, 72]);
const MODERATE_CONF_INDOOR_CLASSES = new Set<number>([13, 56, 59, 71]);

function resolveSpokenObstacleLabel(classId: number, spec: ObstacleClassSpec, confidence: number): string {
  if (HIGH_CONF_APPLIANCE_CLASSES.has(classId) && confidence < 0.68) {
    return "hinder";
  }
  if (MODERATE_CONF_INDOOR_CLASSES.has(classId) && confidence < 0.58) {
    return "hinder";
  }
  return spec.sv;
}

function boxIoU(
  a: { x1: number; y1: number; x2: number; y2: number },
  b: { x1: number; y1: number; x2: number; y2: number }
): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Layer 3: Kontrolllagret (Decision Maker & Priority Arbiter)
 *
 * Tight body-width collision corridor ensures side objects (doors, stairs, furniture along walls)
 * NEVER trigger "Stanna!" — only genuine obstacles directly in the forward walking path do.
 * Hard distance caps prevent noisy optical-TTC spikes from triggering stops 3–6 meters away.
 */
export const DEPTH_DROP_TRACK_ID = -101;
export const DEPTH_BARRIER_TRACK_ID = -102;
export const VISUAL_BARRIER_TRACK_ID = -103;
export const VISUAL_STAIR_TRACK_ID = -104;
export const DEPTH_UP_STAIR_TRACK_ID = -105;

export class ControlLayer {
  private tracks: TrackedObstacle[] = [];
  private nextTrackId = 1;
  private lastAcuteStopAt = 0;
  private lastCautionAt = 0;
  private cloudLockUntil = 0;
  private latestTopObstacle: TopObstacleSummary | null = null;
  private pendingNearMiss: NearMissDiagnostic | null = null;
  private lastNearMissAt = 0;

  // Local depth fusion & anti-repeat hysteresis state
  private latestDepth: DepthFrameMetrics | null = null;
  private latestDepthAt = 0;
  private depthDropStreak = 0;
  private depthDropClearStreak = 0;
  private depthDropLocked = false;
  private depthDropWarnedAt = 0;
  private depthUpStairStreak = 0;
  private depthUpStairClearStreak = 0;
  private depthUpStairLocked = false;
  private depthUpStairWarnedAt = 0;
  private depthBarrierStreak = 0;
  private depthBarrierClearStreak = 0;
  private depthBarrierLocked = false;
  private depthBarrierWarnedAt = 0;

  // Zero-VRAM local close-wall / closed-door & stair backup state
  private visualBarrierStreak = 0;
  private visualBarrierClearStreak = 0;
  private visualBarrierLocked = false;
  private visualBarrierWarnedAt = 0;
  private visualStairStreak = 0;
  private visualStairClearStreak = 0;
  private visualStairLocked = false;
  private visualStairWarnedAt = 0;

  // Dynamic cloud tempo (with hysteresis) & recent local warning memory for cloud-YOLO/depth sync
  private walkingTempo: WalkingTempo = "stationary";
  private tempoChangedAt = 0;
  private emaWalkSpeedMps = 0;
  private stationarySinceAt = 0;
  private lastLocalWarning: {
    level: "stop" | "caution";
    labelSv: string;
    direction: ObstacleDirection;
    approxMeters: number;
    at: number;
  } | null = null;
  private lastStoppedStaticRegion: {
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    minMeters: number;
    at: number;
  } | null = null;

  reset() {
    this.tracks = [];
    this.lastAcuteStopAt = 0;
    this.lastCautionAt = 0;
    this.cloudLockUntil = 0;
    this.latestTopObstacle = null;
    this.pendingNearMiss = null;
    this.lastNearMissAt = 0;
    this.latestDepth = null;
    this.latestDepthAt = 0;
    this.depthDropStreak = 0;
    this.depthDropClearStreak = 0;
    this.depthDropLocked = false;
    this.depthDropWarnedAt = 0;
    this.depthUpStairStreak = 0;
    this.depthUpStairClearStreak = 0;
    this.depthUpStairLocked = false;
    this.depthUpStairWarnedAt = 0;
    this.depthBarrierStreak = 0;
    this.depthBarrierClearStreak = 0;
    this.depthBarrierLocked = false;
    this.depthBarrierWarnedAt = 0;
    this.visualBarrierStreak = 0;
    this.visualBarrierClearStreak = 0;
    this.visualBarrierLocked = false;
    this.visualBarrierWarnedAt = 0;
    this.visualStairStreak = 0;
    this.visualStairClearStreak = 0;
    this.visualStairLocked = false;
    this.visualStairWarnedAt = 0;
    this.walkingTempo = "stationary";
    this.tempoChangedAt = 0;
    this.emaWalkSpeedMps = 0;
    this.stationarySinceAt = 0;
    this.lastLocalWarning = null;
    this.lastStoppedStaticRegion = null;
  }

  getLatestTopObstacle(): TopObstacleSummary | null {
    return this.latestTopObstacle;
  }

  consumeNearMiss(): NearMissDiagnostic | null {
    const out = this.pendingNearMiss;
    this.pendingNearMiss = null;
    return out;
  }

  getLatestDepth(): DepthFrameMetrics | null {
    return this.latestDepth;
  }

  getWalkingTempo(): WalkingTempo {
    return this.walkingTempo;
  }

  /**
   * Updates the smoothed walking tempo ("stationary" | "slow" | "normal" | "fast") with hysteresis
   * so Layer 1 cloud verbosity adapts smoothly to walking pace without chattering between single steps.
   */
  updateWalkingTempo(telemetry: MotionTelemetry | null | undefined, now = Date.now()): WalkingTempo {
    if (!telemetry) {
      this.walkingTempo = "stationary";
      return this.walkingTempo;
    }

    const isWalking =
      telemetry.state === "walking" ||
      (telemetry.sustainedWalking && telemetry.speedMps >= 0.28);

    if (!isWalking) {
      this.emaWalkSpeedMps = this.emaWalkSpeedMps * 0.55;
      if (this.stationarySinceAt === 0) {
        this.stationarySinceAt = now;
      }
      if (this.walkingTempo !== "stationary" && now - this.stationarySinceAt >= 900) {
        this.walkingTempo = "stationary";
        this.tempoChangedAt = now;
      }
      return this.walkingTempo;
    }

    this.stationarySinceAt = 0;
    const rawSpeed = Math.max(0.25, Math.min(2.6, telemetry.speedMps));
    this.emaWalkSpeedMps =
      this.emaWalkSpeedMps > 0.05 ? this.emaWalkSpeedMps * 0.42 + rawSpeed * 0.58 : rawSpeed;
    const v = this.emaWalkSpeedMps;
    const sinceChangeMs = now - this.tempoChangedAt;

    if (this.walkingTempo === "stationary") {
      this.walkingTempo = v >= 1.36 ? "fast" : v >= 0.85 ? "normal" : "slow";
      this.tempoChangedAt = now;
    } else if (this.walkingTempo === "slow") {
      if (v >= 1.38 && sinceChangeMs >= 800) {
        this.walkingTempo = "fast";
        this.tempoChangedAt = now;
      } else if (v >= 0.88 && sinceChangeMs >= 1050) {
        this.walkingTempo = "normal";
        this.tempoChangedAt = now;
      }
    } else if (this.walkingTempo === "normal") {
      if (v >= 1.36 && sinceChangeMs >= 1050) {
        this.walkingTempo = "fast";
        this.tempoChangedAt = now;
      } else if (v <= 0.78 && sinceChangeMs >= 1050) {
        this.walkingTempo = "slow";
        this.tempoChangedAt = now;
      }
    } else if (this.walkingTempo === "fast") {
      if (v <= 0.74 && sinceChangeMs >= 900) {
        this.walkingTempo = "slow";
        this.tempoChangedAt = now;
      } else if (v <= 1.24 && sinceChangeMs >= 1050) {
        this.walkingTempo = "normal";
        this.tempoChangedAt = now;
      }
    }

    return this.walkingTempo;
  }

  /**
   * Returns true when automatic background cloud narration should be held back because
   * an UNWARNED YOLO or 3D depth hazard is actively building toward a local alert.
   */
  shouldHoldBackCloudNarration(now = Date.now()): CloudHoldbackStatus {
    if (this.isCloudLocked(now)) {
      return { holdBack: true, reason: "local_alert_channel_lock" };
    }
    if (
      (!this.depthDropLocked && this.depthDropStreak >= 1) ||
      (!this.depthUpStairLocked && this.depthUpStairStreak >= 1) ||
      (!this.depthBarrierLocked && this.depthBarrierStreak >= 1) ||
      (!this.visualBarrierLocked && this.visualBarrierStreak >= 1) ||
      (!this.visualStairLocked && this.visualStairStreak >= 1)
    ) {
      return { holdBack: true, reason: "depth_or_barrier_building" };
    }
    for (const tr of this.tracks) {
      if (now - tr.lastSeenAt > 450 || tr.seenFrames < 2) continue;
      const unwarnedStopBuilding = tr.stopWarnedAt === 0 && tr.stopStreak >= 1;
      const unwarnedCautionBuilding =
        tr.stopWarnedAt === 0 && tr.cautionWarnedAt === 0 && tr.cautionStreak >= 2;
      if (unwarnedStopBuilding || unwarnedCautionBuilding) {
        const spec = OBSTACLE_SPECS[tr.classId];
        return { holdBack: true, reason: `imminent_${spec?.sv ?? "hinder"}` };
      }
    }
    return { holdBack: false, reason: null };
  }

  /**
   * Builds a compact, truthful local perception snapshot from YOLO + MiDaS 3D depth + walking gait
   * so Gemini 4 Live can adapt verbosity to pace and avoid repeating what local safety just announced.
   */
  buildCloudSyncContext(
    telemetry: MotionTelemetry | null | undefined,
    now = Date.now()
  ): CloudSyncContext {
    const tempo = this.updateWalkingTempo(telemetry, now);
    const speedMps = Number(
      Math.max(0, telemetry?.speedMps ?? this.emaWalkSpeedMps ?? 0).toFixed(2)
    );
    const motionState: MotionTelemetry["state"] = telemetry?.state ?? "standing";

    // Up to 3 nearest reliable YOLO tracks seen within the last 650ms
    const obstacles: CloudSyncObstacle[] = [];
    for (const tr of this.tracks) {
      if (now - tr.lastSeenAt > 650 || tr.seenFrames < 2) continue;
      const spec = OBSTACLE_SPECS[tr.classId];
      if (!spec) continue;
      const bh = tr.y2 - tr.y1;
      const isEdgeClipped = tr.y2 >= 0.96 || tr.y1 <= 0.04;
      const effectiveHeight = isEdgeClipped ? Math.min(1.15, bh * 1.18) : bh;
      const rawMeters = (spec.realHeightM * WIDE_FOCAL_FACTOR) / Math.max(0.10, effectiveHeight);
      const approxMeters = Math.max(0.3, Math.min(5.0, Number(rawMeters.toFixed(1))));
      if (approxMeters > 4.5) continue;
      const cx = (tr.x1 + tr.x2) * 0.5;
      const direction: ObstacleDirection =
        cx < 0.42 ? "left" : cx > 0.58 ? "right" : "center";
      const labelSv = resolveSpokenObstacleLabel(tr.classId, spec, tr.confidence);
      const closingSpeed = Math.max(0.5, speedMps);
      const ttcSeconds = Number(Math.min(9.9, Math.max(0.2, approxMeters / closingSpeed)).toFixed(1));
      obstacles.push({ labelSv, direction, approxMeters, ttcSeconds });
    }
    obstacles.sort((a, b) => a.approxMeters - b.approxMeters);
    const nearestObstacles = obstacles.slice(0, 3);

    // Compact 3D depth hint (strictly factual, never promises clear side passage!)
    let depthHint: string | null = null;
    if (this.latestDepth && now - this.latestDepthAt <= 1500) {
      const d = this.latestDepth;
      if (d.torsoToFloorRatio >= 0.95 && d.torsoNorm >= 0.42) {
        depthHint = "nära fast yta rakt fram";
      } else if (d.torsoToFloorRatio <= 0.62 && d.lowMidToFloorRatio <= 0.78) {
        if (d.left50 > d.right50 * 1.35) {
          depthHint = "öppnare rakt fram, närmare yta till vänster";
        } else if (d.right50 > d.left50 * 1.35) {
          depthHint = "öppnare rakt fram, närmare yta till höger";
        } else {
          depthHint = "öppet golv rakt fram";
        }
      }
    }

    let recentLocalWarning: RecentLocalWarningSummary | null = null;
    if (this.lastLocalWarning && now - this.lastLocalWarning.at <= 9000) {
      recentLocalWarning = {
        level: this.lastLocalWarning.level,
        labelSv: this.lastLocalWarning.labelSv,
        direction: this.lastLocalWarning.direction,
        approxMeters: this.lastLocalWarning.approxMeters,
        ageSec: Number(((now - this.lastLocalWarning.at) / 1000).toFixed(1)),
      };
    }

    return {
      tempo,
      speedMps,
      motionState,
      obstacles: nearestObstacles,
      depthHint,
      recentLocalWarning,
    };
  }

  /** Returns true if YOLO currently sees indoor furniture/appliances directly in front (never a staircase). */
  private hasRecentCenterFurniture(now: number): boolean {
    for (const tr of this.tracks) {
      if (now - tr.lastSeenAt > 700 || tr.seenFrames < 2) continue;
      const spec = OBSTACLE_SPECS[tr.classId];
      if (!spec || spec.movingActor) continue;
      const cx = (tr.x1 + tr.x2) * 0.5;
      const overlapCenter = Math.max(0, Math.min(tr.x2, 0.72) - Math.max(tr.x1, 0.28));
      if (overlapCenter >= 0.14 && cx >= 0.24 && cx <= 0.76 && tr.y2 >= 0.35) {
        return true;
      }
    }
    return false;
  }

  /**
   * Returns true if YOLO recently saw kitchen fixtures or indoor furniture anywhere across the scene
   * (prevents horizontal kitchen counters/sinks/stoves/tables from false-alarming as upward stairs).
   */
  private hasRecentKitchenOrFurnitureContext(now: number): boolean {
    for (const tr of this.tracks) {
      if (now - tr.lastSeenAt > 2800) continue;
      if (!STATIC_FURNITURE_CLASS_IDS.has(tr.classId)) continue;
      if (tr.classId === 69 || tr.classId === 71 || tr.classId === 72 || tr.classId === 60 || tr.classId === 61) {
        return true;
      }
      if (tr.seenFrames >= 2) {
        const cx = (tr.x1 + tr.x2) * 0.5;
        if (cx >= 0.14 && cx <= 0.86) return true;
      }
    }
    return false;
  }

  /** Returns true while local safety alerts own the audio channel (preempting cloud descriptions). */
  isCloudLocked(now = Date.now()): boolean {
    return now < this.cloudLockUntil;
  }

  /** Marks a Level 2 caution alert as spoken and blocks lower-priority cloud prompts briefly. */
  acknowledgeCaution(
    trackId: number,
    approxMeters: number,
    now = Date.now(),
    labelSv = "hinder",
    direction: ObstacleDirection = "center"
  ) {
    this.lastCautionAt = now;
    this.cloudLockUntil = Math.max(this.cloudLockUntil, now + 2200);
    this.lastLocalWarning = {
      level: "caution",
      labelSv,
      direction,
      approxMeters,
      at: now,
    };
    for (const tr of this.tracks) {
      if (tr.id === trackId) {
        tr.riskState = "caution";
        tr.cautionWarnedAt = now;
        tr.warnedScale = tr.scale;
        tr.warnedMeters = approxMeters;
        break;
      }
    }
  }

  /** Marks a Level 1 acute stop as spoken and reserves the audio channel for post-stop orientation. */
  acknowledgeAcuteStop(
    trackId: number,
    approxMeters: number,
    now = Date.now(),
    labelSv = "hinder",
    direction: ObstacleDirection = "center"
  ) {
    this.lastAcuteStopAt = now;
    this.lastCautionAt = now;
    this.cloudLockUntil = Math.max(this.cloudLockUntil, now + 3600);
    this.lastLocalWarning = {
      level: "stop",
      labelSv,
      direction,
      approxMeters,
      at: now,
    };
    if (trackId === DEPTH_DROP_TRACK_ID) {
      this.depthDropLocked = true;
      this.depthDropWarnedAt = now;
      this.depthDropStreak = 0;
      this.depthDropClearStreak = 0;
      return;
    }
    if (trackId === DEPTH_UP_STAIR_TRACK_ID) {
      this.depthUpStairLocked = true;
      this.depthUpStairWarnedAt = now;
      this.depthUpStairStreak = 0;
      this.depthUpStairClearStreak = 0;
      return;
    }
    if (trackId === DEPTH_BARRIER_TRACK_ID) {
      this.depthBarrierLocked = true;
      this.depthBarrierWarnedAt = now;
      this.depthBarrierStreak = 0;
      this.depthBarrierClearStreak = 0;
      return;
    }
    if (trackId === VISUAL_BARRIER_TRACK_ID) {
      this.visualBarrierLocked = true;
      this.visualBarrierWarnedAt = now;
      this.visualBarrierStreak = 0;
      this.visualBarrierClearStreak = 0;
      return;
    }
    if (trackId === VISUAL_STAIR_TRACK_ID) {
      this.visualStairLocked = true;
      this.visualStairWarnedAt = now;
      this.visualStairStreak = 0;
      this.visualStairClearStreak = 0;
      return;
    }
    for (const tr of this.tracks) {
      if (tr.id === trackId) {
        tr.riskState = "stop";
        tr.stopWarnedAt = now;
        tr.cautionWarnedAt = now;
        tr.warnedScale = tr.scale;
        tr.warnedMeters = approxMeters;
        const spec = OBSTACLE_SPECS[tr.classId];
        if (!spec?.movingActor) {
          const prev = this.lastStoppedStaticRegion;
          const sameRecentRegion =
            prev !== null &&
            now - prev.at <= 8000 &&
            boxIoU(prev, tr) >= 0.18;
          this.lastStoppedStaticRegion = {
            x1: tr.x1,
            y1: tr.y1,
            x2: tr.x2,
            y2: tr.y2,
            minMeters: sameRecentRegion ? Math.min(prev.minMeters, approxMeters) : approxMeters,
            at: now,
          };
        }
        break;
      }
    }
  }

  /**
   * Zero-VRAM backup close-wall, closed-door & stair guard.
   * Only active when 3D depth is unavailable or stale (> 2.5s), preventing duplicate alerts.
   */
  evaluateVisualBarrier(
    barrier: CenterBarrierMetrics,
    telemetry: MotionTelemetry,
    now = Date.now()
  ): ControlDecision | null {
    if (this.latestDepth && now - this.latestDepthAt <= 2500) {
      this.visualBarrierStreak = 0;
      this.visualStairStreak = 0;
      return null;
    }
    if (!telemetry.isCameraAimedForward || telemetry.state === "turning") {
      this.visualBarrierStreak = 0;
      this.visualStairStreak = 0;
      return null;
    }

    const canFireStop = now - this.lastAcuteStopAt >= 3600;
    const isActivelyWalking =
      telemetry.state === "walking" &&
      (telemetry.sustainedWalking || telemetry.stepCountRecent >= 2 || telemetry.speedMps >= 0.55);
    const cautiousForwardMotion =
      isActivelyWalking ||
      (telemetry.recentlyWalked && telemetry.visualMotionPercent >= 4.0);

    // 1. Priority backup stair detection: strict parallel horizontal step bands (only fires when 3D depth is unavailable)
    const looksLikeStairSteps =
      !this.hasRecentCenterFurniture(now) &&
      barrier.centerMeanLuma >= 24 &&
      barrier.lowerHvRatio >= 2.25 &&
      barrier.stepRowPeaks >= 6 &&
      Math.abs(barrier.nearMinusMidLuma) >= 14;

    if (cautiousForwardMotion && looksLikeStairSteps) {
      this.visualStairStreak += 1;
      this.visualStairClearStreak = 0;
    } else {
      this.visualStairStreak = 0;
      if (!looksLikeStairSteps) {
        this.visualStairClearStreak += 1;
        if (this.visualStairClearStreak >= 4) {
          this.visualStairLocked = false;
        }
      }
    }

    if (
      canFireStop &&
      !this.visualStairLocked &&
      now - this.visualStairWarnedAt >= 6500 &&
      this.visualStairStreak >= 3
    ) {
      const speedMps = Math.max(0.55, telemetry.speedMps);
      const isDownward =
        (telemetry.cameraPitchDeg !== null && telemetry.cameraPitchDeg <= -24) ||
        barrier.nearMinusMidLuma >= 18;
      const approxMeters = isDownward ? 1.1 : 1.2;
      return {
        action: "acute_stop",
        source: "barrier",
        trackId: VISUAL_STAIR_TRACK_ID,
        labelSv: isDownward ? "trappa nedåt" : "trappa uppåt",
        direction: "center",
        suggestedFreeSide: barrier.freeSide,
        approxMeters,
        ttcSeconds: Number(Math.max(0.5, approxMeters / speedMps).toFixed(1)),
        closingSpeedMps: Number(speedMps.toFixed(1)),
        confidence: 0.84,
        box: { x1: 0.22, y1: 0.44, x2: 0.78, y2: 0.94 },
      };
    }

    // 2. Close flat wall / closed door detection
    const closeFlatWallOrDoor =
      barrier.centerMeanLuma >= 28 &&
      barrier.centerEdgeEnergy <= 5.2 &&
      barrier.centerLumaStd <= 18.0;

    if (isActivelyWalking && closeFlatWallOrDoor) {
      this.visualBarrierStreak += 1;
      this.visualBarrierClearStreak = 0;
    } else {
      this.visualBarrierStreak = 0;
      if (!closeFlatWallOrDoor) {
        this.visualBarrierClearStreak += 1;
        if (this.visualBarrierClearStreak >= 3) {
          this.visualBarrierLocked = false;
        }
      }
    }

    if (
      canFireStop &&
      !this.visualBarrierLocked &&
      now - this.visualBarrierWarnedAt >= 5500 &&
      this.visualBarrierStreak >= 3
    ) {
      const speedMps = Math.max(0.55, telemetry.speedMps);
      const approxMeters = 0.8;
      return {
        action: "acute_stop",
        source: "barrier",
        trackId: VISUAL_BARRIER_TRACK_ID,
        labelSv: "vägg eller dörr",
        direction: "center",
        suggestedFreeSide: barrier.freeSide,
        approxMeters,
        ttcSeconds: Number(Math.max(0.4, approxMeters / speedMps).toFixed(1)),
        closingSpeedMps: Number(speedMps.toFixed(1)),
        confidence: 0.85,
        box: { x1: 0.25, y1: 0.16, x2: 0.75, y2: 0.66 },
      };
    }

    return null;
  }

  /**
   * Evaluates local MiDaS 256x256 inverse-depth metrics for hazards YOLO11n COCO cannot classify:
   *  1) Downward stairs / drop-offs ("trappa nedåt")
   *  2) Close unknown solid barriers (dressers/byråer, closed doors, walls, exercise gear, rising stairs)
   *
   * Strictly respects standing-still silence, side-hand rejection, multi-frame confirmation, and anti-repeat hysteresis.
   */
  evaluateDepth(
    metrics: DepthFrameMetrics,
    telemetry: MotionTelemetry,
    now = Date.now()
  ): ControlDecision | null {
    this.latestDepth = metrics;
    this.latestDepthAt = now;

    if (!telemetry.isCameraAimedForward || telemetry.state === "turning") {
      this.depthDropStreak = 0;
      this.depthUpStairStreak = 0;
      this.depthBarrierStreak = 0;
      return null;
    }

    const canFireStop = now - this.lastAcuteStopAt >= 3500;
    const isActivelyWalking =
      telemetry.state === "walking" ||
      telemetry.sustainedWalking ||
      (telemetry.recentlyWalked && telemetry.visualMotionPercent >= 4.0);
    const cautiousForwardMotion =
      isActivelyWalking ||
      (telemetry.recentlyWalked && telemetry.visualMotionPercent >= 3.0);
    const speedMps = isActivelyWalking ? Math.max(0.6, telemetry.speedMps) : 0.5;

    const centerHasFurniture = this.hasRecentCenterFurniture(now);

    // Priority 1A: Downward stairs / stairwell drop-off
    // Strictly require real descending-stair pitch (-18..-52 deg), repeated horizontal step treads (stepRowPeaks >= 4),
    // horizontal-dominant edges (hvEdgeRatio >= 1.65), and 3 consecutive depth frames to eliminate false stair beeps
    // on flat floors, hallways, doorways, rugs, and sidewalks.
    const pitchInStairRange =
      telemetry.cameraPitchDeg !== null
        ? telemetry.cameraPitchDeg <= -18 && telemetry.cameraPitchDeg >= -52
        : metrics.stepRowPeaks >= 5 && metrics.hvEdgeRatio >= 2.0;
    const midValley = Math.min(metrics.strips[2], metrics.strips[3], metrics.strips[4]);
    const hasTrueValleyBelowNearFloor =
      metrics.strips[0] >= 220 &&
      metrics.strips[1] >= metrics.strips[0] * 0.72 &&
      midValley <= metrics.strips[1] * 0.88 &&
      metrics.strips[2] <= metrics.strips[0] * 0.84 &&
      midValley <= metrics.strips[0] * 0.76;
    const approachStairDrop =
      !centerHasFurniture &&
      pitchInStairRange &&
      metrics.hasDropOffTrough &&
      metrics.stepRowPeaks >= 4 &&
      metrics.hvEdgeRatio >= 1.65 &&
      metrics.floorNear50 >= 220;
    // Edge stair drop MUST have both a deep valley below near floor AND repeated horizontal step treads
    const edgeStairDrop =
      !centerHasFurniture &&
      hasTrueValleyBelowNearFloor &&
      telemetry.cameraPitchDeg !== null &&
      telemetry.cameraPitchDeg <= -20 &&
      telemetry.cameraPitchDeg >= -52 &&
      metrics.torsoToFloorRatio >= 0.94 &&
      metrics.strips[5] >= midValley * 1.38 &&
      metrics.stepRowPeaks >= 4 &&
      metrics.hvEdgeRatio >= 1.75;
    const dropDetectedNow = cautiousForwardMotion && (approachStairDrop || edgeStairDrop);

    if (dropDetectedNow) {
      this.depthDropStreak += 1;
      this.depthDropClearStreak = 0;
    } else {
      this.depthDropStreak = 0;
      if (!approachStairDrop && !edgeStairDrop) {
        this.depthDropClearStreak += 1;
        if (this.depthDropClearStreak >= 3) {
          this.depthDropLocked = false;
        }
      }
    }

    if (
      canFireStop &&
      !this.depthDropLocked &&
      now - this.depthDropWarnedAt >= 9000 &&
      this.depthDropStreak >= 3
    ) {
      const approxMeters = edgeStairDrop ? 0.8 : 1.2;
      return {
        action: "acute_stop",
        source: "depth",
        trackId: DEPTH_DROP_TRACK_ID,
        labelSv: "trappa nedåt",
        direction: "center",
        suggestedFreeSide: metrics.freeSide,
        approxMeters,
        ttcSeconds: Number(Math.max(0.4, approxMeters / speedMps).toFixed(1)),
        closingSpeedMps: Number(speedMps.toFixed(1)),
        confidence: 0.9,
        box: { x1: 0.28, y1: 0.48, x2: 0.72, y2: 0.92 },
      };
    }

    // Priority 1A-2: Upward stairs (strictly rejects kitchen counters, sinks, dining tables, stoves, and sideboards)
    const upStairNow =
      isActivelyWalking &&
      !centerHasFurniture &&
      !this.hasRecentKitchenOrFurnitureContext(now) &&
      metrics.hasRisingStepWall &&
      metrics.torsoToFloorRatio >= 0.38 &&
      metrics.torsoNorm >= 0.26 &&
      metrics.stepRowPeaks >= 4 &&
      metrics.hvEdgeRatio >= 2.05 &&
      (telemetry.cameraPitchDeg === null || telemetry.cameraPitchDeg >= -38);

    if (upStairNow) {
      this.depthUpStairStreak += 1;
      this.depthUpStairClearStreak = 0;
    } else {
      this.depthUpStairStreak = 0;
      if (!metrics.hasRisingStepWall) {
        this.depthUpStairClearStreak += 1;
        if (this.depthUpStairClearStreak >= 3) {
          this.depthUpStairLocked = false;
        }
      }
    }

    if (
      canFireStop &&
      !this.depthUpStairLocked &&
      now - this.depthUpStairWarnedAt >= 7500 &&
      this.depthUpStairStreak >= 2
    ) {
      const approxMeters = 1.2;
      return {
        action: "acute_stop",
        source: "depth",
        trackId: DEPTH_UP_STAIR_TRACK_ID,
        labelSv: "trappa uppåt",
        direction: "center",
        suggestedFreeSide: metrics.freeSide,
        approxMeters,
        ttcSeconds: Number(Math.max(0.5, approxMeters / speedMps).toFixed(1)),
        closingSpeedMps: Number(speedMps.toFixed(1)),
        confidence: 0.88,
        box: { x1: 0.26, y1: 0.42, x2: 0.74, y2: 0.90 },
      };
    }

    // Priority 1B: Close unknown solid obstacle directly ahead (closed door, dresser/byrå, wall, kitchen counter)
    // Never let generic "hinder" steal the alert from a downward stairwell trough building its 2nd confirmation frame!
    if (dropDetectedNow || this.depthDropStreak > 0) {
      this.depthBarrierStreak = 0;
      return null;
    }

    // Reject user's own outstretched hand/arm holding a door handle or edge (one side very close while opposite side is wide open)
    const looksLikeSideHandReach =
      metrics.right50 > metrics.torso50 * 1.55 ||
      metrics.left50 > metrics.torso50 * 1.55 ||
      (metrics.torsoToFloorRatio < 1.35 &&
        ((metrics.right50 > metrics.left50 * 3.8 && metrics.right50 > metrics.torso50 * 1.12) ||
          (metrics.left50 > metrics.right50 * 3.8 && metrics.left50 > metrics.torso50 * 1.12)));
    // Open doorway guard: if the most-open quarter of the center corridor (torso25) is significantly farther
    // than near floor, there is an open doorway/passage straight ahead rather than a solid wall!
    const looksLikeOpenDoorway =
      metrics.torso25 > 0 &&
      metrics.torso25 < metrics.floorNear50 * 0.78 &&
      metrics.torso25 < metrics.torso50 * 0.78;

    const broadTorsoBarrier =
      (metrics.torsoToFloorRatio >= 0.90 &&
        metrics.torso50 >= 195 &&
        metrics.torsoNorm >= 0.45) ||
      // Ratio-strong solid counter/wall/refrigerator close ahead even when a close edge spikes p95
      (metrics.torsoToFloorRatio >= 1.08 &&
        metrics.lowMidToFloorRatio >= 1.0 &&
        metrics.torso50 >= 180 &&
        metrics.torsoNorm >= 0.22);
    // Waist/kitchen-counter/table barrier: waist-high counters, dining tables, beds & treadmills sit below chest height
    // (so torsoToFloorRatio can be 0.40..0.72 while lowMidToFloorRatio >= 1.05 right in front of the knees/waist!)
    const waistKneeBarrier =
      (metrics.torsoToFloorRatio >= 0.40 &&
        metrics.lowMidToFloorRatio >= 1.05 &&
        metrics.lowMid80 >= 230 &&
        metrics.torsoNorm >= 0.35) ||
      (metrics.torsoToFloorRatio >= 0.72 &&
        metrics.lowMidToFloorRatio >= 0.88 &&
        metrics.lowMid80 >= 245 &&
        metrics.torsoNorm >= 0.45);

    const barrierPresent =
      !looksLikeSideHandReach &&
      !looksLikeOpenDoorway &&
      (broadTorsoBarrier || waistKneeBarrier);

    if (isActivelyWalking && barrierPresent) {
      this.depthBarrierStreak += 1;
      this.depthBarrierClearStreak = 0;
    } else {
      this.depthBarrierStreak = 0;
      if (!barrierPresent) {
        this.depthBarrierClearStreak += 1;
        if (this.depthBarrierClearStreak >= 3) {
          this.depthBarrierLocked = false;
        }
      }
    }

    if (
      canFireStop &&
      !this.depthBarrierLocked &&
      now - this.depthBarrierWarnedAt >= 5000 &&
      this.depthBarrierStreak >= 2
    ) {
      const approxMeters = metrics.torsoToFloorRatio >= 1.22 ? 0.8 : 1.1;
      return {
        action: "acute_stop",
        source: "depth",
        trackId: DEPTH_BARRIER_TRACK_ID,
        labelSv: "hinder",
        direction: "center",
        suggestedFreeSide: metrics.freeSide,
        approxMeters,
        ttcSeconds: Number(Math.max(0.4, approxMeters / speedMps).toFixed(1)),
        closingSpeedMps: Number(speedMps.toFixed(1)),
        confidence: Number(Math.min(0.95, 0.65 + metrics.torsoNorm * 0.3).toFixed(2)),
        box: { x1: 0.3, y1: 0.24, x2: 0.7, y2: 0.76 },
      };
    }

    return null;
  }

  /**
   * Evaluates current YOLO detections + real-time locomotion telemetry.
   * Priority: shortest-TTC acute_stop ALWAYS beats any caution decision.
   */
  evaluate(boxes: WorkerRawBox[], telemetry: MotionTelemetry, now = Date.now()): ControlDecision | null {
    this.updateTracks(boxes, now);

    // Suppress obstacle triggers only when phone is flat on a table or pointed vertically down/up.
    if (!telemetry.isCameraAimedForward) {
      return null;
    }

    const isTurning = telemetry.state === "turning";
    const canFireStop = now - this.lastAcuteStopAt >= 3500;
    const canFireCaution =
      !isTurning &&
      now - this.lastAcuteStopAt >= 5200 &&
      now - this.lastCautionAt >= 3200;

    // Effective forward walking speed: NEVER fire acute_stop while user is standing still (speedMps === 0)
    const isActivelyWalking =
      telemetry.state === "walking" ||
      (telemetry.sustainedWalking && telemetry.speedMps >= 0.35);
    const speedMps = isActivelyWalking ? Math.max(0.6, telemetry.speedMps) : 0;

    // Differentiated stopping margins: calibrated for real indoor walking speeds (0.8–1.4 m/s)
    // so tables, beds, and kitchen counters stop in time without side-furniture spam.
    const staticStopTtcEnter = 1.55;
    const staticStopMetersEnter = Math.max(1.05, Math.min(1.5, 0.80 + speedMps * 0.48));
    const movingStopTtcEnter = 2.15;
    const movingStopMetersEnter = Math.max(1.35, Math.min(2.3, 0.95 + speedMps * 0.85));
    const cautionTtcEnter = 3.4;
    const cautionMetersEnter = Math.max(2.2, Math.min(3.1, staticStopMetersEnter + 1.0));
    const clearTtcExit = 4.6;

    let bestStop: ControlDecision | null = null;
    let bestStopTtc = Number.POSITIVE_INFINITY;
    let bestCaution: ControlDecision | null = null;
    let bestCautionScore = Number.POSITIVE_INFINITY;
    let topSummary: TopObstacleSummary | null = null;
    let topSummaryScore = -1;
    let bestNearMiss: NearMissDiagnostic | null = null;
    let bestNearMissMeters = Number.POSITIVE_INFINITY;
    const recordNearMissCandidate = (
      tr: TrackedObstacle,
      spec: ObstacleClassSpec,
      direction: ObstacleDirection,
      approxMeters: number,
      ttcSeconds: number,
      inStopCorridor: boolean,
      inCautionCorridor: boolean,
      reason: string,
      box: { x1: number; y1: number; x2: number; y2: number }
    ) => {
      if (approxMeters > 2.6 || tr.seenFrames < 2) return;
      if (approxMeters < bestNearMissMeters) {
        bestNearMissMeters = approxMeters;
        bestNearMiss = {
          labelSv: spec.sv,
          classId: tr.classId,
          direction,
          approxMeters,
          confidence: Number(tr.confidence.toFixed(2)),
          ttcSeconds: Number(Math.min(9.9, Math.max(0.2, ttcSeconds)).toFixed(1)),
          inStopCorridor,
          inCautionCorridor,
          seenFrames: tr.seenFrames,
          reason,
          motionState: telemetry.state,
          speedMps: Number(telemetry.speedMps.toFixed(2)),
          box,
        };
      }
    };

    for (const tr of this.tracks) {
      if (now - tr.lastSeenAt > 400) continue;

      const spec = OBSTACLE_SPECS[tr.classId];
      if (!spec) continue;
      const spokenLabelSv = resolveSpokenObstacleLabel(tr.classId, spec, tr.confidence);

      const bh = tr.y2 - tr.y1;
      const cx = (tr.x1 + tr.x2) * 0.5;
      const area = tr.area;
      const totalGrowth = tr.firstArea > 0.001 ? area / tr.firstArea : 1;

      const isEdgeClipped = tr.y2 >= 0.96 || tr.y1 <= 0.04;
      const effectiveHeight = isEdgeClipped ? Math.min(1.15, bh * 1.18) : bh;
      const rawMeters = (spec.realHeightM * WIDE_FOCAL_FACTOR) / Math.max(0.10, effectiveHeight);
      const approxMeters = Math.max(0.3, Math.min(6.0, Number(rawMeters.toFixed(1))));

      // Strict body-width collision corridor [0.33, 0.67] for Level 1 acute stops
      const overlapCenter = Math.max(0, Math.min(tr.x2, 0.67) - Math.max(tr.x1, 0.33));
      const inStopCorridor =
        tr.y2 >= 0.40 &&
        ((overlapCenter >= 0.20 && cx >= 0.36 && cx <= 0.64) || overlapCenter >= 0.29);
      // Level 2 caution strictly in forward walking path — side furniture (TVs, chairs, toilets off to left/right)
      // is reported calmly via cloud sync context instead of chopping off Gemini mid-sentence!
      const inCautionCorridor =
        tr.y2 >= 0.38 &&
        ((overlapCenter >= 0.16 && cx >= 0.32 && cx <= 0.68) || overlapCenter >= 0.22);

      const direction: ObstacleDirection =
        cx < 0.42 ? "left" : cx > 0.58 ? "right" : "center";
      const leftClearance = tr.x1;
      const rightClearance = 1 - tr.x2;
      const boxFreeSide: FreeSideHint =
        leftClearance > rightClearance + 0.08
          ? "left"
          : rightClearance > leftClearance + 0.08
            ? "right"
            : "unknown";
      // Prefer fresh 3D depth open-space hint over 2D box margins so we never suggest steering toward a wall!
      const freshDepthFree =
        this.latestDepth && now - this.latestDepthAt <= 750 ? this.latestDepth.freeSide : "unknown";
      const suggestedFreeSide: FreeSideHint =
        freshDepthFree !== "unknown" ? freshDepthFree : boxFreeSide;

      const box = {
        x1: Number(tr.x1.toFixed(3)),
        y1: Number(tr.y1.toFixed(3)),
        x2: Number(tr.x2.toFixed(3)),
        y2: Number(tr.y2.toFixed(3)),
      };

      // FOV-independent optical Tau-margin TTC = 1 / ((ds/dt) / s)
      const expRate = tr.emaExpansionRatePerSec;
      const opticalTtc = expRate > 0.07 ? Math.max(0.25, Math.min(12, 1 / expRate)) : 99;
      const opticalClosingMps = opticalTtc < 12 ? Math.min(12.0, approxMeters / opticalTtc) : 0;

      const summaryScore = (inStopCorridor ? 10 : 0) + (6 - approxMeters) + tr.confidence;
      if (summaryScore > topSummaryScore) {
        topSummaryScore = summaryScore;
        topSummary = {
          labelSv: spec.sv,
          direction,
          approxMeters,
          confidence: tr.confidence,
          ttcSeconds: opticalTtc < 12 ? Number(opticalTtc.toFixed(1)) : 9.9,
          inCorridor: inStopCorridor,
        };
      }

      if (!inCautionCorridor) {
        recordNearMissCandidate(
          tr,
          spec,
          direction,
          approxMeters,
          opticalTtc,
          inStopCorridor,
          inCautionCorridor,
          "outside_corridor",
          box
        );
        tr.stopStreak = 0;
        tr.cautionStreak = 0;
        tr.clearStreak += 1;
        if (tr.clearStreak >= 3) {
          tr.riskState = "clear";
        }
        continue;
      }

      if (tr.seenFrames < 2) continue;

      // Hard max distance caps: tight forward corridor for static indoor furniture, earlier for moving actors & vehicles
      const maxStopMeters = spec.vehicle ? 3.8 : spec.movingActor ? 1.9 : 1.55;
      const maxCautionMeters = spec.vehicle ? 4.8 : spec.movingActor ? 3.6 : 1.95;

      // Case A: Standing still (no IMU steps)
      // - 100% silent for stationary objects unless taking real soft steps right up to a close obstacle
      // - Moving actors ONLY trigger if genuinely close (<= 2.3m), squarely centered, and clearly closing for >= 4 frames
      if (!isActivelyWalking) {
        tr.cautionStreak = 0;

        if (!inStopCorridor) {
          tr.stopStreak = 0;
          continue;
        }

        if (tr.stopWarnedAt > 0) {
          const msSinceStop = now - tr.stopWarnedAt;
          if (!spec.movingActor || msSinceStop < 4500 || tr.scale < tr.warnedScale * 1.28) {
            continue;
          }
        }

        const movingActorApproaching =
          spec.movingActor &&
          tr.confidence >= (tr.classId === 0 ? 0.72 : 0.56) &&
          tr.seenFrames >= 4 &&
          approxMeters <= (spec.vehicle ? 3.2 : 2.2) &&
          opticalTtc <= 1.8 &&
          totalGrowth >= 1.25 &&
          (bh >= 0.34 || area >= 0.14);

        const softStepOpticalApproach =
          !spec.movingActor &&
          !isTurning &&
          (!telemetry.hasImu || telemetry.vertEnergy >= 0.22) &&
          telemetry.visualMotionPercent >= (telemetry.hasImu ? 10.0 : 4.5) &&
          tr.confidence >= spec.minWalkConf &&
          tr.seenFrames >= 3 &&
          approxMeters <= 1.25 &&
          (opticalTtc <= 1.7 || (approxMeters <= 0.95 && totalGrowth >= 1.15)) &&
          area <= 0.85;

        if (canFireStop && (movingActorApproaching || softStepOpticalApproach)) {
          tr.stopStreak += 1;
          if (tr.stopStreak >= 2 && opticalTtc < bestStopTtc) {
            bestStopTtc = Math.min(opticalTtc, 1.5);
            bestStop = {
              action: "acute_stop",
              trackId: tr.id,
              labelSv: spokenLabelSv,
              direction,
              suggestedFreeSide,
              approxMeters,
              ttcSeconds: Number(Math.min(opticalTtc, 1.5).toFixed(1)),
              closingSpeedMps: Number(Math.max(0.55, opticalClosingMps).toFixed(1)),
              confidence: tr.confidence,
              box,
            };
          }
        } else {
          tr.stopStreak = 0;
          recordNearMissCandidate(
            tr,
            spec,
            direction,
            approxMeters,
            opticalTtc,
            inStopCorridor,
            inCautionCorridor,
            !canFireStop ? "stop_cooldown" : spec.movingActor ? "standing_moving_below_threshold" : "standing_still",
            box
          );
        }
        continue;
      }

      // Case B: Actively walking -> Two-tier TTC evaluation with strict corridor & distance caps
      if (tr.confidence < spec.minWalkConf) {
        recordNearMissCandidate(
          tr,
          spec,
          direction,
          approxMeters,
          opticalTtc,
          inStopCorridor,
          inCautionCorridor,
          "low_confidence",
          box
        );
        continue;
      }
      if (area > 0.88 && expRate < 0.06) continue;

      const closingSpeedMps =
        opticalClosingMps > speedMps
          ? Math.min(3.5, opticalClosingMps * 0.55 + speedMps * 0.45)
          : speedMps;
      const kinematicTtc = approxMeters / Math.max(0.45, closingSpeedMps);
      const fusedTtc = Math.min(kinematicTtc, opticalTtc);

      // Hysteresis exit: only drop riskState back to "clear" when well outside the caution zone
      if (fusedTtc > clearTtcExit && approxMeters > cautionMetersEnter + 0.5) {
        tr.stopStreak = 0;
        tr.cautionStreak = 0;
        tr.clearStreak += 1;
        if (tr.clearStreak >= 3) {
          tr.riskState = "clear";
        }
        continue;
      }
      tr.clearStreak = 0;

      const effectiveStopTtc = spec.movingActor ? movingStopTtcEnter : staticStopTtcEnter;
      const effectiveStopMeters = spec.movingActor ? movingStopMetersEnter : staticStopMetersEnter;
      const clearlyApproaching =
        expRate >= 0.05 || totalGrowth >= 1.06 || approxMeters <= effectiveStopMeters;

      // Cross-check low-confidence bottom-half furniture hallucinations (e.g. hallway carpet/rug as "bed")
      // against fresh 3D depth: if depth confirms open hallway floor straight ahead, do not trigger acute_stop!
      const freshDepthOpenFloor =
        !spec.movingActor &&
        tr.confidence < 0.62 &&
        tr.y1 >= 0.44 &&
        this.latestDepth !== null &&
        now - this.latestDepthAt <= 950 &&
        this.latestDepth.torsoToFloorRatio < 0.55 &&
        this.latestDepth.lowMidToFloorRatio < 0.78;

      const inStopZone =
        inStopCorridor &&
        !freshDepthOpenFloor &&
        approxMeters <= maxStopMeters &&
        clearlyApproaching &&
        (fusedTtc <= effectiveStopTtc || approxMeters <= effectiveStopMeters);

      const inForwardCautionZone =
        inCautionCorridor &&
        approxMeters <= maxCautionMeters &&
        approxMeters >= 1.1 &&
        (expRate >= 0.04 || totalGrowth >= 1.04 || approxMeters <= Math.min(1.85, cautionMetersEnter)) &&
        (fusedTtc <= Math.min(2.2, cautionTtcEnter) || approxMeters <= Math.min(1.85, cautionMetersEnter));

      const inCautionZone =
        !inStopZone &&
        telemetry.state === "walking" &&
        speedMps >= 0.45 &&
        inForwardCautionZone;

      const recentStaticStop =
        !spec.movingActor &&
        this.lastStoppedStaticRegion !== null &&
        now - this.lastStoppedStaticRegion.at <= 8000
          ? this.lastStoppedStaticRegion
          : null;
      const overlapsRecentStaticStop =
        recentStaticStop !== null &&
        (boxIoU(recentStaticStop, tr) >= 0.18 ||
          (cx >= recentStaticStop.x1 - 0.14 && cx <= recentStaticStop.x2 + 0.14));

      // Level 1 check: ACUTE STOP
      if (inStopZone) {
        tr.stopStreak += 1;
        tr.cautionStreak = 0;

        let suppressedByAck = false;
        if (tr.stopWarnedAt > 0) {
          const msSinceStop = now - tr.stopWarnedAt;
          if (!spec.movingActor) {
            const escalatedMuchCloser =
              msSinceStop >= 4500 &&
              approxMeters <= tr.warnedMeters * 0.72 &&
              tr.scale >= tr.warnedScale * 1.25;
            suppressedByAck = !escalatedMuchCloser;
          } else {
            suppressedByAck = msSinceStop < 4500 || tr.scale < tr.warnedScale * 1.28;
          }
        } else if (overlapsRecentStaticStop && recentStaticStop !== null) {
          // Survives 1.1s YOLO track dropout or class/box split: only re-fire stop if user genuinely stepped >= 28% closer!
          const steppedSignificantlyCloser = approxMeters <= recentStaticStop.minMeters * 0.72;
          if (!steppedSignificantlyCloser) {
            suppressedByAck = true;
          }
        }

        if (canFireStop && !suppressedByAck && tr.stopStreak >= 2 && fusedTtc < bestStopTtc) {
          bestStopTtc = fusedTtc;
          bestStop = {
            action: "acute_stop",
            trackId: tr.id,
            labelSv: spokenLabelSv,
            direction,
            suggestedFreeSide,
            approxMeters,
            ttcSeconds: Number(Math.max(0.2, Math.min(9.9, fusedTtc)).toFixed(1)),
            closingSpeedMps: Number(closingSpeedMps.toFixed(1)),
            confidence: tr.confidence,
            box,
          };
        } else {
          recordNearMissCandidate(
            tr,
            spec,
            direction,
            approxMeters,
            fusedTtc,
            inStopCorridor,
            inCautionCorridor,
            !canFireStop
              ? "stop_cooldown"
              : suppressedByAck
                ? "already_warned"
                : "stop_streak_building",
            box
          );
        }
        continue;
      }

      tr.stopStreak = 0;

        // Level 2 check: CAUTION (strictly forward corridor, requires 3 consecutive frames + never repeats)
      if (inCautionZone) {
        tr.cautionStreak += 1;
        const alreadyWarnedThisTrack =
          tr.riskState !== "clear" ||
          tr.cautionWarnedAt > 0 ||
          tr.stopWarnedAt > 0 ||
          overlapsRecentStaticStop;
        const cautionPriorityScore = fusedTtc;
        if (
          canFireCaution &&
          !alreadyWarnedThisTrack &&
          tr.cautionStreak >= 3 &&
          cautionPriorityScore < bestCautionScore
        ) {
          bestCautionScore = cautionPriorityScore;
          bestCaution = {
            action: "caution",
            trackId: tr.id,
            labelSv: spokenLabelSv,
            direction,
            suggestedFreeSide,
            approxMeters,
            ttcSeconds: Number(Math.max(0.2, Math.min(9.9, fusedTtc)).toFixed(1)),
            closingSpeedMps: Number(closingSpeedMps.toFixed(1)),
            confidence: tr.confidence,
            box,
          };
        } else {
          recordNearMissCandidate(
            tr,
            spec,
            direction,
            approxMeters,
            fusedTtc,
            inStopCorridor,
            inCautionCorridor,
            alreadyWarnedThisTrack
              ? "already_warned"
              : !canFireCaution
                ? "caution_cooldown"
                : "caution_streak_building",
            box
          );
        }
      } else {
        tr.cautionStreak = 0;
        recordNearMissCandidate(
          tr,
          spec,
          direction,
          approxMeters,
          fusedTtc,
          inStopCorridor,
          inCautionCorridor,
          freshDepthOpenFloor
            ? "depth_open_floor_guard"
            : !clearlyApproaching
              ? "not_approaching"
              : "outside_ttc_or_distance",
          box
        );
      }
    }

    this.latestTopObstacle = topSummary;

    const decision = bestStop ?? bestCaution;
    if (!decision && bestNearMiss && now - this.lastNearMissAt >= 2600) {
      this.lastNearMissAt = now;
      this.pendingNearMiss = bestNearMiss;
    }

    // Strict speech priority: 1) acute_stop ALWAYS beats 2) caution
    return decision;
  }

  private updateTracks(detections: WorkerRawBox[], now: number) {
    // Expire tracks unseen for > 1.1s
    this.tracks = this.tracks.filter((tr) => now - tr.lastSeenAt <= 1100);

    const matchedIds = new Set<number>();
    for (const det of detections) {
      let bestTrack: TrackedObstacle | null = null;
      let bestIoU = 0.25;
      // Pass 1: exact same-class match
      for (const tr of this.tracks) {
        if (matchedIds.has(tr.id) || tr.classId !== det.classId) continue;
        const iou = boxIoU(tr, det);
        if (iou > bestIoU) {
          bestIoU = iou;
          bestTrack = tr;
        }
      }
      // Pass 2: class-agnostic static-furniture continuity (prevents table/couch/bed/sink class flicker
      // on the exact same physical obstacle from resetting seenFrames & stopStreak back to 1!)
      if (!bestTrack && STATIC_FURNITURE_CLASS_IDS.has(det.classId)) {
        let bestCrossIoU = 0.42;
        for (const tr of this.tracks) {
          if (matchedIds.has(tr.id) || !STATIC_FURNITURE_CLASS_IDS.has(tr.classId)) continue;
          const iou = boxIoU(tr, det);
          if (iou > bestCrossIoU) {
            bestCrossIoU = iou;
            bestTrack = tr;
          }
        }
      }

      const bw = det.x2 - det.x1;
      const bh = det.y2 - det.y1;
      const area = bw * bh;
      const newScale = Math.max(bh, Math.sqrt(area));

      if (bestTrack) {
        matchedIds.add(bestTrack.id);
        if (bestTrack.classId !== det.classId && det.confidence >= bestTrack.confidence - 0.04) {
          bestTrack.classId = det.classId;
        }
        const dtSec = Math.max(0.05, Math.min(0.9, (now - bestTrack.lastSeenAt) / 1000));
        const instantExpansion =
          bestTrack.scale > 0.02
            ? Math.max(-2.0, Math.min(3.5, (newScale - bestTrack.scale) / (bestTrack.scale * dtSec)))
            : 0;

        bestTrack.area = bestTrack.area * 0.35 + area * 0.65;
        bestTrack.scale = bestTrack.scale * 0.35 + newScale * 0.65;
        bestTrack.emaExpansionRatePerSec =
          bestTrack.emaExpansionRatePerSec * 0.5 + instantExpansion * 0.5;
        bestTrack.x1 = det.x1;
        bestTrack.y1 = det.y1;
        bestTrack.x2 = det.x2;
        bestTrack.y2 = det.y2;
        bestTrack.seenFrames += 1;
        bestTrack.lastSeenAt = now;
        bestTrack.confidence = bestTrack.confidence * 0.4 + det.confidence * 0.6;
      } else {
        this.tracks.push({
          id: this.nextTrackId++,
          classId: det.classId,
          x1: det.x1,
          y1: det.y1,
          x2: det.x2,
          y2: det.y2,
          firstArea: area,
          area,
          scale: newScale,
          emaExpansionRatePerSec: 0,
          seenFrames: 1,
          cautionStreak: 0,
          stopStreak: 0,
          clearStreak: 0,
          riskState: "clear",
          lastSeenAt: now,
          confidence: det.confidence,
          cautionWarnedAt: 0,
          stopWarnedAt: 0,
          warnedScale: 0,
          warnedMeters: 99,
        });
      }
    }
  }
}

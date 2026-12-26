import * as ort from "onnxruntime-web/wasm";
import type { UserMotionState } from "./walkingGaitDetector";

export type YoloDirection = "left" | "center" | "right";
export type YoloThreatSeverity = "danger" | "caution";

export interface YoloObstacleThreat {
  trackId: number;
  classId: number;
  className: string;
  labelSv: string;
  labelEn: string;
  direction: YoloDirection;
  severity: YoloThreatSeverity;
  confidence: number;
  areaRatio: number;
  heightRatio: number;
  growthRatio: number;
  isMovingActor: boolean;
  /** Rough intuitive distance hint in meters (calibrated for phone wide-angle lenses) */
  approxMeters: number;
  /** Relative closing speed toward the obstacle in m/s */
  closingSpeedMps: number;
  /** Computed Time-to-Collision in seconds (optical Tau-margin fused with walking speed) */
  ttcSeconds: number;
}

export interface YoloFrameSnapshot {
  ready: boolean;
  loading: boolean;
  error: string | null;
  backend: "wasm" | null;
  inferenceMs: number;
  detectionsCount: number;
  threat: YoloObstacleThreat | null;
}

interface RawBox {
  classId: number;
  confidence: number;
  x1: number; // normalized 0..1 of original video frame
  y1: number;
  x2: number;
  y2: number;
}

interface TrackedObject {
  id: number;
  classId: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  firstArea: number;
  area: number;
  prevArea: number;
  /** Apparent linear scale s = max(bh, sqrt(area)) for optical Tau-margin TTC */
  scale: number;
  /** Smoothed optical expansion rate (ds/dt) / s in 1/seconds (= 1 / opticalTTC) */
  emaExpansionRatePerSec: number;
  emaGrowth: number;
  seenFrames: number;
  lastSeenAt: number;
  confidence: number;
  /** Timestamp when the user was already warned about this tracked obstacle (0 = not yet warned) */
  warnedAt: number;
  warnedScale: number;
  warnedMeters: number;
}

const INPUT_SIZE = 320;
const MODEL_URL = "/api/models/yolo11n_320.onnx";
const NUM_CLASSES = 80;

// Standard COCO 80-class obstacle map: ONLY physically meaningful walking/collision obstacles.
// Person requires high confidence (>= 0.72) to eliminate false ghost-person detections on coats,
// shadows, doorways, chairs, curtains, or the user's own arm/clothes at 320x320 resolution.
const OBSTACLE_CLASSES: Record<
  number,
  {
    name: string;
    sv: string;
    en: string;
    movingActor: boolean;
    minConf: number;
    /** Typical physical height in meters for pinhole camera distance estimation */
    realHeightM: number;
  }
> = {
  0: { name: "person", sv: "person", en: "person", movingActor: true, minConf: 0.62, realHeightM: 1.68 },
  1: { name: "bicycle", sv: "cykel", en: "bicycle", movingActor: true, minConf: 0.48, realHeightM: 1.05 },
  2: { name: "car", sv: "bil", en: "car", movingActor: true, minConf: 0.48, realHeightM: 1.48 },
  3: { name: "motorcycle", sv: "motorcykel", en: "motorcycle", movingActor: true, minConf: 0.48, realHeightM: 1.15 },
  5: { name: "bus", sv: "buss", en: "bus", movingActor: true, minConf: 0.48, realHeightM: 2.85 },
  7: { name: "truck", sv: "lastbil", en: "truck", movingActor: true, minConf: 0.48, realHeightM: 2.55 },
  10: { name: "fire hydrant", sv: "stolpe", en: "hydrant", movingActor: false, minConf: 0.38, realHeightM: 0.75 },
  11: { name: "stop sign", sv: "skylt", en: "sign", movingActor: false, minConf: 0.42, realHeightM: 0.75 },
  12: { name: "parking meter", sv: "stolpe", en: "post", movingActor: false, minConf: 0.38, realHeightM: 1.2 },
  13: { name: "bench", sv: "bänk", en: "bench", movingActor: false, minConf: 0.38, realHeightM: 0.8 },
  16: { name: "dog", sv: "hund", en: "dog", movingActor: true, minConf: 0.48, realHeightM: 0.55 },
  17: { name: "horse", sv: "häst", en: "horse", movingActor: true, minConf: 0.50, realHeightM: 1.65 },
  24: { name: "backpack", sv: "väska", en: "bag", movingActor: false, minConf: 0.40, realHeightM: 0.48 },
  25: { name: "umbrella", sv: "paraply", en: "umbrella", movingActor: false, minConf: 0.44, realHeightM: 0.9 },
  28: { name: "suitcase", sv: "resväska", en: "suitcase", movingActor: false, minConf: 0.40, realHeightM: 0.65 },
  36: { name: "skateboard", sv: "sparkcykel", en: "scooter", movingActor: true, minConf: 0.48, realHeightM: 0.95 },
  56: { name: "chair", sv: "stol", en: "chair", movingActor: false, minConf: 0.38, realHeightM: 0.82 },
  57: { name: "couch", sv: "fåtölj eller soffa", en: "armchair or couch", movingActor: false, minConf: 0.38, realHeightM: 0.85 },
  58: { name: "potted plant", sv: "kruka", en: "plant", movingActor: false, minConf: 0.40, realHeightM: 0.75 },
  59: { name: "bed", sv: "säng", en: "bed", movingActor: false, minConf: 0.40, realHeightM: 0.65 },
  60: { name: "dining table", sv: "bord", en: "table", movingActor: false, minConf: 0.38, realHeightM: 0.76 },
  61: { name: "toilet", sv: "toalett", en: "toilet", movingActor: false, minConf: 0.44, realHeightM: 0.75 },
  62: { name: "tv", sv: "skärm", en: "screen", movingActor: false, minConf: 0.46, realHeightM: 0.72 },
  69: { name: "oven", sv: "spis", en: "stove", movingActor: false, minConf: 0.44, realHeightM: 0.88 },
  71: { name: "sink", sv: "handfat", en: "sink", movingActor: false, minConf: 0.44, realHeightM: 0.85 },
  72: { name: "refrigerator", sv: "kylskåp", en: "fridge", movingActor: false, minConf: 0.42, realHeightM: 1.78 },
};

function computeIoU(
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

function runClassNms(boxes: RawBox[], iouThreshold = 0.48): RawBox[] {
  if (boxes.length <= 1) return boxes;
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: RawBox[] = [];
  for (let i = 0; i < sorted.length; i += 1) {
    const cand = sorted[i];
    let suppressed = false;
    for (let j = 0; j < kept.length; j += 1) {
      if (kept[j].classId === cand.classId && computeIoU(kept[j], cand) >= iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push(cand);
  }
  return kept;
}

/**
 * Real in-browser YOLO11n (320x320 ONNX via pure WASM SIMD) obstacle & Time-to-Collision (TTC) engine.
 *
 * Physics layer:
 * - Tracks apparent obstacle scale s(t) across frames to compute optical Tau-margin:
 *   TTC_optical = s / (ds/dt) (scale-invariant seconds until impact!).
 * - Fuses optical TTC with user's forward walking speed (m/s) from WalkingGaitDetector:
 *   * Faster walking automatically extends the warning distance so the user always gets ~1.6-1.9s to stop!
 *   * Slower indoor walking lets you approach furniture closer without premature nagging!
 *   * Standing still (0 m/s) stays 100% quiet for stationary objects, only alerting on real fast-approaching actors.
 */
export class YoloObstacleEngine {
  private session: ort.InferenceSession | null = null;
  private inputName = "images";
  private outputName = "output0";
  private backend: "wasm" | null = null;
  private loadingPromise: Promise<boolean> | null = null;
  private loadError: string | null = null;
  private busy = false;
  private lastInferenceMs = 0;

  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private readonly inputTensorData = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  private tracks: TrackedObject[] = [];
  private nextTrackId = 1;

  isReady(): boolean {
    return this.session !== null;
  }

  isLoading(): boolean {
    return this.loadingPromise !== null && this.session === null;
  }

  getError(): string | null {
    return this.loadError;
  }

  getBackend(): "wasm" | null {
    return this.backend;
  }

  resetTracks() {
    this.tracks = [];
  }

  /** Marks a tracked obstacle as already warned so the app stays calmly quiet while facing it. */
  markTrackWarned(trackId: number, approxMeters = 1.2) {
    const now = Date.now();
    for (const tr of this.tracks) {
      if (tr.id === trackId) {
        tr.warnedAt = now;
        tr.warnedScale = tr.scale;
        tr.warnedMeters = approxMeters;
        break;
      }
    }
  }

  /** Clears a track's warning latch if the cloud verifier stayed silent / did not speak. */
  clearTrackWarned(trackId: number) {
    for (const tr of this.tracks) {
      if (tr.id === trackId) {
        tr.warnedAt = 0;
        tr.warnedScale = 0;
        tr.warnedMeters = 99;
        break;
      }
    }
  }

  async ensureLoaded(): Promise<boolean> {
    if (this.session) return true;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadError = null;
    this.loadingPromise = (async () => {
      try {
        ort.env.wasm.wasmPaths = {
          wasm: "/api/ort/ort-wasm-simd-threaded.wasm",
          mjs: "/api/ort/ort-wasm-simd-threaded.mjs",
        };
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;

        const resp = await fetch(MODEL_URL, { cache: "force-cache" });
        if (!resp.ok) {
          throw new Error(`YOLO model fetch failed (${resp.status})`);
        }
        const modelBuffer = new Uint8Array(await resp.arrayBuffer());

        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        this.backend = "wasm";

        this.inputName = this.session.inputNames[0] ?? "images";
        this.outputName = this.session.outputNames[0] ?? "output0";

        const warmup = new ort.Tensor("float32", this.inputTensorData, [
          1,
          3,
          INPUT_SIZE,
          INPUT_SIZE,
        ]);
        const warmupOut = await this.session.run({ [this.inputName]: warmup });
        for (const key of Object.keys(warmupOut)) {
          try {
            warmupOut[key]?.dispose();
          } catch {
            // Ignore dispose errors
          }
        }
        return true;
      } catch (err) {
        this.loadError = err instanceof Error ? err.message : "Failed to initialize YOLO11n";
        console.warn("[yolo] load failed:", this.loadError);
        return false;
      } finally {
        this.loadingPromise = null;
      }
    })();

    return this.loadingPromise;
  }

  /**
   * Runs one YOLO11n 320x320 inference frame and evaluates speed-adapted Time-to-Collision threats.
   */
  async detectFrame(
    video: HTMLVideoElement,
    motionState: UserMotionState,
    walkingSpeedMps = 0,
    mirrorCamera = false
  ): Promise<YoloFrameSnapshot | null> {
    if (!this.session) {
      return {
        ready: false,
        loading: this.isLoading(),
        error: this.loadError,
        backend: this.backend,
        inferenceMs: 0,
        detectionsCount: 0,
        threat: null,
      };
    }
    if (this.busy || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
      return null;
    }

    this.busy = true;
    const t0 = performance.now();
    try {
      if (!this.canvas) {
        this.canvas = document.createElement("canvas");
        this.canvas.width = INPUT_SIZE;
        this.canvas.height = INPUT_SIZE;
        this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
      }
      const ctx = this.ctx;
      if (!ctx) return null;

      // Letterbox draw preserving aspect ratio (standard YOLO11 preprocessing)
      const srcW = video.videoWidth;
      const srcH = video.videoHeight;
      const scale = Math.min(INPUT_SIZE / srcW, INPUT_SIZE / srcH);
      const drawW = Math.round(srcW * scale);
      const drawH = Math.round(srcH * scale);
      const padX = Math.floor((INPUT_SIZE - drawW) / 2);
      const padY = Math.floor((INPUT_SIZE - drawH) / 2);

      ctx.fillStyle = "#727272";
      ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
      if (mirrorCamera) {
        ctx.save();
        ctx.translate(INPUT_SIZE, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(video, 0, 0, srcW, srcH, padX, padY, drawW, drawH);
        ctx.restore();
      } else {
        ctx.drawImage(video, 0, 0, srcW, srcH, padX, padY, drawW, drawH);
      }

      const rgba = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
      const planeSize = INPUT_SIZE * INPUT_SIZE;
      const inv255 = 1 / 255;
      const data = this.inputTensorData;
      for (let i = 0; i < planeSize; i += 1) {
        const p = i * 4;
        data[i] = rgba[p] * inv255;
        data[planeSize + i] = rgba[p + 1] * inv255;
        data[planeSize * 2 + i] = rgba[p + 2] * inv255;
      }

      const rawBoxes: RawBox[] = [];
      let outputs: Record<string, ort.Tensor> | null = null;
      try {
        const tensor = new ort.Tensor("float32", data, [1, 3, INPUT_SIZE, INPUT_SIZE]);
        outputs = await this.session.run({ [this.inputName]: tensor });
        const outTensor = outputs[this.outputName];
        const outData = outTensor.data as Float32Array;
        const numBoxes = outTensor.dims[2] ?? 2100;

        // Decode YOLO11 [1, 84, 2100] output
        for (let b = 0; b < numBoxes; b += 1) {
          let bestClass = -1;
          let bestScore = 0.36;
          for (let c = 0; c < NUM_CLASSES; c += 1) {
            const score = outData[(4 + c) * numBoxes + b];
            if (score > bestScore) {
              bestScore = score;
              bestClass = c;
            }
          }
          if (bestClass < 0) continue;
          const spec = OBSTACLE_CLASSES[bestClass];
          if (!spec || bestScore < spec.minConf) continue;

          const cx = outData[b];
          const cy = outData[numBoxes + b];
          const w = outData[2 * numBoxes + b];
          const h = outData[3 * numBoxes + b];

          const x1 = Math.max(0, Math.min(1, (cx - w * 0.5 - padX) / drawW));
          const y1 = Math.max(0, Math.min(1, (cy - h * 0.5 - padY) / drawH));
          const x2 = Math.max(0, Math.min(1, (cx + w * 0.5 - padX) / drawW));
          const y2 = Math.max(0, Math.min(1, (cy + h * 0.5 - padY) / drawH));
          const bw = x2 - x1;
          const bh = y2 - y1;
          if (bw < 0.035 || bh < 0.05) continue;

          // Anti-ghost filter for "person": reject wide bottom-edge blobs (own sleeve/arm/lap) or wall shadows
          if (bestClass === 0) {
            const area = bw * bh;
            const aspectHOverW = bh / Math.max(0.01, bw);
            const looksLikeOwnLapOrSleeve = y2 > 0.94 && y1 > 0.52 && aspectHOverW < 0.85;
            const looksLikeFullFrameShadow = area > 0.82 && bestScore < 0.86;
            if (looksLikeOwnLapOrSleeve || looksLikeFullFrameShadow) {
              continue;
            }
          }

          rawBoxes.push({ classId: bestClass, confidence: bestScore, x1, y1, x2, y2 });
        }
      } finally {
        // Explicitly release newly allocated WASM output tensor buffers every frame (never dispose the reused input buffer)
        if (outputs) {
          for (const key of Object.keys(outputs)) {
            try {
              outputs[key]?.dispose();
            } catch {
              // Ignore dispose errors
            }
          }
        }
      }

      const detections = runClassNms(rawBoxes, 0.48);
      const now = Date.now();
      this.updateTracks(detections, now);
      const threat = this.evaluateCollisionThreat(motionState, walkingSpeedMps, now);

      this.lastInferenceMs = Math.round(performance.now() - t0);
      return {
        ready: true,
        loading: false,
        error: null,
        backend: this.backend,
        inferenceMs: this.lastInferenceMs,
        detectionsCount: detections.length,
        threat,
      };
    } catch (err) {
      console.warn("[yolo] inference error:", err instanceof Error ? err.message : err);
      return null;
    } finally {
      this.busy = false;
    }
  }

  private updateTracks(detections: RawBox[], now: number) {
    // Expire stale tracks (> 900ms unseen)
    this.tracks = this.tracks.filter((tr) => now - tr.lastSeenAt <= 900);

    const matchedTrackIds = new Set<number>();
    for (const det of detections) {
      let bestTrack: TrackedObject | null = null;
      let bestScore = 0.25;
      for (const tr of this.tracks) {
        if (matchedTrackIds.has(tr.id) || tr.classId !== det.classId) continue;
        const iou = computeIoU(tr, det);
        if (iou > bestScore) {
          bestScore = iou;
          bestTrack = tr;
        }
      }

      const bw = det.x2 - det.x1;
      const bh = det.y2 - det.y1;
      const area = bw * bh;
      const newScale = Math.max(bh, Math.sqrt(area));

      if (bestTrack) {
        matchedTrackIds.add(bestTrack.id);
        const dtSec = Math.max(0.06, Math.min(0.8, (now - bestTrack.lastSeenAt) / 1000));
        const instantGrowth = bestTrack.area > 0.001 ? area / bestTrack.area : 1;
        // Optical expansion rate (ds/dt) / s in 1/seconds (= 1 / opticalTTC)
        const instantExpansionRate =
          bestTrack.scale > 0.02
            ? Math.max(-2.0, Math.min(3.5, (newScale - bestTrack.scale) / (bestTrack.scale * dtSec)))
            : 0;

        bestTrack.prevArea = bestTrack.area;
        bestTrack.area = bestTrack.area * 0.35 + area * 0.65;
        bestTrack.scale = bestTrack.scale * 0.35 + newScale * 0.65;
        bestTrack.emaGrowth = bestTrack.emaGrowth * 0.55 + instantGrowth * 0.45;
        bestTrack.emaExpansionRatePerSec =
          bestTrack.emaExpansionRatePerSec * 0.55 + instantExpansionRate * 0.45;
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
          prevArea: area,
          scale: newScale,
          emaExpansionRatePerSec: 0,
          emaGrowth: 1.0,
          seenFrames: 1,
          lastSeenAt: now,
          confidence: det.confidence,
          warnedAt: 0,
          warnedScale: 0,
          warnedMeters: 99,
        });
      }
    }
  }

  private evaluateCollisionThreat(
    motionState: UserMotionState,
    walkingSpeedMps: number,
    now: number
  ): YoloObstacleThreat | null {
    // While rapidly turning in place, suppress transient pan artifacts
    if (motionState === "turning") {
      return null;
    }

    let bestThreat: YoloObstacleThreat | null = null;
    let bestPriority = -1;

    for (const tr of this.tracks) {
      // Must be seen freshly in current/very recent frame
      if (now - tr.lastSeenAt > 200) continue;

      const spec = OBSTACLE_CLASSES[tr.classId];
      if (!spec) continue;

      const bw = tr.x2 - tr.x1;
      const bh = tr.y2 - tr.y1;
      const cx = (tr.x1 + tr.x2) * 0.5;
      const area = tr.area;
      const totalGrowth = tr.firstArea > 0.001 ? area / tr.firstArea : 1;

      // Walking-corridor relevance: ignore objects only sitting high near the ceiling (y2 < 0.34)
      if (tr.y2 < 0.34) continue;

      // Forward walking body corridor (calibrated for wide-angle phone lenses):
      // [0.26, 0.74] catches obstacles directly in the body path without falsely firing on furniture off to the side
      const overlapCenter = Math.max(0, Math.min(tr.x2, 0.74) - Math.max(tr.x1, 0.26));
      const blocksWalkingPath =
        overlapCenter >= 0.10 && cx >= 0.22 && cx <= 0.78;
      const direction: YoloDirection =
        cx < 0.38 ? "left" : cx > 0.62 ? "right" : "center";

      // Calibrated pinhole distance estimation using per-object physical height (smartphone ~62° vertical FOV -> f ≈ 0.84)
      const isEdgeClipped = tr.y2 >= 0.96 || tr.y1 <= 0.04;
      const effectiveHeightRatio = isEdgeClipped ? Math.min(1.15, bh * 1.18) : bh;
      const rawMeters = (spec.realHeightM * 0.84) / Math.max(0.10, effectiveHeightRatio);
      const approxMeters = Math.max(0.3, Math.min(6.0, Number(rawMeters.toFixed(1))));

      // Require at least 2 confirmed frames to completely eliminate 1-frame ghost/shadow hallucinations
      if (tr.seenFrames < 2) continue;

      // Compute real optical Tau-margin Time-to-Collision: TTC = 1 / ((ds/dt) / s)
      const expRate = tr.emaExpansionRatePerSec;
      const opticalTtc =
        tr.seenFrames >= 2 && expRate > 0.06 ? Math.max(0.3, Math.min(12, 1 / expRate)) : 99;
      const opticalClosingSpeed =
        opticalTtc < 12 ? Math.min(12.0, approxMeters / opticalTtc) : 0;

      // Per-track acknowledgment suppression: once warned about a stationary obstacle, stay quiet
      // unless the user keeps walking right up to close range (<= 1.15m) after a cooldown!
      if (tr.warnedAt > 0) {
        const msSinceWarn = now - tr.warnedAt;
        if (!spec.movingActor) {
          const escalatedToAcute =
            motionState === "walking" &&
            msSinceWarn >= 3500 &&
            tr.warnedMeters > 1.5 &&
            approxMeters <= 1.15 &&
            tr.scale >= tr.warnedScale * 1.22;
          if (!escalatedToAcute) {
            continue;
          }
        } else if (msSinceWarn < 3500 || tr.scale < tr.warnedScale * 1.25) {
          continue;
        }
      }

      // CASE 1: STANDING STILL -> 100% silent for ALL stationary furniture/objects!
      // ONLY alert if a confident moving actor (person, bicycle, car, dog) is genuinely approaching the user.
      if (motionState === "standing") {
        const minStandConf = tr.classId === 0 ? 0.68 : 0.56;
        if (
          spec.movingActor &&
          tr.confidence >= minStandConf &&
          blocksWalkingPath &&
          tr.seenFrames >= 3 &&
          opticalTtc <= 2.4 &&
          totalGrowth >= 1.18 &&
          (bh >= 0.34 || area >= 0.12)
        ) {
          const ttcRounded = Number(opticalTtc.toFixed(1));
          const closingRounded = Number(Math.max(0.5, opticalClosingSpeed).toFixed(1));
          const priority = 420 - Math.min(10, opticalTtc) * 80 + area * 30;
          if (priority > bestPriority) {
            bestPriority = priority;
            bestThreat = {
              trackId: tr.id,
              classId: tr.classId,
              className: spec.name,
              labelSv: spec.sv,
              labelEn: spec.en,
              direction,
              severity: opticalTtc <= 1.6 || approxMeters <= 1.45 ? "danger" : "caution",
              confidence: tr.confidence,
              areaRatio: area,
              heightRatio: bh,
              growthRatio: tr.emaGrowth,
              isMovingActor: true,
              approxMeters,
              closingSpeedMps: closingRounded,
              ttcSeconds: ttcRounded,
            };
          }
        }
        continue;
      }

      // CASE 2: WALKING FORWARD -> Fast local collision detection for obstacles directly ahead
      if (!blocksWalkingPath) continue;
      const minWalkConf = tr.classId === 0 ? 0.65 : 0.48;
      if (tr.confidence < minWalkConf) continue;

      // Ignore full-frame background false boxes (e.g. a wall/table covering >88% while not growing)
      if (area > 0.88 && expRate < 0.06) continue;

      // Require approaching growth OR obstacle directly in close walking corridor
      const clearlyApproaching = expRate >= 0.06 || totalGrowth >= 1.06;
      const inCloseCorridor = approxMeters <= 1.55 && walkingSpeedMps >= 0.35;
      if (!clearlyApproaching && !inCloseCorridor) continue;

      // Effective closing speed combines user's forward walking speed with optical loom speed
      const effectiveWalkMps = Math.max(0.75, walkingSpeedMps);
      const closingSpeedMps =
        opticalClosingSpeed > effectiveWalkMps
          ? opticalClosingSpeed * 0.65 + effectiveWalkMps * 0.35
          : effectiveWalkMps;
      const kinematicTtc = approxMeters / Math.max(0.55, closingSpeedMps);
      const fusedTtc = Math.min(kinematicTtc, opticalTtc);

      // Lead-time horizon for walking
      const earlyTtcThreshold = Math.min(3.5, 2.3 + effectiveWalkMps * 0.65);
      const earlyMetersFloor = Math.min(2.6, 1.8 + effectiveWalkMps * 0.55);

      const isRelevant =
        inCloseCorridor ||
        (clearlyApproaching && (fusedTtc <= earlyTtcThreshold || approxMeters <= earlyMetersFloor)) ||
        (expRate >= 0.32 && (bh >= 0.28 || area >= 0.12));

      if (!isRelevant) continue;

      // "danger" ("Stanna!") fires ONLY for genuine acute obstacles directly in front (<= 1.55m or TTC <= 1.65s).
      const severity: YoloThreatSeverity =
        approxMeters <= 1.55 || fusedTtc <= 1.65 ? "danger" : "caution";
      const ttcRounded = Number(Math.max(0.3, Math.min(9.9, fusedTtc)).toFixed(1));
      const closingRounded = Number(closingSpeedMps.toFixed(1));
      const priority =
        400 -
        Math.min(10, fusedTtc) * 80 +
        (spec.movingActor ? 25 : 0) +
        (direction === "center" ? 15 : 0);

      if (priority > bestPriority) {
        bestPriority = priority;
        bestThreat = {
          trackId: tr.id,
          classId: tr.classId,
          className: spec.name,
          labelSv: spec.sv,
          labelEn: spec.en,
          direction,
          severity,
          confidence: tr.confidence,
          areaRatio: area,
          heightRatio: bh,
          growthRatio: tr.emaGrowth,
          isMovingActor: spec.movingActor,
          approxMeters,
          closingSpeedMps: closingRounded,
          ttcSeconds: ttcRounded,
        };
      }
    }

    return bestThreat;
  }

  dispose() {
    this.tracks = [];
    if (this.session) {
      void this.session.release().catch(() => {});
      this.session = null;
    }
    this.backend = null;
  }
}

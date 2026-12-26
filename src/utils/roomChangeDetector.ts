export interface CenterBarrierMetrics {
  /** Average spatial gradient (edge detail) in forward center box [0.25..0.75, 0.16..0.66]; very low when right in front of a wall/closed door */
  centerEdgeEnergy: number;
  /** Standard deviation of luminance in forward center box; very low on uniform close wall/door */
  centerLumaStd: number;
  /** Average luminance in forward center box (0..255) to avoid triggering in pitch dark */
  centerMeanLuma: number;
  /** Left vs right visual openness hint (more edge depth/structure = more open room; uniform = blocked wall) */
  freeSide: "left" | "right" | "unknown";
  /** Horizontal-to-vertical edge ratio in lower forward path [0.23..0.77, 0.44..0.94]; high on parallel stair steps */
  lowerHvRatio: number;
  /** Distinct horizontal step-transition peaks in lower forward path (stairs have >= 4 periodic edges) */
  stepRowPeaks: number;
  /** Brightness drop from near floor (y 83..94%) to mid corridor (y 48..68%); positive when approaching dark stairwell drop */
  nearMinusMidLuma: number;
}

export interface RoomSample {
  /** Frame-to-frame camera movement (0..100). */
  motionPercent: number;
  /** Brightness-immune structural difference from the last described room (0..100). */
  roomDriftPercent: number;
  /** Signed horizontal pixel pan step since last sample (positive = turned left, negative = turned right). */
  panStepPx: number;
  /** Accumulated horizontal pan magnitude since last anchor (visual fallback when hardware gyro is unavailable). */
  visualTurnAccum: number;
  /** Average frame luminance (0..255) for automatic low-light flashlight control. */
  avgLuma: number;
  /** True when the camera lens is covered or the room is pitch dark. */
  isDarkOrBlocked: boolean;
  /** True once a genuine new room or markedly different view has stabilized. */
  newRoomReady: boolean;
  /** Zero-VRAM local forward-surface & stair metrics for close wall / closed door / stair backup detection. */
  barrier: CenterBarrierMetrics;
}

const EMPTY_BARRIER: CenterBarrierMetrics = {
  centerEdgeEnergy: 20,
  centerLumaStd: 40,
  centerMeanLuma: 120,
  freeSide: "unknown",
  lowerHvRatio: 1.0,
  stepRowPeaks: 0,
  nearMinusMidLuma: 0,
};

/**
 * Simple, responsive, brightness-immune room, turn, and close-wall detector.
 *
 * Uses zero-mean structural comparison (subtracting global brightness shift)
 * so phone auto-exposure or lamp flicker while standing still stays under ~4% drift.
 * Also computes zero-GPU-memory forward center flatness to guard against walking into
 * flat walls or closed doors when YOLO11n COCO has no wall/door class.
 */
export class RoomChangeDetector {
  private readonly width = 48;
  private readonly height = 36;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly bufA: Uint8Array;
  private readonly bufB: Uint8Array;
  private readonly anchorBuf: Uint8Array;
  private readonly projA: Float32Array;
  private readonly projB: Float32Array;

  private useBufA = true;
  private hasPrev = false;
  private hasAnchor = false;
  private lastAvgLuma = 0;
  private anchorMean = 0;
  private changedStreak = 0;
  private visualPanAccum = 0;

  constructor() {
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    const size = this.width * this.height;
    this.bufA = new Uint8Array(size);
    this.bufB = new Uint8Array(size);
    this.anchorBuf = new Uint8Array(size);
    this.projA = new Float32Array(this.width);
    this.projB = new Float32Array(this.width);
  }

  reset() {
    this.hasPrev = false;
    this.hasAnchor = false;
    this.lastAvgLuma = 0;
    this.anchorMean = 0;
    this.changedStreak = 0;
    this.visualPanAccum = 0;
  }

  resetStreak() {
    this.changedStreak = 0;
  }

  /** Lock the current camera view as the described baseline. */
  markDescribed(video?: HTMLVideoElement | null) {
    if (video && this.ctx && video.readyState >= 2 && video.videoWidth > 0) {
      this.sample(video);
    }
    if (!this.hasPrev) return;
    const latest = this.useBufA ? this.bufB : this.bufA;
    this.anchorBuf.set(latest);
    this.anchorMean = this.lastAvgLuma;
    this.hasAnchor = true;
    this.changedStreak = 0;
    this.visualPanAccum = 0;
  }

  private estimateHorizontalShift(curr: Float32Array, prev: Float32Array): number {
    const maxShift = 8;
    const start = maxShift;
    const end = this.width - maxShift;
    let bestShift = 0;
    let bestErr = Number.POSITIVE_INFINITY;
    let zeroErr = 0;

    for (let shift = -maxShift; shift <= maxShift; shift++) {
      let err = 0;
      for (let x = start; x < end; x++) {
        err += Math.abs(curr[x] - prev[x - shift]);
      }
      const avgErr = err / (end - start);
      if (shift === 0) zeroErr = avgErr;
      if (avgErr < bestErr) {
        bestErr = avgErr;
        bestShift = shift;
      }
    }

    // Require clear improvement over zero-shift so noise doesn't look like turning
    return zeroErr - bestErr >= 1.2 ? bestShift : 0;
  }

  private computeBarrierMetrics(curr: Uint8Array): CenterBarrierMetrics {
    const w = this.width;
    const y1 = 6;
    const y2 = 24;
    const cx1 = 12;
    const cx2 = 36;

    let cSum = 0;
    let cSqSum = 0;
    let cEdgeSum = 0;
    let cCount = 0;

    let lEdgeSum = 0;
    let lCount = 0;
    let rEdgeSum = 0;
    let rCount = 0;

    for (let y = y1; y < y2; y++) {
      const row = y * w;
      const rowDown = (y + 1) * w;
      for (let x = 2; x < w - 2; x++) {
        const v = curr[row + x];
        const gx = Math.abs(curr[row + x + 1] - v);
        const gy = Math.abs(curr[rowDown + x] - v);
        const edge = gx + gy;

        if (x >= cx1 && x < cx2) {
          cSum += v;
          cSqSum += v * v;
          cEdgeSum += edge;
          cCount++;
        } else if (x < cx1) {
          lEdgeSum += edge;
          lCount++;
        } else {
          rEdgeSum += edge;
          rCount++;
        }
      }
    }

    const centerMeanLuma = cCount > 0 ? cSum / cCount : 120;
    const variance =
      cCount > 0 ? Math.max(0, cSqSum / cCount - centerMeanLuma * centerMeanLuma) : 1600;
    const centerLumaStd = Math.sqrt(variance);
    const centerEdgeEnergy = cCount > 0 ? cEdgeSum / cCount : 20;

    const leftEdge = lCount > 0 ? lEdgeSum / lCount : 0;
    const rightEdge = rCount > 0 ? rEdgeSum / rCount : 0;
    const freeSide: "left" | "right" | "unknown" =
      leftEdge > rightEdge * 1.28 + 1.5
        ? "left"
        : rightEdge > leftEdge * 1.28 + 1.5
          ? "right"
          : "unknown";

    // Zero-VRAM local stair-step signature in lower forward walking path (y: 16..34, x: 11..37)
    let lowerH = 0;
    let lowerV = 0;
    const rowMeans = new Float32Array(this.height);
    for (let y = 15; y < this.height - 1; y++) {
      const row = y * w;
      const rowUp = (y - 1) * w;
      const rowDn = (y + 1) * w;
      let rowSum = 0;
      let rowCnt = 0;
      for (let x = 11; x < 37; x++) {
        rowSum += curr[row + x];
        rowCnt++;
        if (y >= 16) {
          lowerH += Math.abs(curr[rowDn + x] - curr[rowUp + x]);
          lowerV += Math.abs(curr[row + x + 1] - curr[row + x - 1]);
        }
      }
      rowMeans[y] = rowCnt > 0 ? rowSum / rowCnt : 0;
    }

    const lowerHvRatio = Number((lowerH / Math.max(1, lowerV)).toFixed(2));
    let stepRowPeaks = 0;
    let lastPeakY = -10;
    for (let y = 17; y < this.height - 2; y++) {
      const grad = Math.abs(rowMeans[y + 1] - rowMeans[y - 1]);
      const prevGrad = Math.abs(rowMeans[y] - rowMeans[y - 2]);
      const nextGrad = Math.abs(rowMeans[y + 2] - rowMeans[y]);
      if (grad >= 10.5 && grad >= prevGrad && grad >= nextGrad && y - lastPeakY >= 2) {
        stepRowPeaks += 1;
        lastPeakY = y;
      }
    }

    let nearSum = 0;
    let nearCnt = 0;
    for (let y = 30; y < this.height - 1; y++) {
      nearSum += rowMeans[y];
      nearCnt++;
    }
    let midSum = 0;
    let midCnt = 0;
    for (let y = 17; y < 25; y++) {
      midSum += rowMeans[y];
      midCnt++;
    }
    const nearMinusMidLuma = Math.round(
      (nearCnt > 0 ? nearSum / nearCnt : 0) - (midCnt > 0 ? midSum / midCnt : 0)
    );

    return {
      centerEdgeEnergy: Number(centerEdgeEnergy.toFixed(1)),
      centerLumaStd: Number(centerLumaStd.toFixed(1)),
      centerMeanLuma: Math.round(centerMeanLuma),
      freeSide,
      lowerHvRatio,
      stepRowPeaks,
      nearMinusMidLuma,
    };
  }

  sample(video: HTMLVideoElement): RoomSample {
    if (!this.ctx || video.readyState < 2 || video.videoWidth === 0) {
      return {
        motionPercent: 0,
        roomDriftPercent: 0,
        panStepPx: 0,
        visualTurnAccum: 0,
        avgLuma: 120,
        isDarkOrBlocked: false,
        newRoomReady: false,
        barrier: EMPTY_BARRIER,
      };
    }

    this.ctx.drawImage(video, 0, 0, this.width, this.height);
    const { data } = this.ctx.getImageData(0, 0, this.width, this.height);
    const pixelCount = this.width * this.height;
    const curr = this.useBufA ? this.bufA : this.bufB;
    const prev = this.hasPrev ? (this.useBufA ? this.bufB : this.bufA) : null;
    const currProj = this.useBufA ? this.projA : this.projB;
    const prevProj = this.hasPrev ? (this.useBufA ? this.projB : this.projA) : null;
    currProj.fill(0);

    let lumaSum = 0;
    let motionDiffSum = 0;

    for (let yPos = 0; yPos < this.height; yPos++) {
      const inBand = yPos >= 6 && yPos < 30;
      const rowOffset = yPos * this.width;
      for (let xPos = 0; xPos < this.width; xPos++) {
        const p = rowOffset + xPos;
        const i = p * 4;
        const y = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
        curr[p] = y;
        lumaSum += y;
        if (inBand) {
          currProj[xPos] += y;
        }
        if (prev) {
          motionDiffSum += Math.abs(y - prev[p]);
        }
      }
    }

    const bandRows = 24;
    for (let x = 0; x < this.width; x++) {
      currProj[x] /= bandRows;
    }

    const avgLuma = lumaSum / pixelCount;
    this.lastAvgLuma = avgLuma;
    const isDarkOrBlocked = avgLuma < 14;
    const motionPercent = prev
      ? Math.min(100, Math.round((motionDiffSum / pixelCount / 255) * 400))
      : 0;
    const barrier = this.computeBarrierMetrics(curr);

    let panStepPx = 0;
    if (prevProj && !isDarkOrBlocked) {
      panStepPx = this.estimateHorizontalShift(currProj, prevProj);
      if (Math.abs(panStepPx) >= 2) {
        this.visualPanAccum += panStepPx;
        if (this.visualPanAccum > 80) this.visualPanAccum = 80;
        if (this.visualPanAccum < -80) this.visualPanAccum = -80;
      }
    }

    let roomDriftPercent = 0;
    if (!this.hasAnchor) {
      this.anchorBuf.set(curr);
      this.anchorMean = avgLuma;
      this.hasAnchor = true;
      this.visualPanAccum = 0;
    } else {
      const meanOffset = avgLuma - this.anchorMean;
      let structDiffSum = 0;
      for (let p = 0; p < pixelCount; p++) {
        structDiffSum += Math.abs(curr[p] - this.anchorBuf[p] - meanOffset);
      }
      roomDriftPercent = Math.min(100, Math.round((structDiffSum / pixelCount / 255) * 420));
    }

    this.hasPrev = true;
    this.useBufA = !this.useBufA;

    if (isDarkOrBlocked) {
      this.changedStreak = 0;
      return {
        motionPercent,
        roomDriftPercent,
        panStepPx: 0,
        visualTurnAccum: Math.abs(this.visualPanAccum),
        avgLuma: Math.round(avgLuma),
        isDarkOrBlocked: true,
        newRoomReady: false,
        barrier,
      };
    }

    if (roomDriftPercent >= 26) {
      this.changedStreak = Math.min(12, this.changedStreak + 1);
    } else if (roomDriftPercent < 18) {
      this.changedStreak = 0;
    } else {
      this.changedStreak = Math.max(0, this.changedStreak - 1);
    }

    const settledNewView = this.changedStreak >= 3 && motionPercent <= 18;
    const steadyWalkNewRoom = this.changedStreak >= 6 && roomDriftPercent >= 34;
    const newRoomReady = settledNewView || steadyWalkNewRoom;

    return {
      motionPercent,
      roomDriftPercent,
      panStepPx,
      visualTurnAccum: Math.abs(this.visualPanAccum),
      avgLuma: Math.round(avgLuma),
      isDarkOrBlocked: false,
      newRoomReady,
      barrier,
    };
  }
}

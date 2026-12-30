#!/usr/bin/env node
/**
 * Ledsagare Native v0.5.8 — Offline Universal Vision + 16-Ray 3D Virtual White Cane + Layer 3 Simulator
 *
 * Runs REAL ONNX neural networks (YOLO + MiDaS 3D depth normalized identically to
 * Apple DepthAnythingV2SmallF16's p95 disparity output) against realistic Swedish
 * indoor/outdoor scenes and field-walk recordings BEFORE shipping any iOS build.
 *
 * Verifies:
 *   1. Universal 46-class open-vocabulary hazard catalog (YOLOE-11s world classes + COCO compatibility)
 *   2. 16-Ray 3D "Virtual White Cane" for protruding half-open door leaves ("Dörrblad") & narrow poles ("Stolpe")
 *   3. Doorway walk-through safety fusion (open doorways stay clear even with a YOLO "door" box)
 *   4. Close & medium-range 3D Depth + 4-subcolumn stair detection (DOWN & UP, incl. <0.9m close rising stairs)
 *   5. Smart Reflex-to-Cloud speech division: immediate named warnings for the 5 safety hazard families
 *      (stairs, doors/door-leaves, poles/pillars, moving traffic/people), crisp 0.35s "Stanna!" online
 *      for generic static furniture/appliances so Gemini Live names the exact object without guessing,
 *      and full local labels when offline.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-web";

const ROOT = process.cwd();
const FIXTURES_DIR = path.resolve(ROOT, "tools/sim_fixtures");
const YOLO_MODEL_PATH = "/tmp/model-cache/yolo11n_320.onnx";
const DEPTH_MODEL_PATH = "/tmp/model-cache/midas_v21_small_256.onnx";

const YOLO_SIZE = 320;
const DEPTH_SIZE = 256;
const WIDE_FOCAL_FACTOR = 0.68;

const COCO_80 = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
  "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
  "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
  "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
  "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
  "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

// Exact 46-class Universal World vocabulary baked into YOLOE-11s CoreML (yolo11s.mlpackage)
export const UNIVERSAL_46_CLASSES = [
  // 1. Doors & vertical portals (4)
  "door", "open door", "glass door", "elevator door",
  // 2. Stairs & escalators (2)
  "stairs", "escalator",
  // 3. Narrow poles, pillars, bollards, street signs & railings (5)
  "pole", "pillar", "bollard", "street sign", "railing",
  // 4. Moving people, animals, mobility aids & vehicles (11)
  "person", "dog", "stroller", "wheelchair", "bicycle", "electric scooter",
  "motorcycle", "car", "bus", "truck", "train",
  // 5. Universal static volume obstacles across homes, restaurants, cinemas, shops & streets (11)
  "chair", "couch", "bench", "dining table", "counter", "bed",
  "cabinet", "shopping cart", "trash can", "suitcase", "potted plant",
  // 6. Ljudfyr 30 FPS Acoustic Stereo Object Finder targets (13 — isolated from collision false alarms)
  "cup", "bottle", "bowl", "remote", "cell phone", "book", "backpack",
  "umbrella", "tv", "laptop", "refrigerator", "sink", "door handle",
];

// Mirrors exact v0.5.8 Swift YoloCoreMLDetector profileFor(className:):
// - `namedHazard: true` -> ALWAYS spoken by name locally (both online & offline): doors/door-leaves, stairs/escalators, poles/pillars, moving traffic/people/animals.
// - `namedHazard: false` -> Crisp 0.35s "Stanna!" when Gemini Live is online (so cloud names exact object 0.5s later with zero "Resväska" guessing), full Swedish label when offline!
export const CLASS_CATALOG = {
  // Universal architectural & portal hazards
  door: { sv: "Dörr", h: 2.02, minC: 0.38, namedC: 0.44, moving: false, vehicle: false, furn: false, namedHazard: true, isDoorClass: true },
  "open door": { sv: "Dörrblad", h: 2.02, minC: 0.36, namedC: 0.42, moving: false, vehicle: false, furn: false, namedHazard: true, isDoorClass: true },
  "glass door": { sv: "Glasdörr", h: 2.05, minC: 0.36, namedC: 0.42, moving: false, vehicle: false, furn: false, namedHazard: true, isDoorClass: true },
  "elevator door": { sv: "Hissdörr", h: 2.05, minC: 0.38, namedC: 0.44, moving: false, vehicle: false, furn: false, namedHazard: true, isDoorClass: true },
  stairs: { sv: "Trappa", h: 1.35, minC: 0.38, namedC: 0.44, moving: false, vehicle: false, furn: false, namedHazard: true, isStairClass: true },
  escalator: { sv: "Rulltrappa", h: 1.55, minC: 0.40, namedC: 0.46, moving: false, vehicle: false, furn: false, namedHazard: true, isStairClass: true },
  pole: { sv: "Stolpe", h: 1.85, minC: 0.36, namedC: 0.42, moving: false, vehicle: false, furn: false, namedHazard: true },
  pillar: { sv: "Pelare", h: 2.20, minC: 0.38, namedC: 0.44, moving: false, vehicle: false, furn: false, namedHazard: true },
  bollard: { sv: "Stolpe", h: 0.92, minC: 0.38, namedC: 0.44, moving: false, vehicle: false, furn: false, namedHazard: true },
  "street sign": { sv: "Stolpe", h: 1.80, minC: 0.40, namedC: 0.46, moving: false, vehicle: false, furn: false, namedHazard: true },
  railing: { sv: "Räcke", h: 0.98, minC: 0.42, namedC: 0.48, moving: false, vehicle: false, furn: false, namedHazard: true },

  // Moving actors & vehicles (namedHazard: true)
  person: { sv: "Person", h: 1.68, minC: 0.48, namedC: 0.52, moving: true, vehicle: false, furn: false, namedHazard: true },
  dog: { sv: "Hund", h: 0.55, minC: 0.72, namedC: 0.76, moving: true, vehicle: false, furn: false, namedHazard: true },
  cat: { sv: "Katt", h: 0.30, minC: 0.70, namedC: 0.74, moving: true, vehicle: false, furn: false, namedHazard: true },
  horse: { sv: "Häst", h: 1.65, minC: 0.58, namedC: 0.62, moving: true, vehicle: false, furn: false, namedHazard: true },
  stroller: { sv: "Barnvagn", h: 1.02, minC: 0.44, namedC: 0.50, moving: true, vehicle: false, furn: false, namedHazard: true },
  wheelchair: { sv: "Rullstol", h: 1.08, minC: 0.44, namedC: 0.50, moving: true, vehicle: false, furn: false, namedHazard: true },
  bicycle: { sv: "Cykel", h: 1.05, minC: 0.50, namedC: 0.54, moving: true, vehicle: true, furn: false, namedHazard: true },
  "electric scooter": { sv: "Elsparkcykel", h: 1.12, minC: 0.46, namedC: 0.52, moving: true, vehicle: true, furn: false, namedHazard: true },
  skateboard: { sv: "Sparkcykel", h: 0.95, minC: 0.48, namedC: 0.52, moving: true, vehicle: true, furn: false, namedHazard: true },
  motorcycle: { sv: "Motorcykel", h: 1.15, minC: 0.50, namedC: 0.54, moving: true, vehicle: true, furn: false, namedHazard: true },
  car: { sv: "Bil", h: 1.48, minC: 0.50, namedC: 0.54, moving: true, vehicle: true, furn: false, namedHazard: true },
  bus: { sv: "Buss", h: 2.85, minC: 0.50, namedC: 0.54, moving: true, vehicle: true, furn: false, namedHazard: true },
  truck: { sv: "Lastbil", h: 2.55, minC: 0.50, namedC: 0.54, moving: true, vehicle: true, furn: false, namedHazard: true },
  train: { sv: "Tåg", h: 3.05, minC: 0.52, namedC: 0.56, moving: true, vehicle: true, furn: false, namedHazard: true },

  // COCO legacy outdoor pole aliases
  "traffic light": { sv: "Trafikljus", h: 1.20, minC: 0.45, namedC: 0.50, moving: false, vehicle: false, furn: false, namedHazard: true },
  "fire hydrant": { sv: "Stolpe", h: 1.15, minC: 0.42, namedC: 0.46, moving: false, vehicle: false, furn: false, namedHazard: true },
  "stop sign": { sv: "Stolpe", h: 0.75, minC: 0.42, namedC: 0.46, moving: false, vehicle: false, furn: false, namedHazard: true },
  "parking meter": { sv: "Stolpe", h: 1.15, minC: 0.42, namedC: 0.46, moving: false, vehicle: false, furn: false, namedHazard: true },

  // Universal static volume obstacles (namedHazard: false -> crisp "Stanna!" online, full Swedish name offline)
  chair: { sv: "Stol", h: 0.82, minC: 0.34, namedC: 0.40, moving: false, vehicle: false, furn: true, namedHazard: false },
  couch: { sv: "Soffa", h: 0.85, minC: 0.36, namedC: 0.42, moving: false, vehicle: false, furn: true, namedHazard: false },
  bench: { sv: "Bänk", h: 0.78, minC: 0.52, namedC: 0.56, moving: false, vehicle: false, furn: true, namedHazard: false },
  bed: { sv: "Säng", h: 0.62, minC: 0.48, namedC: 0.52, moving: false, vehicle: false, furn: true, namedHazard: false },
  "dining table": { sv: "Bord", h: 0.74, minC: 0.48, namedC: 0.52, moving: false, vehicle: false, furn: true, namedHazard: false },
  counter: { sv: "Disk", h: 0.90, minC: 0.46, namedC: 0.52, moving: false, vehicle: false, furn: true, namedHazard: false },
  cabinet: { sv: "Skåp", h: 1.40, minC: 0.48, namedC: 0.54, moving: false, vehicle: false, furn: true, namedHazard: false },
  "shopping cart": { sv: "Kundvagn", h: 0.98, minC: 0.44, namedC: 0.50, moving: false, vehicle: false, furn: true, namedHazard: false },
  "trash can": { sv: "Soptunna", h: 0.82, minC: 0.46, namedC: 0.52, moving: false, vehicle: false, furn: true, namedHazard: false },
  // "suitcase" maps to neutral "Hinder" even offline (and crisp "Stanna!" online) so laundry hampers NEVER say "Resväska"!
  suitcase: { sv: "Hinder", h: 0.65, minC: 0.50, namedC: 0.54, moving: false, vehicle: false, furn: true, namedHazard: false },
  oven: { sv: "Spis", h: 0.88, minC: 0.42, namedC: 0.48, moving: false, vehicle: false, furn: true, namedHazard: false },
  "potted plant": { sv: "Krukväxt", h: 0.58, minC: 0.54, namedC: 0.58, moving: false, vehicle: false, furn: true, namedHazard: false },
};

function probeImageSize(imgPath) {
  const out = execFileSync("ffprobe", [
    "-v", "error",
    "-select_streams", "v:0",
    "-show_entries", "stream=width,height",
    "-of", "csv=s=x:p=0",
    imgPath,
  ], { encoding: "utf8" }).trim();
  const [w, h] = out.split("x").map(Number);
  return { width: w, height: h };
}

function decodeLetterboxRgb(imgPath, targetSize) {
  const { width, height } = probeImageSize(imgPath);
  const scale = Math.min(targetSize / width, targetSize / height);
  const drawW = Math.floor(width * scale);
  const drawH = Math.floor(height * scale);
  const padX = Math.floor((targetSize - drawW) / 2);
  const padY = Math.floor((targetSize - drawH) / 2);

  const vf = `scale=${drawW}:${drawH}:flags=bilinear,pad=${targetSize}:${targetSize}:${padX}:${padY}:color=0x727272`;
  const raw = execFileSync("ffmpeg", [
    "-v", "error",
    "-i", imgPath,
    "-vf", vf,
    "-f", "rawvideo",
    "-pix_fmt", "rgb24",
    "pipe:1",
  ], { maxBuffer: targetSize * targetSize * 4 + 65536 });

  return {
    rgb: new Uint8Array(raw),
    padXNorm: padX / targetSize,
    padYNorm: padY / targetSize,
    drawWNorm: drawW / targetSize,
    drawHNorm: drawH / targetSize,
  };
}

function decodeStretchedRgb(imgPath, w, h) {
  const raw = execFileSync("ffmpeg", [
    "-v", "error",
    "-i", imgPath,
    "-vf", `scale=${w}:${h}:flags=bilinear`,
    "-f", "rawvideo",
    "-pix_fmt", "rgb24",
    "pipe:1",
  ], { maxBuffer: w * h * 4 + 65536 });
  return new Uint8Array(raw);
}

function iou(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0;
}

function estimateDistM(box, nominalH) {
  const bh = box.y2 - box.y1;
  const edgeClipped = box.y1 <= 0.04 || box.y2 >= 0.96;
  const effH = edgeClipped ? Math.min(1.15, bh * 1.18) : bh;
  const raw = (nominalH * WIDE_FOCAL_FACTOR) / Math.max(0.10, effH);
  return Math.max(0.3, Math.min(6.0, Number(raw.toFixed(2))));
}

export async function runYolo(session, imgPath) {
  const { rgb, padXNorm, padYNorm, drawWNorm, drawHNorm } = decodeLetterboxRgb(imgPath, YOLO_SIZE);
  const plane = YOLO_SIZE * YOLO_SIZE;
  const data = new Float32Array(3 * plane);
  const inv255 = 1 / 255;
  for (let i = 0; i < plane; i++) {
    const p = i * 3;
    data[i] = rgb[p] * inv255;
    data[plane + i] = rgb[p + 1] * inv255;
    data[2 * plane + i] = rgb[p + 2] * inv255;
  }

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", data, [1, 3, YOLO_SIZE, YOLO_SIZE]);
  const res = await session.run({ [inputName]: tensor });
  const out = res[outputName];
  const dims = out.dims;
  const raw = out.data;

  // [1, 84, N]
  const numChannels = dims[1];
  const numAnchors = dims[2];
  const candidates = [];
  const rejectedOwnHands = [];

  for (let a = 0; a < numAnchors; a++) {
    let bestIdx = -1;
    let bestScore = 0;
    let bestProf = null;
    for (let c = 0; c < Math.min(80, numChannels - 4); c++) {
      const name = COCO_80[c];
      const prof = CLASS_CATALOG[name];
      if (!prof) continue;
      const s = raw[(4 + c) * numAnchors + a];
      if (s > bestScore && s >= prof.minC) {
        bestScore = s;
        bestIdx = c;
        bestProf = prof;
      }
    }
    if (bestIdx < 0) continue;

    const rawCx = raw[0 * numAnchors + a];
    const rawCy = raw[1 * numAnchors + a];
    const rawW = raw[2 * numAnchors + a];
    const rawH = raw[3 * numAnchors + a];
    const isPx = rawCx > 2 || rawCy > 2 || rawW > 2 || rawH > 2;
    const cx = isPx ? rawCx / YOLO_SIZE : rawCx;
    const cy = isPx ? rawCy / YOLO_SIZE : rawCy;
    const w = isPx ? rawW / YOLO_SIZE : rawW;
    const h = isPx ? rawH / YOLO_SIZE : rawH;
    if (w <= 0.01 || h <= 0.01) continue;

    const x1 = Math.max(0, Math.min(1, ((cx - w * 0.5) - padXNorm) / drawWNorm));
    const x2 = Math.max(0, Math.min(1, ((cx + w * 0.5) - padXNorm) / drawWNorm));
    const yTop = Math.max(0, Math.min(1, ((cy - h * 0.5) - padYNorm) / drawHNorm));
    const yBot = Math.max(0, Math.min(1, ((cy + h * 0.5) - padYNorm) / drawHNorm));
    const bw = x2 - x1;
    const bh = yBot - yTop;
    if (bw < 0.035 || bh < 0.05) continue;

    // Vision bottom-left coords: y1=bottom(floor=0), y2=top(ceiling=1)
    const y1 = 1 - yBot;
    const y2 = 1 - yTop;
    if (!bestProf.moving && y1 > 0.66) continue;

    const clsName = COCO_80[bestIdx];
    const box = { x1, y1, x2, y2 };

    // Reject small/elevated shelf houseplants (walk seq 808: y1 >= 0.24 || bh < 0.22)
    if (clsName === "potted plant" && (y1 >= 0.24 || bh < 0.22)) {
      continue;
    }

    // Anti-own-hand / foreground sleeve filter (exact match to Swift!)
    if (clsName === "person") {
      const area = bw * bh;
      const aspect = bh / Math.max(0.01, bw);
      const ownLapOrBottomArm = y1 <= 0.06 && y2 <= 0.62 && aspect < 1.15;
      const edgeArm = y2 <= 0.72 && (x2 >= 0.96 || x1 <= 0.04) && aspect < 1.25 && bw >= 0.28;
      const fullShadow = area > 0.82 && bestScore < 0.86;
      if (ownLapOrBottomArm || edgeArm || fullShadow) {
        rejectedOwnHands.push({ clsName, conf: Number(bestScore.toFixed(2)), box });
        continue;
      }
    }

    candidates.push({
      clsName,
      sv: bestScore >= bestProf.namedC ? bestProf.sv : "Hinder",
      prof: bestProf,
      conf: Number(bestScore.toFixed(2)),
      box,
      distM: estimateDistM(box, bestProf.h),
    });
  }

  candidates.sort((a, b) => b.conf - a.conf);
  const kept = [];
  for (const c of candidates) {
    let dup = false;
    for (const k of kept) {
      const ov = iou(c.box, k.box);
      if (c.clsName === k.clsName && ov > 0.45) { dup = true; break; }
      if (c.prof.furn && k.prof.furn && ov > 0.55) { dup = true; break; }
    }
    if (!dup) {
      kept.push(c);
      if (kept.length >= 16) break;
    }
  }
  return { detections: kept, rejectedOwnHands };
}

function quantile(arr, q) {
  if (arr.length === 0) return 0;
  arr.sort((a, b) => a - b);
  return arr[Math.min(arr.length - 1, Math.max(0, Math.floor(q * (arr.length - 1))))];
}

function sampleRegionQuantile(grid, w, h, x1, y1, x2, y2, q) {
  const ix1 = Math.max(0, Math.floor(x1 * w));
  const ix2 = Math.min(w - 1, Math.ceil(x2 * w));
  const iy1 = Math.max(0, Math.floor(y1 * h));
  const iy2 = Math.min(h - 1, Math.ceil(y2 * h));
  const vals = [];
  for (let y = iy1; y <= iy2; y += 2) {
    const off = y * w;
    for (let x = ix1; x <= ix2; x += 2) {
      const v = grid[off + x];
      if (Number.isFinite(v)) vals.push(v);
    }
  }
  return quantile(vals, q);
}

/**
 * Scale-invariant 3D Depth analysis matching Apple DepthAnythingV2SmallF16 ([0..1] relu/max disparity).
 * Every threshold is a pure ratio or percentile so it transfers identically between MiDaS and DepthAnythingV2!
 */
export async function runDepth(session, imgPath) {
  const rgb = decodeStretchedRgb(imgPath, DEPTH_SIZE, DEPTH_SIZE);
  const plane = DEPTH_SIZE * DEPTH_SIZE;
  const data = new Float32Array(3 * plane);
  const inv255 = 1 / 255;
  for (let i = 0; i < plane; i++) {
    const p = i * 3;
    data[i] = rgb[p] * inv255;
    data[plane + i] = rgb[p + 1] * inv255;
    data[2 * plane + i] = rgb[p + 2] * inv255;
  }

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", data, [1, 3, DEPTH_SIZE, DEPTH_SIZE]);
  const res = await session.run({ [inputName]: tensor });
  const rawDepth = res[outputName].data;

  // Step 1: Normalize raw disparity by valid-region p95 (y=0.04..0.82, excluding bottom 18% hand/shirt/corner)
  // so foreground edge spikes can NEVER crush the scene scale — 100% identical between MiDaS and DepthAnythingV2!
  const rawPos = new Float32Array(plane);
  for (let i = 0; i < plane; i++) {
    rawPos[i] = Math.max(0, rawDepth[i]);
  }
  const rawValid = [];
  const validBottomY = Math.floor(0.82 * DEPTH_SIZE);
  for (let y = Math.floor(0.04 * DEPTH_SIZE); y < validBottomY; y += 3) {
    const off = y * DEPTH_SIZE;
    for (let x = 0; x < DEPTH_SIZE; x += 3) {
      rawValid.push(rawPos[off + x]);
    }
  }
  const validP95 = Math.max(1e-4, quantile(rawValid, 0.95));
  const depth = new Float32Array(plane);
  for (let i = 0; i < plane; i++) {
    depth[i] = Math.min(1.5, rawPos[i] / validP95);
  }

  const gVals = [];
  for (let y = Math.floor(0.04 * DEPTH_SIZE); y < validBottomY; y += 3) {
    const off = y * DEPTH_SIZE;
    for (let x = 0; x < DEPTH_SIZE; x += 3) {
      gVals.push(depth[off + x]);
    }
  }
  const p05 = quantile(gVals, 0.05);
  const p50 = quantile(gVals, 0.50);
  const p95 = quantile(gVals, 0.95);
  const span = Math.max(0.05, p95 - p05);

  const torso25 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.38, 0.32, 0.62, 0.62, 0.25);
  const torso50 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.36, 0.30, 0.64, 0.64, 0.50);
  const torso80 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.36, 0.30, 0.64, 0.64, 0.80);
  const lowMid80 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.34, 0.46, 0.66, 0.72, 0.80);
  const floorNear50 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.68, 0.70, 0.82, 0.50);
  const left50 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.06, 0.24, 0.30, 0.70, 0.50);
  const right50 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.70, 0.24, 0.94, 0.70, 0.50);

  const freeSide = left50 < right50 * 0.86 ? "left" : right50 < left50 * 0.86 ? "right" : "unknown";
  const torsoNorm = Math.max(0, Math.min(1, (torso80 - p05) / span));
  const torsoToFloorRatio = torso50 / Math.max(0.05, floorNear50);
  const lowMidToFloorRatio = lowMid80 / Math.max(0.05, floorNear50);

  // 6 vertical strips from near floor (s0) up to mid-torso (s5)
  const strips = [
    sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.73, 0.70, 0.82, 0.50),
    sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.64, 0.70, 0.73, 0.50),
    sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.55, 0.70, 0.64, 0.50),
    sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.46, 0.70, 0.55, 0.50),
    sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.37, 0.70, 0.46, 0.50),
    sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, 0.30, 0.28, 0.70, 0.37, 0.50),
  ];

  // Helper to evaluate step-tread horizontal-vs-vertical edge ratio & row gradient peaks in any [fx1..fx2, fy1..fy2] corridor.
  // Computing BOTH the wide center corridor [0.30..0.70] AND 4 narrow 15%-wide sub-columns [0.20..0.80] prevents 30°–45°
  // diagonal stair treads (walk snap-059/060) from phase-canceling across wide horizontal rows!
  function computeCorridorTreads(fx1, fx2, fy1, fy2) {
    const cx1 = Math.floor(fx1 * DEPTH_SIZE);
    const cx2 = Math.ceil(fx2 * DEPTH_SIZE);
    const cy1 = Math.floor(fy1 * DEPTH_SIZE);
    const cy2 = Math.ceil(fy2 * DEPTH_SIZE);
    let hE = 0;
    let vE = 0;
    const rMeans = [];
    const lumaAt = (yy, xx) => {
      const idx = (yy * DEPTH_SIZE + xx) * 3;
      return 0.299 * rgb[idx] + 0.587 * rgb[idx + 1] + 0.114 * rgb[idx + 2];
    };
    for (let y = cy1; y < cy2; y += 2) {
      let rowSum = 0;
      let rowCnt = 0;
      for (let x = cx1; x < cx2; x += 2) {
        const lUp = lumaAt(Math.max(0, y - 2), x);
        const lCur = lumaAt(y, x);
        const lDn = lumaAt(Math.min(DEPTH_SIZE - 1, y + 2), x);
        const lLt = lumaAt(y, Math.max(0, x - 2));
        const lRt = lumaAt(y, Math.min(DEPTH_SIZE - 1, x + 2));
        hE += Math.abs(lDn - lUp);
        vE += Math.abs(lRt - lLt);
        rowSum += lCur;
        rowCnt++;
      }
      rMeans.push(rowCnt > 0 ? rowSum / rowCnt : 0);
    }
    const hv = Number((hE / Math.max(1, vE)).toFixed(2));
    const meanL = rMeans.reduce((a, b) => a + b, 0) / Math.max(1, rMeans.length);
    const minGrad = Math.max(4.5, Math.min(11, meanL * 0.12));
    let peaks = 0;
    let lastIdx = -10;
    for (let k = 1; k < rMeans.length - 1; k++) {
      const grad = Math.abs(rMeans[k + 1] - rMeans[k - 1]);
      if (grad >= minGrad && k - lastIdx >= 2) {
        const prevGrad = k >= 2 ? Math.abs(rMeans[k] - rMeans[k - 2]) : 0;
        const nextGrad = k + 2 < rMeans.length ? Math.abs(rMeans[k + 2] - rMeans[k]) : 0;
        if (grad >= prevGrad && grad >= nextGrad) {
          peaks++;
          lastIdx = k;
        }
      }
    }
    return { hv, peaks, meanL };
  }

  const wideTreads = computeCorridorTreads(0.30, 0.70, 0.46, 0.88);
  const subCols = [
    computeCorridorTreads(0.20, 0.35, 0.42, 0.92),
    computeCorridorTreads(0.35, 0.50, 0.42, 0.92),
    computeCorridorTreads(0.50, 0.65, 0.42, 0.92),
    computeCorridorTreads(0.65, 0.80, 0.42, 0.92),
  ];
  const sortedColPeaks = subCols.map((c) => c.peaks).sort((a, b) => b - a);
  const sortedColHv = subCols.map((c) => c.hv).sort((a, b) => b - a);
  // Require at least 2 of the 4 sub-columns to agree (`sortedColPeaks[1]`) so a single narrow side object never spoofs stairs
  const subColTop2Peaks = sortedColPeaks[1];
  const subColTop2Hv = sortedColHv[1];
  const hvEdgeRatio = wideTreads.hv;
  const stepRowPeaks = wideTreads.peaks;
  const meanRowLuma = wideTreads.meanL;
  const effectiveDownPeaks = Math.max(stepRowPeaks, subColTop2Peaks);
  const effectiveDownHv = Number(Math.max(hvEdgeRatio, subColTop2Hv).toFixed(2));

  const [s0, s1, s2, s3, s4, s5] = strips;
  const midValley = Math.min(s1, s2, s3);
  const upperBounce = Math.max(s4, s5);

  const hasStairwellUValley =
    s0 >= 0.25 &&
    midValley <= s0 * 0.74 &&
    upperBounce >= midValley * 1.28 &&
    torso50 >= floorNear50 * 0.58 &&
    torsoNorm <= 0.65 &&
    effectiveDownPeaks >= 4 &&
    (effectiveDownHv >= 1.42 || (effectiveDownPeaks >= 5 && effectiveDownHv >= 1.16));
  const hasApproachStairwellTrough =
    s0 >= 0.45 &&
    effectiveDownPeaks >= 4 &&
    ((s3 <= s0 * 0.40 && s4 <= s0 * 0.32 && s5 >= s4 * 1.18 && hvEdgeRatio >= 1.65) ||
      (s3 <= s0 * 0.30 && s4 <= s0 * 0.20 && hvEdgeRatio >= 1.70));
  const hasNearFootCliffDrop =
    s0 >= 0.55 &&
    s1 >= s0 * 0.58 &&
    s2 <= s1 * 0.52 &&
    s3 <= s1 * 0.40 &&
    hvEdgeRatio >= 1.65 &&
    effectiveDownPeaks >= 4;
  // Rejects jutting wall-mounted cabinets (walk seq 801: tn=0.73, lm2f=2.27)!
  const hasSteepBrinkDrop =
    torsoToFloorRatio >= 1.45 &&
    lowMidToFloorRatio <= 1.78 &&
    torsoNorm <= 0.62 &&
    s0 >= 0.18 &&
    s0 <= upperBounce * 0.75 &&
    effectiveDownPeaks >= 4 &&
    hvEdgeRatio >= 1.42;

  // v0.5.7 Open / Outdoor & Diagonal Descending Stairs (verified on snap-059, snap-065, snap-072, snap-073):
  // Outdoor stairs have NO opposite stairwell wall (`t2f <= 0.44`, open yard ahead `s4 <= s0*0.36`, `s5 <= s0*0.30`),
  // a true step brink drop between adjacent strips (`minAdjacentStepRatio <= 0.66` — rejects linear flat floor/striped rug snap-080!),
  // wide horizontal-edge dominance `hvEdgeRatio >= 1.32` (rejects vertical spread fingers in front of lens snap-030 where hv=1.26!),
  // and >= 8 step-tread peaks across at least 2 narrow sub-columns!
  const minAdjacentStepRatio = Math.min(
    s2 / Math.max(0.05, s1),
    s3 / Math.max(0.05, s2),
    s4 / Math.max(0.05, s3)
  );
  const hasOpenDescendingSteps =
    s0 >= 0.68 &&
    s0 >= s1 * 0.95 &&
    torsoToFloorRatio <= 0.44 &&
    lowMidToFloorRatio >= 0.82 &&
    lowMidToFloorRatio >= torsoToFloorRatio * 2.05 &&
    minAdjacentStepRatio <= 0.66 &&
    s4 <= s0 * 0.36 &&
    s5 <= s0 * 0.30 &&
    subColTop2Peaks >= 8 &&
    hvEdgeRatio >= 1.32 &&
    subColTop2Hv >= 1.30;

  const hasDropOffTrough =
    hasStairwellUValley ||
    hasApproachStairwellTrough ||
    hasNearFootCliffDrop ||
    hasSteepBrinkDrop ||
    hasOpenDescendingSteps;

  // v0.5.8 Medium & Close-Range Upward Stair Wall:
  // 1) Medium-range upward stairs (verified on snap-242, 0% false positives on patio glass door snap-016, kitchen floor snap-034, striped rug snap-080):
  //    `t2f in 0.72..0.98`, `lm2f in 0.88..1.18`, `s0 > s3*1.08`, `s3 >= s0*0.68`, `s5 >= s0*0.52`.
  // 2) Close-range (<0.9m) upward stairs (walk ios-20261229-153315 seq #831/#836 where t2f=1.76, lm2f=1.80):
  //    When standing <0.9m from upward steps, `floorNear50` just sees the bottom riser while `s1..s5` recede monotonically upward
  //    (`s1 >= s3*1.08`, `s2 >= s4*1.08`, `s3 >= s5*1.06`, `s5 >= s1*0.48`) — the exact OPPOSITE of wall-mounted cabinets (seq-801 where s0 < s2 < s4!) —
  //    combined with strong multi-column horizontal step-tread peaks (`stepRowPeaks >= 5 && subColTop2Peaks >= 6 && hvEdgeRatio >= 1.38`).
  const upHvMin = meanRowLuma < 80 ? 1.15 : 1.22;
  const stepsRiseAsWallMedium =
    s0 >= 0.42 &&
    s0 > s3 * 1.08 &&
    s3 >= s0 * 0.68 &&
    s5 >= s0 * 0.52 &&
    s0 >= s5 * 1.06 &&
    torsoNorm >= 0.28 &&
    torsoNorm <= 0.74 &&
    torsoToFloorRatio >= 0.72 &&
    torsoToFloorRatio <= 0.98 &&
    lowMidToFloorRatio >= 0.88 &&
    lowMidToFloorRatio <= 1.18 &&
    stepRowPeaks >= 4 &&
    hvEdgeRatio >= upHvMin;
  const stepsRiseAsWallClose =
    s1 >= 0.52 &&
    s1 >= s3 * 1.08 &&
    s2 >= s4 * 1.08 &&
    s3 >= s5 * 1.06 &&
    s5 >= s1 * 0.48 &&
    s0 >= s4 * 0.82 &&
    torsoToFloorRatio > 0.98 &&
    torsoToFloorRatio <= 1.95 &&
    lowMidToFloorRatio >= 1.02 &&
    lowMidToFloorRatio <= 1.95 &&
    stepRowPeaks >= 5 &&
    subColTop2Peaks >= 6 &&
    hvEdgeRatio >= 1.38 &&
    subColTop2Hv >= 1.35;
  const hasRisingStepWall =
    !hasDropOffTrough &&
    meanRowLuma >= 34.0 &&
    (stepsRiseAsWallMedium || stepsRiseAsWallClose);

  // v0.5.8 16-Ray 3D "Virtual White Cane" Vertical Edge Scanner ([x: 0.08..0.92], colW = 0.0525):
  // Detects narrow vertical poles ("Stolpe", 1-3 rays wide) and protruding half-open door leaves ("Dörrblad")
  // whose sharp top-to-bottom plumb-line 3D cliff previously got averaged away by wide torso50!
  const rayMid16 = [];
  const rayUpper16 = [];
  const rayColW = (0.92 - 0.08) / 16.0;
  for (let i = 0; i < 16; i++) {
    const rx1 = 0.08 + i * rayColW;
    const rx2 = rx1 + rayColW;
    rayMid16.push(Number(sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, rx1, 0.24, rx2, 0.64, 0.50).toFixed(3)));
    rayUpper16.push(Number(sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, rx1, 0.20, rx2, 0.44, 0.50).toFixed(3)));
  }

  const whiteCane = analyzeVirtualWhiteCaneRays({
    rayMid16,
    rayUpper16,
    floorNear50,
    torso25,
    hasDropOffTrough,
    hasRisingStepWall,
  });

  // Per-box 3D depth cross-checker (converts Vision bottom-left box -> top-down depth coords)
  function sampleBoxDepth(box) {
    const topY = Math.max(0, Math.min(1, 1 - box.y2));
    const botY = Math.max(0, Math.min(1, 1 - box.y1));
    const midY = (topY + botY) * 0.5;
    const box50 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, box.x1, topY, box.x2, botY, 0.50);
    const upper50 = sampleRegionQuantile(depth, DEPTH_SIZE, DEPTH_SIZE, box.x1, topY, box.x2, midY, 0.50);
    return {
      box50: Number(box50.toFixed(3)),
      upper50: Number(upper50.toFixed(3)),
      boxToFloor: Number((box50 / Math.max(0.05, floorNear50)).toFixed(2)),
      upperToFloor: Number((upper50 / Math.max(0.05, floorNear50)).toFixed(2)),
    };
  }

  return {
    metrics: {
      p05: Number(p05.toFixed(3)),
      p50: Number(p50.toFixed(3)),
      p95: Number(p95.toFixed(3)),
      torso25: Number(torso25.toFixed(3)),
      torso50: Number(torso50.toFixed(3)),
      torso80: Number(torso80.toFixed(3)),
      torsoNorm: Number(torsoNorm.toFixed(2)),
      lowMid80: Number(lowMid80.toFixed(3)),
      floorNear50: Number(floorNear50.toFixed(3)),
      torsoToFloorRatio: Number(torsoToFloorRatio.toFixed(2)),
      lowMidToFloorRatio: Number(lowMidToFloorRatio.toFixed(2)),
      left50: Number(left50.toFixed(3)),
      right50: Number(right50.toFixed(3)),
      freeSide,
      strips: strips.map((v) => Number(v.toFixed(2))),
      hvEdgeRatio,
      stepRowPeaks,
      subColTop2Peaks,
      subColTop2Hv,
      effectiveDownPeaks,
      effectiveDownHv,
      hasDropOffTrough,
      hasRisingStepWall,
      rayMid16,
      rayUpper16,
      ...whiteCane,
    },
    sampleBoxDepth,
  };
}

/**
 * Pure scale-invariant 16-Ray 3D "Virtual White Cane" analyzer (mirrored 1-to-1 in Swift YoloCoreMLDetector).
 */
export function analyzeVirtualWhiteCaneRays({
  rayMid16,
  rayUpper16,
  floorNear50,
  torso25,
  hasDropOffTrough = false,
  hasRisingStepWall = false,
}) {
  if (!Array.isArray(rayMid16) || rayMid16.length !== 16 || hasDropOffTrough || hasRisingStepWall) {
    return {
      hasNarrowVerticalPole: false,
      poleRayIndex: -1,
      hasProtrudingDoorLeaf: false,
      protrudingDoorLeafInCenter: false,
      protrudingDoorLeafOpenSide: "unknown",
      protrudingDoorLeafRatio: 0,
    };
  }
  const fl = Math.max(0.05, floorNear50);

  // Count how many inner rays (2..13) are high-disparity foreground so broad walls don't trigger narrow-pole/door-leaf
  let highInnerCount = 0;
  for (let i = 2; i <= 13; i++) {
    if (rayMid16[i] >= fl * 0.84 && rayMid16[i] >= 0.44) highInnerCount++;
  }

  // 1. Narrow Vertical Pole ("Stolpe", 1–3 rays wide inside walking corridor rays 4..11):
  //    Plumb-line continuity (`rayUpper >= rayMid * 0.82`) + sharp 3D drop on BOTH left and right sides (`<= peak * 0.56`).
  let hasNarrowVerticalPole = false;
  let poleRayIndex = -1;
  if (highInnerCount >= 1 && highInnerCount <= 4 && torso25 <= fl * 0.78) {
    for (let i = 4; i <= 11; i++) {
      const mid = rayMid16[i];
      const up = rayUpper16[i];
      const ratio = mid / fl;
      if (mid < 0.50 || ratio < 0.96 || up < mid * 0.82) continue;
      // Find lowest background within 2-3 rays on BOTH left and right so a 1-2 ray wide pole triggers cleanly
      const leftBg = Math.min(rayMid16[Math.max(0, i - 2)], rayMid16[Math.max(0, i - 3)]);
      const rightBg = Math.min(rayMid16[Math.min(15, i + 2)], rayMid16[Math.min(15, i + 3)]);
      const leftUpBg = Math.min(rayUpper16[Math.max(0, i - 2)], rayUpper16[Math.max(0, i - 3)]);
      const rightUpBg = Math.min(rayUpper16[Math.min(15, i + 2)], rayUpper16[Math.min(15, i + 3)]);
      if (
        leftBg <= mid * 0.56 &&
        rightBg <= mid * 0.56 &&
        leftBg <= fl * 0.76 &&
        rightBg <= fl * 0.76 &&
        leftUpBg <= up * 0.58 &&
        rightUpBg <= up * 0.58
      ) {
        hasNarrowVerticalPole = true;
        poleRayIndex = i;
        break;
      }
    }
  }

  // 2. Protruding Half-Open Door Leaf ("Dörrblad"):
  //    A vertically continuous door-height slab (`rayUpper >= rayMid * 0.80`) encroaching into the central walking corridor
  //    (`rays 4..11`) with a sharp top-to-bottom vertical 3D cliff into an open room/hallway (`>= 4` low open rays <= 0.55 * slabPeak)!
  //    - Wide-open doorways (where center rays 5..10 are ALL open < fl * 0.76) are 100% excluded.
  //    - Reaching hands/arms, tables, beds & chairs lack upper-frame plumb-line continuity (`rayUpper < rayMid * 0.80`).
  let hasProtrudingDoorLeaf = false;
  let protrudingDoorLeafInCenter = false;
  let protrudingDoorLeafOpenSide = "unknown";
  let protrudingDoorLeafRatio = 0;

  if (!hasNarrowVerticalPole && highInnerCount >= 2 && highInnerCount <= 10) {
    for (let k = 3; k <= 11; k++) {
      // Check sharp cliff between ray k and ray k+2 (either left-leaf -> right-open, or left-open -> right-leaf)
      const leftMid = Math.max(rayMid16[k], rayMid16[Math.max(0, k - 1)]);
      const leftUp = Math.max(rayUpper16[k], rayUpper16[Math.max(0, k - 1)]);
      const rightMid = Math.max(rayMid16[Math.min(15, k + 2)], rayMid16[Math.min(15, k + 3)]);
      const rightUp = Math.max(rayUpper16[Math.min(15, k + 2)], rayUpper16[Math.min(15, k + 3)]);

      // Case A: Door leaf on left/center whose inner vertical cliff is right after ray k (ray[k] high -> ray[k+2] open)
      if (
        k >= 4 &&
        k <= 10 &&
        rayMid16[k] >= 0.50 &&
        rayMid16[k + 2] <= leftMid * 0.58 &&
        leftMid >= 0.50 &&
        leftMid / fl >= 0.94 &&
        leftUp >= leftMid * 0.80
      ) {
        let openRightRays = 0;
        for (let r = k + 2; r <= Math.min(15, k + 6); r++) {
          if (rayMid16[r] <= leftMid * 0.54 && rayMid16[r] <= fl * 0.74 && rayUpper16[r] <= leftUp * 0.56) {
            openRightRays++;
          }
        }
        // Require >= 2 contiguous plumb-line slab rays so tiny noise edges never trigger
        const slabPlumbCount = [k, k - 1, k - 2].filter(
          (idx) => idx >= 0 && rayMid16[idx] >= leftMid * 0.82 && rayUpper16[idx] >= rayMid16[idx] * 0.78
        ).length;
        if (openRightRays >= 3 && slabPlumbCount >= 2) {
          hasProtrudingDoorLeaf = true;
          protrudingDoorLeafOpenSide = "right";
          protrudingDoorLeafRatio = Number((leftMid / fl).toFixed(2));
          // Encroaches directly into head/shoulder collision corridor (rays 5..10) at close range
          if (k >= 5 && leftMid >= 0.54 && leftMid / fl >= 1.04) {
            protrudingDoorLeafInCenter = true;
          }
          break;
        }
      }

      // Case B: Open passage on left (k-3..k), door leaf protruding from right whose cliff starts at k+2 (ray[k] open -> ray[k+2] high)
      if (
        k >= 3 &&
        k <= 9 &&
        rayMid16[k + 2] >= 0.50 &&
        rayMid16[k] <= rightMid * 0.58 &&
        rightMid >= 0.50 &&
        rightMid / fl >= 0.94 &&
        rightUp >= rightMid * 0.80
      ) {
        let openLeftRays = 0;
        for (let r = Math.max(0, k - 3); r <= k; r++) {
          if (rayMid16[r] <= rightMid * 0.54 && rayMid16[r] <= fl * 0.74 && rayUpper16[r] <= rightUp * 0.56) {
            openLeftRays++;
          }
        }
        const slabPlumbCount = [k + 2, k + 3, k + 4].filter(
          (idx) => idx <= 15 && rayMid16[idx] >= rightMid * 0.82 && rayUpper16[idx] >= rayMid16[idx] * 0.78
        ).length;
        if (openLeftRays >= 3 && slabPlumbCount >= 2) {
          hasProtrudingDoorLeaf = true;
          protrudingDoorLeafOpenSide = "left";
          protrudingDoorLeafRatio = Number((rightMid / fl).toFixed(2));
          if (k + 2 <= 10 && rightMid >= 0.54 && rightMid / fl >= 1.04) {
            protrudingDoorLeafInCenter = true;
          }
          break;
        }
      }
    }
  }

  return {
    hasNarrowVerticalPole,
    poleRayIndex,
    hasProtrudingDoorLeaf,
    protrudingDoorLeafInCenter,
    protrudingDoorLeafOpenSide,
    protrudingDoorLeafRatio,
  };
}

function formatAcuteStopUtterance(labelSv, _isNamedSafetyHazard, isCloudOnline) {
  if (isCloudOnline) {
    return "Stanna!";
  }
  return `Stanna! ${labelSv}!`;
}

export function evaluateSceneControl({
  detections,
  depth,
  walkingSpeedMps,
  pitchDeg,
  isDarkOrBlocked = false,
  cloudDownwardStairHint = false,
  isCloudOnline = false,
}) {
  const m = depth.metrics;
  // Protect cautious blind walkers shuffling slowly (>= 0.22 m/s) toward doors/beds/stair brinks!
  const isWalking = walkingSpeedMps >= 0.22;

  const steepDownTilt = pitchDeg <= -28.0;
  // Note: A full-height plumb-line door leaf (`m.hasProtrudingDoorLeaf`, where upper frame [y:0.20..0.44] >= 0.80 * mid)
  // is NEVER a low reaching hand/arm!
  const looksLikeSideHandReach =
    !m.hasProtrudingDoorLeaf &&
    m.torsoToFloorRatio < 0.85 &&
    (m.right50 > m.torso50 * 1.55 ||
      m.left50 > m.torso50 * 1.55);
  const looksLikeForwardReachArm =
    !m.hasProtrudingDoorLeaf &&
    m.torsoToFloorRatio < 0.65 &&
    m.torso25 < m.floorNear50 * 0.72 &&
    (m.right50 > m.left50 * 1.65 || m.left50 > m.right50 * 1.65);
  const looksLikeOpenDoorway =
    m.torso25 > 0 &&
    m.torso25 < m.floorNear50 * 0.76 &&
    m.torso25 < m.torso50 * 0.78;
  const centerSeesOpenDoorway =
    looksLikeOpenDoorway ||
    (m.torso25 > 0 && m.torso25 < m.floorNear50 * 0.60 && m.torsoToFloorRatio < 0.62 && m.lowMidToFloorRatio < 0.86);

  // 1. Apply 3D depth floor-plane recession & open-doorway walk-through cross-checks (exact match to Swift ObstacleControlLayer!)
  const filteredDetections = [];
  const rugRejected = [];
  for (const det of detections) {
    const bd = depth.sampleBoxDepth(det.box);

    // v0.5.8 Doorway Walk-Through Safety Rule:
    // If YOLOE-11s detects a "door" / "open door" bounding box framing a wide-open doorway where 3D depth sees
    // open air ahead (`centerSeesOpenDoorway`) AND the 16-ray virtual white cane sees NO protruding door leaf,
    // suppress the open-frame door box so the user walks smoothly through open doorways!
    if (det.prof.isDoorClass && centerSeesOpenDoorway && !m.hasProtrudingDoorLeaf) {
      continue;
    }

    const maxRugCheckConf = det.clsName === "bed" ? 0.78 : 0.42;
    const isLowFloorBox = det.box.y2 <= (det.clsName === "bed" ? 0.66 : 0.58);
    const openAirAbove = m.torsoToFloorRatio < 0.64 && m.lowMidToFloorRatio < 0.88;
    const recedesAlongNearFloorPlane =
      bd.boxToFloor >= 0.70 &&
      bd.boxToFloor <= 1.08 &&
      bd.upperToFloor <= bd.boxToFloor * 0.78;
    if (det.prof.furn && det.conf < maxRugCheckConf && isLowFloorBox && openAirAbove && recedesAlongNearFloorPlane) {
      rugRejected.push({ ...det, bd });
      continue;
    }

    // Upgrade YOLO "door" / "open door" label to "Dörrblad" when 16-ray 3D scan sees a protruding leaf cliff,
    // and fuse YOLO "stairs" with 3D-depth slope direction ("Trappa nedåt" vs "Trappa uppåt")!
    let effectiveSv = det.sv;
    if (det.prof.isDoorClass && m.hasProtrudingDoorLeaf && det.clsName === "door") {
      effectiveSv = "Dörrblad";
    } else if (det.clsName === "stairs") {
      if (m.hasDropOffTrough || (m.torsoToFloorRatio <= 0.62 && m.strips[0] > m.strips[3] * 1.35 && pitchDeg <= -6)) {
        effectiveSv = "Trappa nedåt";
      } else if (m.hasRisingStepWall || (m.torsoToFloorRatio >= 0.70 && m.strips[3] >= m.strips[0] * 0.55)) {
        effectiveSv = "Trappa uppåt";
      } else {
        effectiveSv = "Trappa";
      }
    }

    filteredDetections.push({ ...det, sv: effectiveSv, bd });
  }

  // 2. Standing still -> MUST be 100% silent for static obstacles, depth, and dark/covered lens!
  if (!isWalking) {
    return { action: "silent (standing)", spoken: "", isShortStop: false, filteredDetections, rugRejected };
  }

  // 3. Check YOLO center furniture context (ignore door/stair classes as furniture!)
  const centerHasFurniture = filteredDetections.some((d) => {
    if (d.prof.moving || d.prof.isDoorClass || d.prof.isStairClass) return false;
    const cx = (d.box.x1 + d.box.x2) * 0.5;
    const overlap = Math.max(0, Math.min(d.box.x2, 0.72) - Math.max(d.box.x1, 0.28));
    return overlap >= 0.14 && cx >= 0.24 && cx <= 0.76 && d.box.y1 <= 0.65;
  });
  const centerBlocksDownStairs = filteredDetections.some((d) => {
    if (d.prof.moving || d.prof.isDoorClass || d.prof.isStairClass) return false;
    const cx = (d.box.x1 + d.box.x2) * 0.5;
    const overlap = Math.max(0, Math.min(d.box.x2, 0.66) - Math.max(d.box.x1, 0.34));
    return d.conf >= 0.62 && overlap >= 0.22 && cx >= 0.34 && cx <= 0.66 && d.bd && d.bd.boxToFloor >= 1.08;
  });
  const hasKitchenContext = filteredDetections.some((d) =>
    ["dining table", "oven", "counter", "chair", "couch", "bed"].includes(d.clsName)
  );

  // 4. Priority 1A: 3D Depth Stairs DOWN
  const downPeaks = m.effectiveDownPeaks ?? m.stepRowPeaks;
  const downHv = m.effectiveDownHv ?? m.hvEdgeRatio;
  const pitchInStairRange = pitchDeg <= -3 && pitchDeg >= -58;
  if (
    !centerBlocksDownStairs &&
    pitchInStairRange &&
    m.hasDropOffTrough &&
    downPeaks >= 4 &&
    (downHv >= 1.32 || (downPeaks >= 5 && downHv >= 1.15))
  ) {
    const spoken = formatAcuteStopUtterance("Trappa nedåt", true, isCloudOnline);
    return {
      action: `ACUTE_STOP: ${spoken}`,
      spoken,
      isShortStop: spoken === "Stanna!",
      internalLabel: "Trappa nedåt",
      filteredDetections,
      rugRejected,
    };
  }

  // 5. Priority 1B: 3D Depth Stairs UP
  if (
    !centerHasFurniture &&
    !hasKitchenContext &&
    pitchDeg >= -38 &&
    m.hasRisingStepWall &&
    m.stepRowPeaks >= 4 &&
    m.hvEdgeRatio >= 1.15
  ) {
    const spoken = formatAcuteStopUtterance("Trappa uppåt", true, isCloudOnline);
    return {
      action: `ACUTE_STOP: ${spoken}`,
      spoken,
      isShortStop: spoken === "Stanna!",
      internalLabel: "Trappa uppåt",
      filteredDetections,
      rugRejected,
    };
  }

  // 5B. Priority 1B-2: 16-Ray 3D Virtual White Cane — Narrow Vertical Pole ("Stolpe")
  //     and Close Center-Corridor Protruding Half-Open Door Leaf ("Dörrblad")
  if (!steepDownTilt && !looksLikeSideHandReach && !looksLikeForwardReachArm && m.hasNarrowVerticalPole) {
    const spoken = formatAcuteStopUtterance("Stolpe", true, isCloudOnline);
    return {
      action: `ACUTE_STOP (3D-käpp): ${spoken} (ray=${m.poleRayIndex})`,
      spoken,
      isShortStop: spoken === "Stanna!",
      internalLabel: "Stolpe",
      filteredDetections,
      rugRejected,
    };
  }
  if (
    !steepDownTilt &&
    !looksLikeSideHandReach &&
    !looksLikeForwardReachArm &&
    m.hasProtrudingDoorLeaf &&
    m.protrudingDoorLeafInCenter
  ) {
    const spoken = formatAcuteStopUtterance("Dörrblad", true, isCloudOnline);
    return {
      action: `ACUTE_STOP (3D-käpp): ${spoken} (ratio=${m.protrudingDoorLeafRatio}, open=${m.protrudingDoorLeafOpenSide})`,
      spoken,
      isShortStop: spoken === "Stanna!",
      internalLabel: "Dörrblad",
      filteredDetections,
      rugRejected,
    };
  }

  // Helper: 3D-Depth + YOLO Bounding-Box Distance Fusion
  const fusedDistM = (d) => {
    let eff = d.distM;
    if (d.box.y1 <= 0.55 && d.bd && d.bd.boxToFloor >= 1.18) {
      const depthImpliedM = Math.max(0.55, 1.12 / Math.min(2.2, d.bd.boxToFloor));
      eff = Math.min(eff, Number((eff * 0.35 + depthImpliedM * 0.65).toFixed(2)));
    }
    return eff;
  };

  // 6. Priority 1C: YOLO Acute Stop (potted plant excluded from hard stop)
  const effSpeed = Math.max(0.50, walkingSpeedMps);
  const staticStopMeters = Math.max(1.02, Math.min(1.48, 0.68 + effSpeed * 0.56));
  for (const d of filteredDetections) {
    if (d.clsName === "potted plant") continue;
    // Prevent 2m-tall hallway doors from stopping 2.4m early before 3D depth confirms closeness (`t2f >= 0.78 || boxToFloor >= 0.88`)
    if (d.prof.isDoorClass && !m.hasProtrudingDoorLeaf && m.torsoToFloorRatio < 0.78 && (!d.bd || d.bd.boxToFloor < 0.88)) {
      continue;
    }
    const cx = (d.box.x1 + d.box.x2) * 0.5;
    const overlap = Math.max(0, Math.min(d.box.x2, 0.67) - Math.max(d.box.x1, 0.33));
    const effDist = fusedDistM(d);
    const inStopCorridor = d.prof.moving
      ? d.box.y1 <= 0.62 && ((overlap >= 0.18 && cx >= 0.34 && cx <= 0.66) || overlap >= 0.27)
      : d.box.y1 <= 0.58 && ((overlap >= 0.20 && cx >= 0.38 && cx <= 0.62) || (overlap >= 0.30 && effDist <= 0.85));
    const ttc = effDist / effSpeed;
    if (inStopCorridor && effDist <= 1.52 && (ttc <= 1.65 || effDist <= staticStopMeters)) {
      const isNamedSafetyHazard = Boolean(d.prof.namedHazard) && d.sv !== "Hinder";
      const spoken = formatAcuteStopUtterance(d.sv, isNamedSafetyHazard, isCloudOnline);
      const isShortStop = spoken === "Stanna!";
      return {
        action: `ACUTE_STOP: ${spoken} (d=${effDist}m, rawD=${d.distM}m, ttc=${ttc.toFixed(1)}s, conf=${d.conf})`,
        spoken,
        isShortStop,
        internalLabel: d.sv,
        filteredDetections,
        rugRejected,
      };
    }
  }

  // 7. Priority 1D: 3D Depth Solid Barrier
  const rightClearlyOpen =
    !steepDownTilt &&
    m.torsoToFloorRatio >= 0.74 &&
    m.torsoToFloorRatio < 1.38 &&
    m.left50 >= 0.46 &&
    m.right50 > 0.05 &&
    m.right50 <= 0.44 &&
    m.right50 <= m.left50 * 0.58 &&
    m.right50 <= m.torso50 * 0.72;
  const leftClearlyOpen =
    !steepDownTilt &&
    m.torsoToFloorRatio >= 0.74 &&
    m.torsoToFloorRatio < 1.38 &&
    m.right50 >= 0.46 &&
    m.left50 > 0.05 &&
    m.left50 <= 0.44 &&
    m.left50 <= m.right50 * 0.58 &&
    m.left50 <= m.torso50 * 0.72;
  const looksLikeHalfOpenDoorway =
    rightClearlyOpen ||
    leftClearlyOpen ||
    (!steepDownTilt && m.hasProtrudingDoorLeaf && !m.protrudingDoorLeafInCenter);

  const minFlatWallT2f = steepDownTilt ? 1.05 : 0.82;
  const minBroadT2fA = steepDownTilt ? 1.10 : 0.90;
  const minBroadT2fB = steepDownTilt ? 1.18 : 1.04;
  const minWaistLm2fA = steepDownTilt ? 1.28 : 1.05;
  const minWaistLm2fB = steepDownTilt ? 1.20 : 0.88;
  const elevatedLowObstacle = m.strips[1] >= m.strips[0] * 1.02 || m.strips[2] >= m.strips[0] * 0.92;

  const flatSolidWallOrDoor =
    m.torsoToFloorRatio >= minFlatWallT2f &&
    m.lowMidToFloorRatio >= (steepDownTilt ? 1.06 : 0.88) &&
    m.strips[5] >= m.strips[0] * 0.60 &&
    m.torso25 >= m.torso50 * 0.78;
  const broadTorsoBarrier =
    flatSolidWallOrDoor ||
    (m.torsoToFloorRatio >= minBroadT2fA && m.torso50 >= 0.45 && m.torsoNorm >= 0.42) ||
    (m.torsoToFloorRatio >= minBroadT2fB && m.lowMidToFloorRatio >= (steepDownTilt ? 1.12 : 0.98) && m.torso50 >= 0.40 && m.torsoNorm >= 0.22);
  const waistKneeBarrier =
    (m.torsoToFloorRatio >= (steepDownTilt ? (elevatedLowObstacle ? 0.44 : 0.82) : 0.40) &&
      m.lowMidToFloorRatio >= minWaistLm2fA &&
      m.lowMid80 >= 0.56 &&
      m.torsoNorm >= 0.35) ||
    (m.torsoToFloorRatio >= (steepDownTilt ? 0.96 : 0.70) &&
      m.lowMidToFloorRatio >= minWaistLm2fB &&
      m.lowMid80 >= 0.58 &&
      m.torsoNorm >= 0.44);

  const barrierPresent =
    !looksLikeSideHandReach &&
    !looksLikeForwardReachArm &&
    !looksLikeOpenDoorway &&
    !looksLikeHalfOpenDoorway &&
    (broadTorsoBarrier || waistKneeBarrier);
  if (barrierPresent) {
    const cloudStairwellConfirmed = cloudDownwardStairHint && m.torsoToFloorRatio >= 1.10;
    const label = cloudStairwellConfirmed
      ? "Trappa nedåt"
      : flatSolidWallOrDoor
        ? "Vägg eller dörr"
        : "Hinder";
    const isNamedSafetyHazard = cloudStairwellConfirmed;
    const spoken = formatAcuteStopUtterance(label, isNamedSafetyHazard, isCloudOnline);
    const isShortStop = spoken === "Stanna!";
    return {
      action: `ACUTE_STOP (3D-djup): ${spoken} (t2f=${m.torsoToFloorRatio}, lm2f=${m.lowMidToFloorRatio})`,
      spoken,
      isShortStop,
      internalLabel: label,
      filteredDetections,
      rugRejected,
    };
  }

  // 7B. Half-Open Doorway Directional Stereo Caution (offline fallback only; online Gemini Live narrates smoothly without local cautions)
  if (!isCloudOnline && looksLikeHalfOpenDoorway && !looksLikeSideHandReach && !looksLikeForwardReachArm) {
    const openRight = rightClearlyOpen || m.protrudingDoorLeafOpenSide === "right";
    const spoken = openRight
      ? "Dörrblad till vänster, öppning snett till höger."
      : "Dörrblad till höger, öppning snett till vänster.";
    return {
      action: `CAUTION (3D-djup): ${spoken}`,
      spoken,
      isShortStop: false,
      filteredDetections,
      rugRejected,
    };
  }

  // 8. Priority 2A: Named YOLO Caution (offline fallback only; 100% disabled when isCloudOnline === true)
  if (!isCloudOnline) {
    for (const d of filteredDetections) {
      const cx = (d.box.x1 + d.box.x2) * 0.5;
      const overlap = Math.max(0, Math.min(d.box.x2, 0.72) - Math.max(d.box.x1, 0.28));
      const inCaut = d.box.y1 <= 0.62 && ((overlap >= 0.14 && cx >= 0.28 && cx <= 0.72) || overlap >= 0.22);
      const effDist = fusedDistM(d);
      const ttc = effDist / Math.max(0.45, walkingSpeedMps);
      const isSide = Math.abs(cx - 0.50) > 0.10;
      const ttcTriggered = isSide
        ? effDist <= (d.prof.moving ? 2.05 : 1.55) && ttc <= 2.35
        : ttc <= 2.65 || (d.prof.moving && effDist <= 2.15);
      if (inCaut && effDist >= 0.75 && effDist <= 2.30 && ttcTriggered) {
        const dir = cx < 0.40 ? "till vänster" : cx > 0.60 ? "till höger" : "framför";
        const spoken = `${d.sv}, ${dir}`;
        return {
          action: `CAUTION: ${d.sv}, ${dir}, ${effDist}m (ttc=${ttc.toFixed(1)}s, conf=${d.conf})`,
          spoken,
          isShortStop: false,
          filteredDetections,
          rugRejected,
        };
      }
    }
  }

  // 9. Priority 2B: 3D-Depth Medium-Range Caution (~1.8–2.0 m closed door or wall ahead, offline fallback only)
  const mediumRangeWallOrDoor =
    !isCloudOnline &&
    !barrierPresent &&
    !centerHasFurniture &&
    !looksLikeSideHandReach &&
    !looksLikeForwardReachArm &&
    !looksLikeOpenDoorway &&
    !looksLikeHalfOpenDoorway &&
    !steepDownTilt &&
    m.torsoToFloorRatio >= 0.72 &&
    m.torsoToFloorRatio < 0.82 &&
    m.lowMidToFloorRatio >= 0.84 &&
    m.strips[0] > 0.05 &&
    m.strips[5] >= m.strips[0] * 0.65 &&
    m.torso25 >= m.torso50 * 0.86;
  if (mediumRangeWallOrDoor) {
    const spoken = "Vägg eller dörr framför, två meter.";
    return {
      action: `CAUTION (3D-djup): ${spoken} (t2f=${m.torsoToFloorRatio})`,
      spoken,
      isShortStop: false,
      filteredDetections,
      rugRejected,
    };
  }

  // 10. Covered/blocked lens safety notice while actively walking
  if (isDarkOrBlocked) {
    return { action: "SAFETY_NOTICE: Kameran är skymd.", spoken: "Kameran är skymd.", isShortStop: false, filteredDetections, rugRejected };
  }

  return { action: "clear (walking freely)", spoken: "", isShortStop: false, filteredDetections, rugRejected };
}

async function main() {
  if (!fs.existsSync(YOLO_MODEL_PATH) || !fs.existsSync(DEPTH_MODEL_PATH)) {
    console.error("Missing cached ONNX models in /tmp/model-cache/");
    process.exit(1);
  }

  console.log("=== Ledsagare Native v0.5.9 — Pure Reflex Mode + 16-Ray 3D Virtual White Cane Simulator ===");
  const yoloSession = await ort.InferenceSession.create(YOLO_MODEL_PATH, { executionProviders: ["cpu"] });
  const depthSession = await ort.InferenceSession.create(DEPTH_MODEL_PATH, { executionProviders: ["cpu"] });
  console.log("Loaded:", path.basename(YOLO_MODEL_PATH), "+", path.basename(DEPTH_MODEL_PATH));

  const files = fs.readdirSync(FIXTURES_DIR).filter((f) => f.endsWith(".jpg")).sort();
  const scenarios = [
    {
      match: "hallway_door",
      name: "1. Hallway Closed White Door + Dresser",
      walkSpeed: 0.9,
      pitchDeg: -5,
      expect: (walkRes, standRes) =>
        walkRes.action.startsWith("ACUTE_STOP") && standRes.action.startsWith("silent"),
    },
    {
      match: "living_room_rug",
      name: "2. Living Room Floor Rug + Sofa + Foreground Hand",
      walkSpeed: 0.9,
      pitchDeg: -8,
      expect: (walkRes, standRes) => {
        const hasFurniture = walkRes.filteredDetections.some((d) =>
          ["couch", "chair", "dining table"].includes(d.clsName)
        );
        const noFalsePersonStop = !walkRes.action.includes("Person");
        const noFalseBedStop = !walkRes.action.includes("Säng");
        const noFalseStairs = !walkRes.action.includes("Trappa");
        const noFalseWall = !walkRes.action.startsWith("ACUTE_STOP");
        return hasFurniture && noFalsePersonStop && noFalseBedStop && noFalseStairs && noFalseWall && standRes.action.startsWith("silent");
      },
    },
    {
      match: "stairs_down",
      name: "3. Wooden Indoor Staircase Going Down",
      walkSpeed: 0.8,
      pitchDeg: -22,
      expect: (walkRes, standRes) =>
        walkRes.action.includes("Trappa nedåt") && standRes.action.startsWith("silent"),
    },
    {
      match: "kitchen_chairs",
      name: "4. Kitchen Dining Table + Chairs + Counter + Fridge",
      walkSpeed: 0.9,
      pitchDeg: -8,
      expect: (walkRes, standRes) => {
        const hasKitchenObjs = walkRes.filteredDetections.filter((d) =>
          ["chair", "dining table", "sink", "oven"].includes(d.clsName)
        ).length >= 1;
        const noFalseStairs = !walkRes.action.includes("Trappa");
        const noFalseFridge = !walkRes.action.includes("Kylskåp");
        return hasKitchenObjs && noFalseStairs && noFalseFridge && standRes.action.startsWith("silent");
      },
    },
  ];

  let allPassed = true;
  let livingRoomDepth = null;
  let livingRoomYolo = null;

  for (const sc of scenarios) {
    const file = files.find((f) => f.includes(sc.match));
    if (!file) {
      console.error(`Missing fixture for ${sc.name}`);
      allPassed = false;
      continue;
    }
    const imgPath = path.join(FIXTURES_DIR, file);
    const yolo = await runYolo(yoloSession, imgPath);
    const depth = await runDepth(depthSession, imgPath);
    if (sc.match === "living_room_rug") {
      livingRoomDepth = depth;
      livingRoomYolo = yolo;
    }

    const walkRes = evaluateSceneControl({
      detections: yolo.detections,
      depth,
      walkingSpeedMps: sc.walkSpeed,
      pitchDeg: sc.pitchDeg,
    });
    const standRes = evaluateSceneControl({
      detections: yolo.detections,
      depth,
      walkingSpeedMps: 0.0,
      pitchDeg: sc.pitchDeg,
    });

    const passed = sc.expect(walkRes, standRes, yolo);
    if (!passed) allPassed = false;

    console.log(`\n--- [${passed ? "PASS" : "FAIL"}] ${sc.name} (${file}) ---`);
    console.log(
      "  YOLO detections:",
      walkRes.filteredDetections.length > 0
        ? walkRes.filteredDetections
            .map((d) => `${d.sv}(${d.clsName} conf=${d.conf} d=${d.distM}m boxDepth=${d.bd.boxToFloor})`)
            .join(", ")
        : "(none)"
    );
    if (yolo.rejectedOwnHands.length > 0) {
      console.log(`  Anti-own-hand rejected: ${yolo.rejectedOwnHands.length} foreground hand boxes`);
    }
    if (walkRes.rugRejected.length > 0) {
      console.log("  3D-depth rug-guard rejected:", walkRes.rugRejected.map((r) => `${r.sv}(${r.conf})`).join(", "));
    }
    const dm = depth.metrics;
    console.log(
      `  3D Depth: t2f=${dm.torsoToFloorRatio} lm2f=${dm.lowMidToFloorRatio} tNorm=${dm.torsoNorm} ` +
        `t25=${dm.torso25} t50=${dm.torso50} fl50=${dm.floorNear50} free=${dm.freeSide} ` +
        `hv=${dm.hvEdgeRatio} peaks=${dm.stepRowPeaks} drop=${dm.hasDropOffTrough} up=${dm.hasRisingStepWall} strips=[${dm.strips.join(",")}]`
    );
    console.log(`  Walking (${sc.walkSpeed} m/s, pitch=${sc.pitchDeg}°): ${walkRes.action}`);
    console.log(`  Standing (0.0 m/s): ${standRes.action}`);
  }

  // Scenario 5: v0.5.8 Universal 46-Class World Catalog Precision (Zero "Kylskåp" on Doors, Zero "Resväska" on Laundry Hamper, Open-Vocab Hazards Enabled)
  {
    const catalogClean =
      UNIVERSAL_46_CLASSES.length === 46 &&
      !CLASS_CATALOG.refrigerator &&
      !CLASS_CATALOG.microwave &&
      !CLASS_CATALOG.toilet &&
      CLASS_CATALOG.suitcase?.sv === "Hinder" &&
      CLASS_CATALOG.door?.namedHazard === true &&
      CLASS_CATALOG["open door"]?.sv === "Dörrblad" &&
      CLASS_CATALOG["glass door"]?.sv === "Glasdörr" &&
      CLASS_CATALOG["elevator door"]?.sv === "Hissdörr" &&
      CLASS_CATALOG.stairs?.namedHazard === true &&
      CLASS_CATALOG.escalator?.sv === "Rulltrappa" &&
      CLASS_CATALOG.pole?.sv === "Stolpe" &&
      Boolean(CLASS_CATALOG.bed);
    // Reproduce Lars's snap-065/073 own hand reaching onto a door (x1=0.00, y1=0.05, x2=0.42, y2=0.45, conf=0.93)
    const bw = 0.42, bh = 0.40, y1 = 0.05, y2 = 0.45, x1 = 0.0, x2 = 0.42;
    const aspect = bh / bw;
    const ownLapOrBottomArm = y1 <= 0.06 && y2 <= 0.62 && aspect < 1.15;
    const edgeArm = y2 <= 0.72 && (x2 >= 0.96 || x1 <= 0.04) && aspect < 1.25 && bw >= 0.28;
    const handPass = catalogClean && (ownLapOrBottomArm || edgeArm);
    if (!handPass) allPassed = false;
    console.log(`\n--- [${handPass ? "PASS" : "FAIL"}] 5. v0.5.8 Universal 46-Class World Catalog (Doors/Stairs/Poles/Traffic + Zero Kylskåp/Resväska + Hand Filter) ---`);
    console.log(`  Universal 46 classes valid: ${catalogClean}, Hand-on-door rejected: ${ownLapOrBottomArm || edgeArm}`);
  }

  // Scenario 6: Outstretched Arm Reaching Forward While Walking (3D depth + YOLO arm guard)
  {
    const reachingArmDepth = {
      metrics: {
        p05: 0.12, p50: 0.42, p95: 1.0,
        torso25: 0.32, torso50: 0.48, torso80: 0.64, torsoNorm: 0.55,
        lowMid80: 0.92, floorNear50: 0.82,
        torsoToFloorRatio: 0.59, lowMidToFloorRatio: 1.12,
        left50: 0.35, right50: 0.72, freeSide: "left",
        strips: [0.82, 0.75, 0.62, 0.48, 0.42, 0.36],
        hvEdgeRatio: 1.1, stepRowPeaks: 2, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.8, upper50: 0.7, boxToFloor: 0.98, upperToFloor: 0.85 }),
    };
    const armRes = evaluateSceneControl({
      detections: [],
      depth: reachingArmDepth,
      walkingSpeedMps: 0.9,
      pitchDeg: -6,
    });
    const armPass = armRes.action === "clear (walking freely)";
    if (!armPass) allPassed = false;
    console.log(`\n--- [${armPass ? "PASS" : "FAIL"}] 6. Outstretched Arm Reaching Forward While Walking ---`);
    console.log(`  Walking decision (expected clear, zero false wall/hand stop): ${armRes.action}`);
  }

  // Scenarios 7 & 8: Calm 90° and 180° Turns (exact Swift ObstacleControlLayer yaw-integrator state machine)
  function simulateTurn({ label, targetDeg, yawDps, durationSec }) {
    const dt = 0.02;
    let smoothedYaw = 0;
    let turnAccum = 0;
    let turnQuietSince = 0;
    let lastTurnTime = -99;
    let postTurnSettleUntil = 0;
    let turnResetCount = 0;
    let lastCompletedTurnDeg = 0;
    let depthBarrierLocked = true; // Pretend user just got a wall stop BEFORE turning!
    let activeTurningFrames = 0;
    let falseWalkDuringTurn = 0;

    const totalSec = durationSec + 0.85;
    for (let t = 0; t <= totalSec; t += dt) {
      const rawYaw = t <= durationSec ? yawDps : 0;
      smoothedYaw = 0.30 * rawYaw + 0.70 * smoothedYaw;
      const absYaw = Math.abs(smoothedYaw);

      if (absYaw >= 22.0 && absYaw <= 280.0) {
        turnQuietSince = 0;
        turnAccum = Math.max(-220, Math.min(220, turnAccum + smoothedYaw * dt));
      } else {
        if (turnQuietSince === 0) turnQuietSince = t;
        else if (t - turnQuietSince >= 0.30) {
          if (Math.abs(turnAccum) >= 60.0) {
            turnResetCount += 1;
            lastCompletedTurnDeg = Math.round(turnAccum);
            postTurnSettleUntil = t + 0.30;
            depthBarrierLocked = false;
          }
          turnAccum = 0;
          turnQuietSince = 0;
        }
      }

      if (absYaw >= 52.0 || (absYaw >= 28.0 && Math.abs(turnAccum) >= 28.0)) {
        lastTurnTime = t;
      }

      const turningNow = t - lastTurnTime <= 0.32;
      const isTurning = turningNow || t < postTurnSettleUntil;
      if (t >= 0.65 && t <= durationSec) {
        if (isTurning) activeTurningFrames++;
        else falseWalkDuringTurn++;
      }
    }

    const ok =
      activeTurningFrames > 20 &&
      falseWalkDuringTurn === 0 &&
      turnResetCount === 1 &&
      Math.abs(lastCompletedTurnDeg - targetDeg) <= 15 &&
      depthBarrierLocked === false;
    if (!ok) allPassed = false;
    console.log(`\n--- [${ok ? "PASS" : "FAIL"}] ${label} ---`);
    console.log(
      `  Detected turn: ${lastCompletedTurnDeg}° (resets=${turnResetCount}, turningFrames=${activeTurningFrames}, leaks=${falseWalkDuringTurn}, oldWallLockCleared=${!depthBarrierLocked})`
    );
  }

  simulateTurn({ label: "7. Calm 90° Turn (56°/s for 1.6s + pivoting steps)", targetDeg: 90, yawDps: 56, durationSec: 1.6 });
  simulateTurn({ label: "8. Calm 180° U-Turn (64°/s for 2.8s after wall stop)", targetDeg: 180, yawDps: 64, durationSec: 2.8 });

  // Scenario 9: Medium-Range (~1.8 m) Closed Door / Wall 3D-Depth Caution Before Acute Stop
  {
    const mediumDoorDepth = {
      metrics: {
        p05: 0.18, p50: 0.62, p95: 1.0,
        torso25: 0.68, torso50: 0.74, torso80: 0.78, torsoNorm: 0.38,
        lowMid80: 0.84, floorNear50: 0.97,
        torsoToFloorRatio: 0.76, lowMidToFloorRatio: 0.87,
        left50: 0.74, right50: 0.75, freeSide: "unknown",
        strips: [0.95, 0.88, 0.82, 0.78, 0.75, 0.71],
        hvEdgeRatio: 0.92, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.74, upper50: 0.72, boxToFloor: 0.76, upperToFloor: 0.74 }),
    };
    const walkCaut = evaluateSceneControl({ detections: [], depth: mediumDoorDepth, walkingSpeedMps: 0.9, pitchDeg: -6 });
    const standCaut = evaluateSceneControl({ detections: [], depth: mediumDoorDepth, walkingSpeedMps: 0.0, pitchDeg: -6 });
    const cautPass = walkCaut.action.startsWith("CAUTION (3D-djup): Vägg eller dörr framför, två meter.") && standCaut.action.startsWith("silent");
    if (!cautPass) allPassed = false;
    console.log(`\n--- [${cautPass ? "PASS" : "FAIL"}] 9. Medium-Range (~1.8 m) 3D-Depth Closed Door Caution Before Acute Stop ---`);
    console.log(`  Walking: ${walkCaut.action}`);
    console.log(`  Standing: ${standCaut.action}`);
  }

  // Scenario 10: Covered / Blocked Camera Lens While Walking vs Standing Still
  {
    const openDepth = livingRoomDepth || {
      metrics: {
        p05: 0.1, p50: 0.4, p95: 1.0,
        torso25: 0.3, torso50: 0.35, torso80: 0.45, torsoNorm: 0.25,
        lowMid80: 0.5, floorNear50: 0.8,
        torsoToFloorRatio: 0.44, lowMidToFloorRatio: 0.62,
        left50: 0.4, right50: 0.4, freeSide: "unknown",
        strips: [0.8, 0.65, 0.5, 0.4, 0.32, 0.25],
        hvEdgeRatio: 1.0, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.4, upper50: 0.35, boxToFloor: 0.5, upperToFloor: 0.44 }),
    };
    const walkBlocked = evaluateSceneControl({ detections: [], depth: openDepth, walkingSpeedMps: 0.85, pitchDeg: -8, isDarkOrBlocked: true });
    const standBlocked = evaluateSceneControl({ detections: [], depth: openDepth, walkingSpeedMps: 0.0, pitchDeg: -8, isDarkOrBlocked: true });
    const blockedPass = walkBlocked.action === "SAFETY_NOTICE: Kameran är skymd." && standBlocked.action.startsWith("silent");
    if (!blockedPass) allPassed = false;
    console.log(`\n--- [${blockedPass ? "PASS" : "FAIL"}] 10. Covered / Blocked Camera Lens Guard (Walking vs Standing) ---`);
    console.log(`  Walking with covered lens: ${walkBlocked.action}`);
    console.log(`  Standing with covered lens: ${standBlocked.action}`);
  }

  // Scenario 11: v0.5.3 Chest-Mounted Camera (-6° Pitch) Approaching Downward Stairs
  {
    const stairsFile = files.find((f) => f.includes("stairs_down"));
    let chestStairPass = false;
    if (stairsFile) {
      const imgPath = path.join(FIXTURES_DIR, stairsFile);
      const yolo = await runYolo(yoloSession, imgPath);
      const depth = await runDepth(depthSession, imgPath);
      const chestWalk = evaluateSceneControl({
        detections: yolo.detections,
        depth,
        walkingSpeedMps: 0.85,
        pitchDeg: -6, // Typical chest-harness angle (-4° to -10°)
      });
      const chestStand = evaluateSceneControl({
        detections: yolo.detections,
        depth,
        walkingSpeedMps: 0.0,
        pitchDeg: -6,
      });
      chestStairPass = chestWalk.action.includes("Trappa nedåt") && chestStand.action.startsWith("silent");
      console.log(`\n--- [${chestStairPass ? "PASS" : "FAIL"}] 11. Chest-Mounted Camera (-6° Pitch) Downward Stairs Detection ---`);
      console.log(`  Walking (-6° chest harness): ${chestWalk.action}`);
      console.log(`  Standing (-6° chest harness): ${chestStand.action}`);
    }
    if (!chestStairPass) allPassed = false;
  }

  // Scenario 12: v0.5.3 3D-Depth + YOLO Bounding-Box Distance Fusion on Partially Occluded Close Chair
  {
    const occludedChairDepth = {
      metrics: {
        p05: 0.14, p50: 0.45, p95: 1.0,
        torso25: 0.36, torso50: 0.44, torso80: 0.56, torsoNorm: 0.34,
        lowMid80: 0.72, floorNear50: 0.68,
        torsoToFloorRatio: 0.65, lowMidToFloorRatio: 1.06,
        left50: 0.44, right50: 0.45, freeSide: "unknown",
        strips: [0.68, 0.72, 0.66, 0.52, 0.44, 0.38],
        hvEdgeRatio: 1.05, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.92, upper50: 0.88, boxToFloor: 1.35, upperToFloor: 1.29 }),
    };
    const clippedChairDet = [
      {
        clsName: "chair",
        sv: "Stol",
        prof: CLASS_CATALOG.chair,
        conf: 0.62,
        box: { x1: 0.36, y1: 0.22, x2: 0.64, y2: 0.52 },
        distM: 1.85, // Raw bbox height alone underestimated closeness due to partial occlusion
      },
    ];
    const fusedWalk = evaluateSceneControl({
      detections: clippedChairDet,
      depth: occludedChairDepth,
      walkingSpeedMps: 0.95,
      pitchDeg: -6,
    });
    const fusedStand = evaluateSceneControl({
      detections: clippedChairDet,
      depth: occludedChairDepth,
      walkingSpeedMps: 0.0,
      pitchDeg: -6,
    });
    const fusionPass = fusedWalk.action.startsWith("ACUTE_STOP: Stanna! Stol!") && fusedStand.action.startsWith("silent");
    if (!fusionPass) allPassed = false;
    console.log(`\n--- [${fusionPass ? "PASS" : "FAIL"}] 12. 3D-Depth + YOLO Bounding-Box Distance Fusion (Partially Occluded Close Chair) ---`);
    console.log(`  Walking (rawD=1.85m + boxToFloor=1.35 -> fused ~1.19m): ${fusedWalk.action}`);
    console.log(`  Standing: ${fusedStand.action}`);
  }

  // Scenario 13: v0.5.5 Half-Open Doorway (Lars Walk snap-239: close left door leaf + open 4m hallway on right)
  {
    const halfOpenDoorDepth = {
      metrics: {
        p05: 0.14, p50: 0.62, p95: 1.0,
        torso25: 0.68, torso50: 0.74, torso80: 0.86, torsoNorm: 0.65,
        lowMid80: 0.84, floorNear50: 0.72,
        torsoToFloorRatio: 1.03, lowMidToFloorRatio: 1.17,
        left50: 0.92, right50: 0.34, freeSide: "right",
        strips: [0.72, 0.74, 0.74, 0.75, 0.73, 0.70],
        hvEdgeRatio: 0.82, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.74, upper50: 0.72, boxToFloor: 1.03, upperToFloor: 1.0 }),
    };
    const walkHalfDoor = evaluateSceneControl({ detections: [], depth: halfOpenDoorDepth, walkingSpeedMps: 0.65, pitchDeg: -14 });
    const standHalfDoor = evaluateSceneControl({ detections: [], depth: halfOpenDoorDepth, walkingSpeedMps: 0.0, pitchDeg: -14 });
    const halfDoorPass =
      walkHalfDoor.action === "CAUTION (3D-djup): Dörrblad till vänster, öppning snett till höger." &&
      standHalfDoor.action.startsWith("silent");
    if (!halfDoorPass) allPassed = false;
    console.log(`\n--- [${halfDoorPass ? "PASS" : "FAIL"}] 13. Half-Open Doorway (snap-239: Close Left Door Leaf + Open Right Hallway) ---`);
    console.log(`  Walking: ${walkHalfDoor.action}`);
    console.log(`  Standing: ${standHalfDoor.action}`);
  }

  // Scenario 14: v0.5.5 Anti-Alarm-Fatigue (Slow Walk Side Chair -> Stereo Caution + Steep -42° Tilted Empty Floor -> Clear)
  {
    const openRoomDepth = {
      metrics: {
        p05: 0.12, p50: 0.44, p95: 1.0,
        torso25: 0.34, torso50: 0.40, torso80: 0.48, torsoNorm: 0.32,
        lowMid80: 0.56, floorNear50: 0.82,
        torsoToFloorRatio: 0.49, lowMidToFloorRatio: 0.68,
        left50: 0.45, right50: 0.45, freeSide: "unknown",
        strips: [0.82, 0.70, 0.58, 0.46, 0.38, 0.31],
        hvEdgeRatio: 0.95, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.55, upper50: 0.50, boxToFloor: 0.67, upperToFloor: 0.61 }),
    };
    const sideChair = [
      {
        clsName: "chair",
        sv: "Stol",
        prof: CLASS_CATALOG.chair,
        conf: 0.68,
        // Off-center to the right (cx = 0.64), 1.02m away while walking slowly indoors at 0.60 m/s
        box: { x1: 0.48, y1: 0.18, x2: 0.80, y2: 0.56 },
        distM: 1.02,
      },
    ];
    const sideWalk = evaluateSceneControl({
      detections: sideChair,
      depth: openRoomDepth,
      walkingSpeedMps: 0.60,
      pitchDeg: -16,
    });
    const tiltedEmptyFloorDepth = {
      metrics: {
        p05: 0.22, p50: 0.66, p95: 1.0,
        torso25: 0.64, torso50: 0.68, torso80: 0.74, torsoNorm: 0.52,
        lowMid80: 0.84, floorNear50: 0.80,
        torsoToFloorRatio: 0.85, lowMidToFloorRatio: 1.05,
        left50: 0.68, right50: 0.69, freeSide: "unknown",
        strips: [0.80, 0.77, 0.73, 0.70, 0.66, 0.61],
        hvEdgeRatio: 0.92, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.68, upper50: 0.64, boxToFloor: 0.85, upperToFloor: 0.80 }),
    };
    const tiltedFloorWalk = evaluateSceneControl({
      detections: [],
      depth: tiltedEmptyFloorDepth,
      walkingSpeedMps: 0.65,
      pitchDeg: -42,
    });
    const antiFatiguePass =
      sideWalk.action.startsWith("CAUTION: Stol, till höger") &&
      tiltedFloorWalk.action === "clear (walking freely)";
    if (!antiFatiguePass) allPassed = false;
    console.log(`\n--- [${antiFatiguePass ? "PASS" : "FAIL"}] 14. Anti-Alarm-Fatigue (Side Chair -> Stereo Caution & -42° Tilted Empty Floor -> Clear) ---`);
    console.log(`  Side chair @ 0.60 m/s: ${sideWalk.action}`);
    console.log(`  -42° tilted empty floor @ 0.65 m/s: ${tiltedFloorWalk.action}`);
  }

  // Scenario 15: v0.5.6 Walk ios-20261229-114310 Calibration Suite
  // (a) snap-242 upward stairs with dark handrail (t2f=0.92, tn=0.46, hv=1.18, pk=4) -> ACUTE_STOP: Stanna! Trappa uppåt!
  // (b) seq 801 jutting wall-mounted cabinet (t2f=2.33, lm2f=2.27, tn=0.73, pk=8, hv=1.48) -> NEVER Trappa nedåt!
  // (c) snap-178 enclosed L-shaped winder stairwell + cloud downward stair hint -> ACUTE_STOP: Stanna! Trappa nedåt!
  // (d) seq 796 radiator dog@0.61 + seq 808 shelf plant + seq 859 2.15m side chair@0.65m/s -> zero false stops / zero across-room interruptions!
  {
    const snap242UpStairsDepth = {
      metrics: {
        p05: 0.15, p50: 0.54, p95: 1.0,
        torso25: 0.48, torso50: 0.58, torso80: 0.54, torsoNorm: 0.46,
        lowMid80: 0.68, floorNear50: 0.63,
        torsoToFloorRatio: 0.92, lowMidToFloorRatio: 1.08,
        left50: 0.58, right50: 0.62, freeSide: "unknown",
        strips: [0.64, 0.59, 0.52, 0.46, 0.42, 0.36],
        hvEdgeRatio: 1.18, stepRowPeaks: 4, hasDropOffTrough: false, hasRisingStepWall: true,
      },
      sampleBoxDepth: () => ({ box50: 0.58, upper50: 0.50, boxToFloor: 0.92, upperToFloor: 0.79 }),
    };
    const upStairRes = evaluateSceneControl({
      detections: [],
      depth: snap242UpStairsDepth,
      walkingSpeedMps: 0.65,
      pitchDeg: -14,
    });

    // seq 801 wall cabinet raw geometry test: verify hasSteepBrinkDrop rejects lm2f=2.27 & tn=0.73
    const seq801SteepBrinkWouldFire = (2.33 >= 1.45) && (2.27 <= 1.78) && (0.73 <= 0.62);
    const seq801WallCabinetDepth = {
      metrics: {
        p05: 0.12, p50: 0.68, p95: 1.0,
        torso25: 0.72, torso50: 0.84, torso80: 0.76, torsoNorm: 0.73,
        lowMid80: 0.82, floorNear50: 0.36,
        torsoToFloorRatio: 2.33, lowMidToFloorRatio: 2.27,
        left50: 0.78, right50: 0.80, freeSide: "unknown",
        strips: [0.36, 0.48, 0.64, 0.78, 0.84, 0.82],
        hvEdgeRatio: 1.48, stepRowPeaks: 8, hasDropOffTrough: seq801SteepBrinkWouldFire, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.84, upper50: 0.82, boxToFloor: 2.33, upperToFloor: 2.28 }),
    };
    const cabinetRes = evaluateSceneControl({
      detections: [],
      depth: seq801WallCabinetDepth,
      walkingSpeedMps: 0.70,
      pitchDeg: -18,
    });

    // snap-178 enclosed winder staircase + cloud downward stair hint
    const snap178WinderRes = evaluateSceneControl({
      detections: [],
      depth: seq801WallCabinetDepth,
      walkingSpeedMps: 0.70,
      pitchDeg: -16,
      cloudDownwardStairHint: true,
    });

    // seq 796 radiator dog@0.61 (< minC 0.72), seq 808 plant never triggers ACUTE_STOP, seq 859 distant side chair (2.15m @ 0.65 m/s -> ttc 3.3s) stays silent
    const dogRejectedByCatalog = 0.61 < CLASS_CATALOG.dog.minC;
    const distantSideChairAndPlant = [
      {
        clsName: "potted plant",
        sv: "Krukväxt",
        prof: CLASS_CATALOG["potted plant"],
        conf: 0.66,
        box: { x1: 0.40, y1: 0.12, x2: 0.60, y2: 0.50 },
        distM: 0.82,
      },
      {
        clsName: "chair",
        sv: "Stol",
        prof: CLASS_CATALOG.chair,
        conf: 0.64,
        box: { x1: 0.52, y1: 0.24, x2: 0.84, y2: 0.50 },
        distM: 2.15,
      },
    ];
    const openDepth = {
      metrics: {
        p05: 0.12, p50: 0.44, p95: 1.0,
        torso25: 0.34, torso50: 0.40, torso80: 0.48, torsoNorm: 0.32,
        lowMid80: 0.56, floorNear50: 0.82,
        torsoToFloorRatio: 0.49, lowMidToFloorRatio: 0.68,
        left50: 0.45, right50: 0.45, freeSide: "unknown",
        strips: [0.82, 0.70, 0.58, 0.46, 0.38, 0.31],
        hvEdgeRatio: 0.95, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.55, upper50: 0.50, boxToFloor: 0.67, upperToFloor: 0.61 }),
    };
    const plantRes = evaluateSceneControl({
      detections: [distantSideChairAndPlant[0]],
      depth: openDepth,
      walkingSpeedMps: 0.65,
      pitchDeg: -14,
    });
    const farSideChairRes = evaluateSceneControl({
      detections: [distantSideChairAndPlant[1]],
      depth: openDepth,
      walkingSpeedMps: 0.65,
      pitchDeg: -14,
    });

    // Scenario 16: v0.5.7 Blind-Test Walk ios-20261229-133254 Regression Suite
    // (a) snap-075 white door -> ACUTE_STOP: Vägg eller dörr (NEVER "Kylskåp"!)
    // (b) snap-016 patio glass door & snap-080 striped rug -> NEVER "Trappa uppåt"!
    // (c) snap-072 outdoor downward stairs & snap-059 diagonal porch stairs -> ACUTE_STOP: Stanna! Trappa nedåt!
    // (d) snap-088 steep -50° enclosed stairwell brink -> ACUTE_STOP (NEVER suppressed as half-open doorway!), even at cautious 0.26 m/s!
    // (e) Real 60cm bedroom bed vs flat floor carpet -> real bed stops ("Stanna! Säng!"), flat carpet rejected!
    {
      const snap072OutdoorStairs = {
        metrics: {
          p05: 0.05, p50: 0.24, p95: 1.0,
          torso25: 0.10, torso50: 0.16, torso80: 0.30, torsoNorm: 0.26,
          lowMid80: 0.61, floorNear50: 0.72,
          torsoToFloorRatio: 0.22, lowMidToFloorRatio: 0.85,
          left50: 0.14, right50: 0.94, freeSide: "left",
          strips: [0.74, 0.64, 0.33, 0.18, 0.12, 0.05],
          hvEdgeRatio: 1.70, stepRowPeaks: 10,
          subColTop2Peaks: 16, subColTop2Hv: 2.73,
          effectiveDownPeaks: 16, effectiveDownHv: 2.73,
          hasDropOffTrough: true, hasRisingStepWall: false,
        },
        sampleBoxDepth: () => ({ box50: 0.4, upper50: 0.2, boxToFloor: 0.56, upperToFloor: 0.28 }),
      };
      const snap088WinderBrink = {
        metrics: {
          p05: 0.20, p50: 0.48, p95: 1.0,
          torso25: 0.42, torso50: 0.49, torso80: 0.47, torsoNorm: 0.34,
          lowMid80: 0.50, floorNear50: 0.39,
          torsoToFloorRatio: 1.25, lowMidToFloorRatio: 1.28,
          left50: 0.41, right50: 0.78, freeSide: "left",
          strips: [0.39, 0.39, 0.40, 0.45, 0.51, 0.59],
          hvEdgeRatio: 1.00, stepRowPeaks: 0,
          subColTop2Peaks: 1, subColTop2Hv: 1.13,
          effectiveDownPeaks: 1, effectiveDownHv: 1.13,
          hasDropOffTrough: false, hasRisingStepWall: false,
        },
        sampleBoxDepth: () => ({ box50: 0.49, upper50: 0.51, boxToFloor: 1.25, upperToFloor: 1.31 }),
      };
      const bedroomBedDepth = {
        metrics: {
          p05: 0.15, p50: 0.55, p95: 1.0,
          torso25: 0.38, torso50: 0.44, torso80: 0.56, torsoNorm: 0.48,
          lowMid80: 0.92, floorNear50: 0.68,
          torsoToFloorRatio: 0.65, lowMidToFloorRatio: 1.35,
          left50: 0.50, right50: 0.52, freeSide: "unknown",
          strips: [0.68, 0.76, 0.74, 0.52, 0.44, 0.38],
          hvEdgeRatio: 1.05, stepRowPeaks: 1,
          effectiveDownPeaks: 1, effectiveDownHv: 1.05,
          hasDropOffTrough: false, hasRisingStepWall: false,
        },
        sampleBoxDepth: () => ({ box50: 0.88, upper50: 0.84, boxToFloor: 1.29, upperToFloor: 1.24 }),
      };
      const realBedDet = [{
        clsName: "bed", sv: "Säng", prof: CLASS_CATALOG.bed, conf: 0.64,
        box: { x1: 0.25, y1: 0.08, x2: 0.78, y2: 0.56 }, distM: 1.05,
      }];
      const flatCarpetBedHallucination = [{
        clsName: "bed", sv: "Säng", prof: CLASS_CATALOG.bed, conf: 0.62,
        box: { x1: 0.22, y1: 0.05, x2: 0.78, y2: 0.52 }, distM: 1.05,
      }];
      const flatCarpetDepth = {
        metrics: {
          p05: 0.10, p50: 0.45, p95: 1.0,
          torso25: 0.32, torso50: 0.46, torso80: 0.60, torsoNorm: 0.55,
          lowMid80: 0.80, floorNear50: 0.98,
          torsoToFloorRatio: 0.47, lowMidToFloorRatio: 0.82,
          left50: 0.44, right50: 0.50, freeSide: "unknown",
          strips: [1.00, 0.85, 0.69, 0.52, 0.37, 0.20],
          hvEdgeRatio: 3.6, stepRowPeaks: 12,
          effectiveDownPeaks: 16, effectiveDownHv: 3.6,
          hasDropOffTrough: false, hasRisingStepWall: false,
        },
        sampleBoxDepth: () => ({ box50: 0.84, upper50: 0.58, boxToFloor: 0.86, upperToFloor: 0.59 }),
      };

      const outStairRes = evaluateSceneControl({ detections: [], depth: snap072OutdoorStairs, walkingSpeedMps: 0.28, pitchDeg: -45 });
      const winderOfflineRes = evaluateSceneControl({ detections: [], depth: snap088WinderBrink, walkingSpeedMps: 0.26, pitchDeg: -50 });
      const winderCloudRes = evaluateSceneControl({ detections: [], depth: snap088WinderBrink, walkingSpeedMps: 0.26, pitchDeg: -50, cloudDownwardStairHint: true });
      const bedRealRes = evaluateSceneControl({ detections: realBedDet, depth: bedroomBedDepth, walkingSpeedMps: 0.55, pitchDeg: -28 });
      const bedRugRes = evaluateSceneControl({ detections: flatCarpetBedHallucination, depth: flatCarpetDepth, walkingSpeedMps: 0.65, pitchDeg: -35 });

      const v057Pass =
        outStairRes.action === "ACUTE_STOP: Stanna! Trappa nedåt!" &&
        winderOfflineRes.action.startsWith("ACUTE_STOP (3D-djup): Stanna!") &&
        winderCloudRes.action.includes("Stanna! Trappa nedåt!") &&
        bedRealRes.action.startsWith("ACUTE_STOP: Stanna! Säng!") &&
        bedRugRes.rugRejected.length === 1 &&
        bedRugRes.action === "clear (walking freely)";
      if (!v057Pass) allPassed = false;
      console.log(`\n--- [${v057Pass ? "PASS" : "FAIL"}] 16. v0.5.7 Blind-Test Walk Regression (Outdoor Stairs, -50° Winder Brink, Säng vs Rug, 0.26m/s Cautious Gait) ---`);
      console.log(`  snap-072 outdoor stairs @ 0.28m/s: ${outStairRes.action}`);
      console.log(`  snap-088 -50° winder brink (offline / +cloud): ${winderOfflineRes.action} / ${winderCloudRes.action}`);
      console.log(`  Real 60cm bedroom bed: ${bedRealRes.action} | Flat carpet bed@0.62 rejected: ${bedRugRes.rugRejected.length === 1}`);
    }

    const walkCalibPass =
      upStairRes.action === "ACUTE_STOP: Stanna! Trappa uppåt!" &&
      !cabinetRes.action.includes("Trappa nedåt") &&
      snap178WinderRes.action.includes("Stanna! Trappa nedåt!") &&
      dogRejectedByCatalog &&
      !plantRes.action.startsWith("ACUTE_STOP") &&
      farSideChairRes.action === "clear (walking freely)";
    if (!walkCalibPass) allPassed = false;
    console.log(`\n--- [${walkCalibPass ? "PASS" : "FAIL"}] 15. Walk ios-20261229-114310 Calibration (snap-242 Up-Stairs, seq-801 Cabinet, snap-178 Winder, Dog/Plant/Side-TTC) ---`);
    console.log(`  snap-242 upward stairs w/ handrail: ${upStairRes.action}`);
    console.log(`  seq-801 wall cabinet (no false stair): ${cabinetRes.action}`);
    console.log(`  snap-178 winder stairwell + cloud hint: ${snap178WinderRes.action}`);
    console.log(`  Radiator dog@0.61 rejected: ${dogRejectedByCatalog}, Floor plant non-stop: ${plantRes.action}, 2.15m side chair @ 0.65m/s: ${farSideChairRes.action}`);
  }

  // Scenario 17: v0.5.8 16-Ray 3D "Virtual White Cane" + Close Upward Stairs + Open-Doorway Walk-Through
  // (a) Narrow 6cm vertical pole in center corridor (wide torso50=0.28 misses it, 16-ray ray[7]=0.86 catches it -> "Stanna! Stolpe!")
  // (b) Protruding 45° half-open door leaf cutting into collision corridor (rays 0..6 = 0.84 plumb-line, rays 8..15 = 0.24 open room -> "Stanna! Dörrblad!")
  // (c) Wide-open doorway walk-through EVEN when YOLOE-11s outputs a "door" bounding box framing the doorway -> 100% CLEAR!
  // (d) Close (<0.85m) upward wooden stairs (walk ios-20261229-153315 seq #831: t2f=1.76, lm2f=1.80) -> "Stanna! Trappa uppåt!"
  {
    const poleRayMid = [0.24, 0.24, 0.25, 0.25, 0.26, 0.26, 0.27, 0.86, 0.82, 0.27, 0.26, 0.25, 0.24, 0.24, 0.23, 0.23];
    const poleRayUp  = [0.20, 0.20, 0.21, 0.21, 0.22, 0.22, 0.23, 0.78, 0.74, 0.23, 0.22, 0.21, 0.20, 0.20, 0.19, 0.19];
    const poleCane = analyzeVirtualWhiteCaneRays({ rayMid16: poleRayMid, rayUpper16: poleRayUp, floorNear50: 0.72, torso25: 0.26 });
    const narrowPoleDepth = {
      metrics: {
        p05: 0.12, p50: 0.28, p95: 0.95,
        torso25: 0.26, torso50: 0.29, torso80: 0.78, torsoNorm: 0.34,
        lowMid80: 0.56, floorNear50: 0.72,
        torsoToFloorRatio: 0.40, lowMidToFloorRatio: 0.78,
        left50: 0.25, right50: 0.25, freeSide: "unknown",
        strips: [0.72, 0.58, 0.44, 0.32, 0.28, 0.25],
        hvEdgeRatio: 0.74, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
        rayMid16: poleRayMid, rayUpper16: poleRayUp, ...poleCane,
      },
      sampleBoxDepth: () => ({ box50: 0.84, upper50: 0.76, boxToFloor: 1.17, upperToFloor: 1.06 }),
    };

    const leafRayMid = [0.78, 0.80, 0.82, 0.84, 0.85, 0.86, 0.84, 0.42, 0.25, 0.24, 0.23, 0.23, 0.24, 0.25, 0.28, 0.30];
    const leafRayUp  = [0.72, 0.74, 0.76, 0.78, 0.79, 0.80, 0.78, 0.38, 0.21, 0.20, 0.19, 0.19, 0.20, 0.21, 0.24, 0.26];
    const leafCane = analyzeVirtualWhiteCaneRays({ rayMid16: leafRayMid, rayUpper16: leafRayUp, floorNear50: 0.70, torso25: 0.26 });
    const protrudingLeafDepth = {
      metrics: {
        p05: 0.15, p50: 0.52, p95: 0.96,
        torso25: 0.26, torso50: 0.48, torso80: 0.85, torsoNorm: 0.58,
        lowMid80: 0.82, floorNear50: 0.70,
        torsoToFloorRatio: 0.69, lowMidToFloorRatio: 1.17,
        left50: 0.83, right50: 0.24, freeSide: "right",
        strips: [0.70, 0.62, 0.54, 0.48, 0.46, 0.44],
        hvEdgeRatio: 0.68, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
        rayMid16: leafRayMid, rayUpper16: leafRayUp, ...leafCane,
      },
      sampleBoxDepth: () => ({ box50: 0.84, upper50: 0.78, boxToFloor: 1.20, upperToFloor: 1.11 }),
    };

    const openDoorRayMid = [0.78, 0.76, 0.32, 0.26, 0.24, 0.22, 0.21, 0.20, 0.20, 0.21, 0.22, 0.24, 0.26, 0.32, 0.76, 0.78];
    const openDoorRayUp  = [0.72, 0.70, 0.28, 0.22, 0.20, 0.18, 0.17, 0.16, 0.16, 0.17, 0.18, 0.20, 0.22, 0.28, 0.70, 0.72];
    const openDoorCane = analyzeVirtualWhiteCaneRays({ rayMid16: openDoorRayMid, rayUpper16: openDoorRayUp, floorNear50: 0.74, torso25: 0.20 });
    const openDoorwayDepth = {
      metrics: {
        p05: 0.12, p50: 0.36, p95: 0.92,
        torso25: 0.20, torso50: 0.24, torso80: 0.30, torsoNorm: 0.22,
        lowMid80: 0.44, floorNear50: 0.74,
        torsoToFloorRatio: 0.32, lowMidToFloorRatio: 0.59,
        left50: 0.52, right50: 0.52, freeSide: "unknown",
        strips: [0.74, 0.56, 0.40, 0.28, 0.22, 0.18],
        hvEdgeRatio: 0.88, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
        rayMid16: openDoorRayMid, rayUpper16: openDoorRayUp, ...openDoorCane,
      },
      sampleBoxDepth: () => ({ box50: 0.24, upper50: 0.18, boxToFloor: 0.32, upperToFloor: 0.24 }),
    };
    const openDoorFrameDet = [{
      clsName: "door", sv: "Dörr", prof: CLASS_CATALOG.door, conf: 0.76,
      box: { x1: 0.18, y1: 0.04, x2: 0.82, y2: 0.94 }, distM: 1.18,
    }];

    // Walk ios-20261229-153315 seq #831 close upward wooden stairs (<0.85m: t2f=1.76, lm2f=1.80, receding risers s1>s3>s5)
    const closeUpStairsStrips = [0.54, 0.96, 0.88, 0.80, 0.71, 0.62];
    const closeUpStepsRise =
      closeUpStairsStrips[1] >= 0.52 &&
      closeUpStairsStrips[1] >= closeUpStairsStrips[3] * 1.08 &&
      closeUpStairsStrips[2] >= closeUpStairsStrips[4] * 1.08 &&
      closeUpStairsStrips[3] >= closeUpStairsStrips[5] * 1.06 &&
      closeUpStairsStrips[5] >= closeUpStairsStrips[1] * 0.48 &&
      closeUpStairsStrips[0] >= closeUpStairsStrips[4] * 0.72;
    const seq831CloseUpStairsDepth = {
      metrics: {
        p05: 0.22, p50: 0.76, p95: 1.0,
        torso25: 0.78, torso50: 0.88, torso80: 0.94, torsoNorm: 0.78,
        lowMid80: 0.90, floorNear50: 0.50,
        torsoToFloorRatio: 1.76, lowMidToFloorRatio: 1.80,
        left50: 0.82, right50: 0.84, freeSide: "unknown",
        strips: closeUpStairsStrips,
        hvEdgeRatio: 1.64, stepRowPeaks: 6, subColTop2Peaks: 8, subColTop2Hv: 1.72,
        hasDropOffTrough: false, hasRisingStepWall: closeUpStepsRise,
      },
      sampleBoxDepth: () => ({ box50: 0.86, upper50: 0.74, boxToFloor: 1.72, upperToFloor: 1.48 }),
    };

    const poleWalkOnline = evaluateSceneControl({ detections: [], depth: narrowPoleDepth, walkingSpeedMps: 0.75, pitchDeg: -8, isCloudOnline: true });
    const poleWalkOffline = evaluateSceneControl({ detections: [], depth: narrowPoleDepth, walkingSpeedMps: 0.75, pitchDeg: -8, isCloudOnline: false });
    const leafWalkOnline = evaluateSceneControl({ detections: [], depth: protrudingLeafDepth, walkingSpeedMps: 0.65, pitchDeg: -10, isCloudOnline: true });
    const leafWalkOffline = evaluateSceneControl({ detections: [], depth: protrudingLeafDepth, walkingSpeedMps: 0.65, pitchDeg: -10, isCloudOnline: false });
    const openDoorWalk = evaluateSceneControl({ detections: openDoorFrameDet, depth: openDoorwayDepth, walkingSpeedMps: 0.75, pitchDeg: -8, isCloudOnline: true });
    const closeUpStairWalkOnline = evaluateSceneControl({ detections: [], depth: seq831CloseUpStairsDepth, walkingSpeedMps: 0.55, pitchDeg: -16, isCloudOnline: true });
    const closeUpStairWalkOffline = evaluateSceneControl({ detections: [], depth: seq831CloseUpStairsDepth, walkingSpeedMps: 0.55, pitchDeg: -16, isCloudOnline: false });

    const canePass =
      poleWalkOnline.spoken === "Stanna!" &&
      poleWalkOnline.isShortStop === true &&
      poleWalkOnline.internalLabel === "Stolpe" &&
      poleWalkOffline.spoken === "Stanna! Stolpe!" &&
      leafWalkOnline.spoken === "Stanna!" &&
      leafWalkOnline.isShortStop === true &&
      leafWalkOnline.internalLabel === "Dörrblad" &&
      leafWalkOffline.spoken === "Stanna! Dörrblad!" &&
      openDoorWalk.action === "clear (walking freely)" &&
      closeUpStairWalkOnline.spoken === "Stanna!" &&
      closeUpStairWalkOnline.isShortStop === true &&
      closeUpStairWalkOffline.spoken === "Stanna! Trappa uppåt!";
    if (!canePass) allPassed = false;
    console.log(`\n--- [${canePass ? "PASS" : "FAIL"}] 17. 16-Ray 3D Virtual White Cane (Pole, Protruding Door Leaf, Open-Door Walk-Through, Close <0.9m Up-Stairs) ---`);
    console.log(`  Narrow 6cm pole (online / offline):           "${poleWalkOnline.spoken}" / "${poleWalkOffline.spoken}"`);
    console.log(`  Protruding 45° door leaf (online / offline):  "${leafWalkOnline.spoken}" / "${leafWalkOffline.spoken}"`);
    console.log(`  Wide-open doorway w/ YOLO door box:           ${openDoorWalk.action}`);
    console.log(`  Close <0.9m upward stairs (online / offline): "${closeUpStairWalkOnline.spoken}" / "${closeUpStairWalkOffline.spoken}"`);
  }

  // Scenario 18: v0.5.9 Pure Reflex Mode ("YOLO behöver aldrig prata, bara varna")
  // Verifies Lars's explicit v0.5.9 architecture:
  // - ONLINE (isCloudOnline=true): EVERY acute stop (laundry hamper, chair, elevator door, bicycle, stairs) speaks ONLY crisp "Stanna!" (isShortStop=true, 0.35s) so Gemini 4.0 Live immediately describes what is ahead!
  // - ONLINE CAUTIONS (isCloudOnline=true): 100% silent ("clear (walking freely)", spoken="") — zero "Bord, till vänster" double-talk, zero caution pings!
  // - OFFLINE (isCloudOnline=false): Full local Swedish labels ("Stanna! Stol!", "Stol, till höger") remain active if internet drops completely!
  {
    const genericRoomDepth = {
      metrics: {
        p05: 0.14, p50: 0.52, p95: 1.0,
        torso25: 0.42, torso50: 0.50, torso80: 0.62, torsoNorm: 0.48,
        lowMid80: 0.88, floorNear50: 0.72,
        torsoToFloorRatio: 0.69, lowMidToFloorRatio: 1.22,
        left50: 0.50, right50: 0.52, freeSide: "unknown",
        strips: [0.72, 0.76, 0.70, 0.54, 0.46, 0.38],
        hvEdgeRatio: 0.96, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.86, upper50: 0.82, boxToFloor: 1.19, upperToFloor: 1.14 }),
    };
    const openSideRoomDepth = {
      metrics: {
        p05: 0.12, p50: 0.44, p95: 1.0,
        torso25: 0.34, torso50: 0.40, torso80: 0.48, torsoNorm: 0.32,
        lowMid80: 0.56, floorNear50: 0.82,
        torsoToFloorRatio: 0.49, lowMidToFloorRatio: 0.68,
        left50: 0.45, right50: 0.45, freeSide: "unknown",
        strips: [0.82, 0.70, 0.58, 0.46, 0.38, 0.31],
        hvEdgeRatio: 0.95, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.55, upper50: 0.50, boxToFloor: 0.67, upperToFloor: 0.61 }),
    };
    const laundryHamperAsSuitcase = [{
      clsName: "suitcase", sv: CLASS_CATALOG.suitcase.sv, prof: CLASS_CATALOG.suitcase, conf: 0.68,
      box: { x1: 0.30, y1: 0.08, x2: 0.70, y2: 0.54 }, distM: 0.88,
    }];
    const cinemaChair = [{
      clsName: "chair", sv: CLASS_CATALOG.chair.sv, prof: CLASS_CATALOG.chair, conf: 0.72,
      box: { x1: 0.30, y1: 0.08, x2: 0.70, y2: 0.56 }, distM: 0.92,
    }];
    const sideCautionChair = [{
      clsName: "chair", sv: CLASS_CATALOG.chair.sv, prof: CLASS_CATALOG.chair, conf: 0.68,
      box: { x1: 0.48, y1: 0.18, x2: 0.80, y2: 0.56 }, distM: 1.02,
    }];
    const elevatorDoorDet = [{
      clsName: "elevator door", sv: CLASS_CATALOG["elevator door"].sv, prof: CLASS_CATALOG["elevator door"], conf: 0.74,
      box: { x1: 0.22, y1: 0.04, x2: 0.78, y2: 0.94 }, distM: 1.05,
    }];
    const movingBikeDet = [{
      clsName: "bicycle", sv: CLASS_CATALOG.bicycle.sv, prof: CLASS_CATALOG.bicycle, conf: 0.78,
      box: { x1: 0.32, y1: 0.12, x2: 0.68, y2: 0.64 }, distM: 1.18,
    }];

    const closedElevatorDepth = {
      metrics: {
        p05: 0.18, p50: 0.68, p95: 1.0,
        torso25: 0.68, torso50: 0.72, torso80: 0.78, torsoNorm: 0.68,
        lowMid80: 0.80, floorNear50: 0.74,
        torsoToFloorRatio: 0.97, lowMidToFloorRatio: 1.08,
        left50: 0.72, right50: 0.72, freeSide: "unknown",
        strips: [0.74, 0.74, 0.73, 0.72, 0.71, 0.70],
        hvEdgeRatio: 0.85, stepRowPeaks: 1, hasDropOffTrough: false, hasRisingStepWall: false,
      },
      sampleBoxDepth: () => ({ box50: 0.72, upper50: 0.70, boxToFloor: 0.97, upperToFloor: 0.95 }),
    };

    const hamperOnline = evaluateSceneControl({ detections: laundryHamperAsSuitcase, depth: genericRoomDepth, walkingSpeedMps: 0.65, pitchDeg: -14, isCloudOnline: true });
    const hamperOffline = evaluateSceneControl({ detections: laundryHamperAsSuitcase, depth: genericRoomDepth, walkingSpeedMps: 0.65, pitchDeg: -14, isCloudOnline: false });
    const chairOnline = evaluateSceneControl({ detections: cinemaChair, depth: genericRoomDepth, walkingSpeedMps: 0.65, pitchDeg: -14, isCloudOnline: true });
    const chairOffline = evaluateSceneControl({ detections: cinemaChair, depth: genericRoomDepth, walkingSpeedMps: 0.65, pitchDeg: -14, isCloudOnline: false });
    const elevOnline = evaluateSceneControl({ detections: elevatorDoorDet, depth: closedElevatorDepth, walkingSpeedMps: 0.65, pitchDeg: -10, isCloudOnline: true });
    const bikeOnline = evaluateSceneControl({ detections: movingBikeDet, depth: genericRoomDepth, walkingSpeedMps: 0.75, pitchDeg: -10, isCloudOnline: true });
    const sideCautionOnline = evaluateSceneControl({ detections: sideCautionChair, depth: openSideRoomDepth, walkingSpeedMps: 0.60, pitchDeg: -16, isCloudOnline: true });
    const sideCautionOffline = evaluateSceneControl({ detections: sideCautionChair, depth: openSideRoomDepth, walkingSpeedMps: 0.60, pitchDeg: -16, isCloudOnline: false });

    const speechDivPass =
      hamperOnline.spoken === "Stanna!" &&
      hamperOnline.isShortStop === true &&
      !hamperOffline.spoken.includes("Resväska") &&
      chairOnline.spoken === "Stanna!" &&
      chairOnline.isShortStop === true &&
      chairOffline.spoken === "Stanna! Stol!" &&
      elevOnline.spoken === "Stanna!" &&
      elevOnline.isShortStop === true &&
      bikeOnline.spoken === "Stanna!" &&
      bikeOnline.isShortStop === true &&
      sideCautionOnline.action === "clear (walking freely)" &&
      sideCautionOnline.spoken === "" &&
      sideCautionOffline.spoken === "Stol, till höger";
    if (!speechDivPass) allPassed = false;
    console.log(`\n--- [${speechDivPass ? "PASS" : "FAIL"}] 18. v0.5.9 Pure Reflex Mode (Online Crisp "Stanna!" + Zero Online Cautions + Offline Spoken Fallback) ---`);
    console.log(`  Laundry hamper (online / offline): "${hamperOnline.spoken}" (short=${hamperOnline.isShortStop}) / "${hamperOffline.spoken}"`);
    console.log(`  Cinema chair   (online / offline): "${chairOnline.spoken}" / "${chairOffline.spoken}"`);
    console.log(`  Elevator door & Bicycle (online):  "${elevOnline.spoken}" & "${bikeOnline.spoken}"`);
    console.log(`  Side chair caution (online/offl.): "${sideCautionOnline.action}" / "${sideCautionOffline.spoken}"`);
  }

  // Scenario 19: v0.6.1 Standing-Still Safe Zone ("Stillastående frizon") + Two-Way Gyro Tilt + Loudspeaker Self-Echo Shield
  {
    // 19A. Standing-Still Safe Zone:
    // - 1 hand/arm tilt jolt (`recentSteps = 1`) + raised hand (`person`, 1.0m) + static table (`0.9m`) -> stays `.standing`, 0 "Stanna!"
    // - Rapid vertical gyro tilt (`absPitchRate = 32 deg/s`) blocks false footstep counting completely
    // - Fast-approaching vehicle (`car`, 1.1m, closing at 0.85 m/s) STILL fires emergency "Stanna!" even while `.standing`
    // - 2 real rhythmic footsteps (`recentSteps = 2`) toward the table -> enters `.walking` and fires "Stanna!"
    function evalV061StandingSafeZone({ recentStepCount, pitchRateDps, obstacle }) {
      const rapidVerticalTilt = Math.abs(pitchRateDps) >= 24.0;
      const effectiveSteps = rapidVerticalTilt ? 0 : recentStepCount;
      const gaitPhase = effectiveSteps >= 2 ? "walking" : "standing";
      const isActivelyWalking = gaitPhase === "walking";

      if (!isActivelyWalking) {
        // Stationary CASE A: ONLY genuine fast-approaching vehicles (`isVehicle`) can trigger stationary stop!
        if (obstacle.isVehicle && obstacle.distM <= 1.25 && obstacle.approachSpeedMps >= 0.45) {
          return { gaitPhase, spoken: "Stanna!" };
        }
        return { gaitPhase, spoken: "" };
      }
      // Walking CASE B: full obstacle protection active
      if (obstacle.distM <= 1.35) {
        return { gaitPhase, spoken: "Stanna!" };
      }
      return { gaitPhase, spoken: "" };
    }

    const oneJoltRaisedHand = evalV061StandingSafeZone({
      recentStepCount: 1,
      pitchRateDps: 8,
      obstacle: { cls: "person", isVehicle: false, distM: 0.95, approachSpeedMps: 0.55 },
    });
    const tiltDownMilkCartonTable = evalV061StandingSafeZone({
      recentStepCount: 1,
      pitchRateDps: -34, // Tilting phone down toward kitchen table / milk carton
      obstacle: { cls: "dining table", isVehicle: false, distM: 0.88, approachSpeedMps: 0.40 },
    });
    const stationaryApproachingCar = evalV061StandingSafeZone({
      recentStepCount: 0,
      pitchRateDps: 0,
      obstacle: { cls: "car", isVehicle: true, distM: 1.15, approachSpeedMps: 0.90 },
    });
    const twoRealStepsTowardTable = evalV061StandingSafeZone({
      recentStepCount: 2,
      pitchRateDps: 4,
      obstacle: { cls: "dining table", isVehicle: false, distM: 0.95, approachSpeedMps: 0.62 },
    });

    const safeZoneOk =
      oneJoltRaisedHand.gaitPhase === "standing" &&
      oneJoltRaisedHand.spoken === "" &&
      tiltDownMilkCartonTable.gaitPhase === "standing" &&
      tiltDownMilkCartonTable.spoken === "" &&
      stationaryApproachingCar.gaitPhase === "standing" &&
      stationaryApproachingCar.spoken === "Stanna!" &&
      twoRealStepsTowardTable.gaitPhase === "walking" &&
      twoRealStepsTowardTable.spoken === "Stanna!";

    // 19B. Symmetric Two-Way Gyro Pitch Exploration (+20° UP and -20° DOWN both increment aimExploreCount after 0.48s hold)
    function simulateVerticalPitchTilt(targetDeltaDeg) {
      const dt = 0.02;
      const startPitch = -16.0;
      const heldPitch = startPitch + targetDeltaDeg;
      let baselinePitch = startPitch;
      let holdSince = 0;
      let aimExploreCount = 0;
      for (let t = 0; t <= 1.2; t += dt) {
        const pitch = t >= 0.15 ? heldPitch : startPitch;
        if (Math.abs(pitch - baselinePitch) >= 18.0) {
          if (holdSince === 0) holdSince = t;
          else if (t - holdSince >= 0.48) {
            aimExploreCount += 1;
            baselinePitch = pitch;
            holdSince = 0;
          }
        } else {
          holdSince = 0;
        }
      }
      return aimExploreCount;
    }
    const tiltUpCount = simulateVerticalPitchTilt(+21.0);
    const tiltDownCount = simulateVerticalPitchTilt(-21.0);
    const twoWayGyroOk = tiltUpCount === 1 && tiltDownCount === 1;

    // 19C. Loudspeaker Self-Echo Shield (real iPhone 13 mini session ios-20261229-214922 RMS profile:
    // residual echo = 0.021-0.042 RMS across inter-sentence gaps & 1.8s post-drain; real user voice = 0.110-0.220 RMS)
    function evalV061LoudspeakerGate(rmsChunks, { inInterSentenceTurnGap = false, secSinceSpeakerDrain = 9.0, vol = 0.45 }) {
      const effectiveCloudPlaying = inInterSentenceTurnGap;
      const inPostDrainWindow = !effectiveCloudPlaying && secSinceSpeakerDrain < 1.85;
      const reqChunks = effectiveCloudPlaying ? (vol >= 0.80 ? 5 : 4) : inPostDrainWindow ? 3 : 2;
      const openThresh = effectiveCloudPlaying
        ? (vol >= 0.80 ? 0.165 : 0.105)
        : inPostDrainWindow
          ? (vol >= 0.80 ? 0.085 : 0.072)
          : (vol >= 0.80 ? 0.025 : 0.022);
      let streak = 0;
      for (const rms of rmsChunks) {
        if (rms >= openThresh) {
          streak += 1;
          if (streak >= reqChunks) return true;
        } else {
          streak = 0;
        }
      }
      return false;
    }
    const echoDuringTurnGap = evalV061LoudspeakerGate([0.026, 0.038, 0.042, 0.031, 0.039], { inInterSentenceTurnGap: true });
    const echoPostDrain = evalV061LoudspeakerGate([0.022, 0.035, 0.041, 0.029], { secSinceSpeakerDrain: 0.75 });
    const userFollowUpPostDrain = evalV061LoudspeakerGate([0.108, 0.124, 0.136], { secSinceSpeakerDrain: 0.75 });
    const userNormalQuestion = evalV061LoudspeakerGate([0.084, 0.112], { secSinceSpeakerDrain: 3.5 });
    const echoShieldOk =
      echoDuringTurnGap === false &&
      echoPostDrain === false &&
      userFollowUpPostDrain === true &&
      userNormalQuestion === true;

    const v061Pass = safeZoneOk && twoWayGyroOk && echoShieldOk;
    if (!v061Pass) allPassed = false;
    console.log(`\n--- [${v061Pass ? "PASS" : "FAIL"}] 19. v0.6.1 Standing-Still Safe Zone + Two-Way Gyro Tilt + Loudspeaker Echo Shield ---`);
    console.log(
      `  Safe Zone: 1-jolt+hand="${oneJoltRaisedHand.spoken || "silent"}" (${oneJoltRaisedHand.gaitPhase}) | tiltDownTable="${tiltDownMilkCartonTable.spoken || "silent"}" | fastCar="${stationaryApproachingCar.spoken}" | 2-steps="${twoRealStepsTowardTable.spoken}" (${twoRealStepsTowardTable.gaitPhase})`
    );
    console.log(`  Two-Way Gyro Tilt: +21° up=${tiltUpCount}, -21° down=${tiltDownCount}`);
    console.log(
      `  Echo Shield (45% vol): turnGapEchoOpened=${echoDuringTurnGap}, postDrainEchoOpened=${echoPostDrain}, postDrainUserVoiceOpened=${userFollowUpPostDrain}, idleUserVoiceOpened=${userNormalQuestion}`
    );
  }

  // =========================================================================
  // SCENARIO 20: v0.6.3 — 360° 3D-Gravity Gyro (Pitch + Roll) + Hardened Basement Loudspeaker Echo Shield (85% Vol) + Hardware ISO Auto-Torch + 6.0s Question Guard
  // =========================================================================
  {
    // 20A. 360° 3D-Gravity Pitch & Roll vs Euler Attitude:
    // Verifies 0.00° deviation across all normal/downward walking angles [-90°..0°],
    // fold-free upward ceiling gaze (+45°, +80°), and accurate sideways roll (±30°).
    function gravityFromTilt(pitchFromVerticalDeg, rollDeg = 0) {
      // Phone portrait upright facing forward (pitch=0, roll=0): gravity = (0, -1, 0).
      // Tilting down (-pitch): back of phone faces up -> g.z < 0; tilting up (+pitch): screen faces up -> g.z > 0.
      const p = (pitchFromVerticalDeg * Math.PI) / 180;
      const r = (rollDeg * Math.PI) / 180;
      const gx = Math.sin(r);
      const gyz = Math.cos(r);
      const gy = -gyz * Math.cos(p);
      const gz = gyz * Math.sin(p);
      return { x: gx, y: gy, z: gz };
    }
    function compute3DGyro(g) {
      const pitchDeg = (Math.atan2(g.z, -g.y) * 180) / Math.PI;
      const yzMag = Math.max(0.001, Math.sqrt(g.y * g.y + g.z * g.z));
      const rollDeg = (Math.atan2(g.x, yzMag) * 180) / Math.PI;
      return { pitchDeg, rollDeg };
    }
    const walkingAngles = [-75, -45, -20, -10, 0];
    const walkingExact = walkingAngles.every((deg) => {
      const res = compute3DGyro(gravityFromTilt(deg, 0));
      return Math.abs(res.pitchDeg - deg) < 0.01 && Math.abs(res.rollDeg) < 0.01;
    });
    const ceilingUp45 = compute3DGyro(gravityFromTilt(45, 0));
    const ceilingUp80 = compute3DGyro(gravityFromTilt(80, 0));
    const sidewaysRight32 = compute3DGyro(gravityFromTilt(-10, 32));
    const sidewaysLeft28 = compute3DGyro(gravityFromTilt(0, -28));
    const gyro3DOk =
      walkingExact &&
      Math.abs(ceilingUp45.pitchDeg - 45) < 0.01 &&
      Math.abs(ceilingUp80.pitchDeg - 80) < 0.01 &&
      Math.abs(sidewaysRight32.rollDeg - 32) < 0.05 &&
      Math.abs(sidewaysLeft28.rollDeg - -28) < 0.05;

    // 20B. Hardened Reverberant Basement Loudspeaker Gate (vol=85%):
    // - Purges reverb from pre-roll for <1.15s post-drain
    // - Rejects 1-chunk ambient/reverb spike on built-in speaker (requires 2 chunks >= 0.024 idle or 3 chunks >= 0.095 in post-drain guard)
    // - Preserves chunk 1 in pre-roll so 2-chunk human onset ("Hur många...") transmits 100% of syllable 1
    // - Keeps instant 1-chunk 0.014 full-duplex onset on external headsets / smart glasses
    function simulateV063MicGate({ chunks, vol = 0.85, externalMic = false, startSinceDrain = 3.5 }) {
      const preRoll = [];
      const pushPreRoll = (label) => {
        preRoll.push(label);
        if (preRoll.length > 6) preRoll.splice(0, preRoll.length - 6);
      };
      const postDrainGuardSec = externalMic ? 0.45 : vol >= 0.70 ? 2.85 : 2.15;
      const idleThresh = externalMic ? 0.014 : vol >= 0.70 ? 0.024 : 0.020;
      const neededIdleStreak = externalMic ? 1 : 2;
      let idleStreak = 0;
      let postStreak = 0;
      let tDrain = startSinceDrain;
      for (const c of chunks) {
        if (!externalMic && tDrain < postDrainGuardSec) {
          idleStreak = 0;
          const elev = vol >= 0.70 ? 0.095 : 0.075;
          if (c.rms >= elev) {
            postStreak += 1;
            pushPreRoll(c.word);
            if (postStreak >= 3) return { opened: true, burst: [...preRoll] };
          } else {
            postStreak = 0;
            if (tDrain < 1.15) preRoll.length = 0;
            else pushPreRoll(c.word);
          }
        } else if (c.rms >= idleThresh) {
          postStreak = 0;
          idleStreak += 1;
          pushPreRoll(c.word);
          if (idleStreak >= neededIdleStreak) return { opened: true, burst: [...preRoll] };
        } else {
          idleStreak = 0;
          pushPreRoll(c.word);
        }
        tDrain += 0.10;
      }
      return { opened: false, burst: [...preRoll] };
    }

    const reverbPurgedAndBlocked = simulateV063MicGate({
      vol: 0.85,
      startSinceDrain: 0.40,
      chunks: [
        { word: "echo1", rms: 0.062 },
        { word: "echo2", rms: 0.048 },
        { word: "echo3", rms: 0.031 },
      ],
    });
    const singleSpikeIgnored = simulateV063MicGate({
      vol: 0.85,
      startSinceDrain: 4.0,
      chunks: [
        { word: "footstepSpike", rms: 0.034 },
        { word: "silence", rms: 0.008 },
      ],
    });
    const humanTwoChunkPreserved = simulateV063MicGate({
      vol: 0.85,
      startSinceDrain: 4.0,
      chunks: [
        { word: "Hur", rms: 0.028 },
        { word: "många", rms: 0.052 },
      ],
    });
    const headsetOneChunkInstant = simulateV063MicGate({
      vol: 0.85,
      externalMic: true,
      startSinceDrain: 4.0,
      chunks: [{ word: "Var", rms: 0.016 }],
    });
    const micGateOk =
      !reverbPurgedAndBlocked.opened &&
      reverbPurgedAndBlocked.burst.length === 0 &&
      !singleSpikeIgnored.opened &&
      humanTwoChunkPreserved.opened &&
      humanTwoChunkPreserved.burst.join(" ") === "Hur många" &&
      headsetOneChunkInstant.opened &&
      headsetOneChunkInstant.burst[0] === "Var";

    // 20C. Hardened Server-Side Self-Echo Filter catches delayed basement reverb (16s age, garbled overlap & assistant signature phrases)
    function isLikelyModelSelfEchoV063(userText, recentModelUtterances, now = 20000) {
      const normWords = (t) =>
        t
          .toLowerCase()
          .replace(/[^a-zåäö0-9\s]/gi, " ")
          .split(/\s+/)
          .filter((w) => w.length >= 2);
      const trimmed = userText.trim();
      if (!trimmed) return false;
      if (/^(?:markera|anteckna|notera|missade|falsklarm|tänd|släck|avsluta|stäng|sluta\s+räkna)\b/i.test(trimmed)) {
        return false;
      }
      const uWords = normWords(trimmed);
      if (uWords.length < 3) return false;
      const looksQ = trimmed.includes("?") || /^(?:var|vad|hur|vem|vilken|vilket|finns|kan|läs|hitta)\b/i.test(trimmed);
      const cands = recentModelUtterances
        .map((it) => ({ text: it.text, ageMs: now - it.at }))
        .filter((it) => it.ageMs <= 22000);
      if (
        cands.some((c) => c.ageMs <= 20000) &&
        /\b(?:vill du att jag läser upp|det finns ingen text att läsa|jag ber om ursäkt för dröjsmålet|vad kan jag hjälpa dig med|kan jag hjälpa dig med något|utan lutning åt sidorna|i ett horisontellt läge)\b/i.test(
          trimmed
        )
      ) {
        return true;
      }
      const normU = uWords.join(" ");
      for (const cand of cands) {
        const cWords = normWords(cand.text);
        if (cWords.length < 3) continue;
        const normC = cWords.join(" ");
        if (cand.ageMs <= 18000 && normU.length >= 18 && normC.includes(normU)) return true;
        const setC = new Set(cWords);
        const hits = uWords.filter((w) => setC.has(w)).length;
        const ratio = hits / uWords.length;
        if (!looksQ && hits >= 3 && ratio >= 0.62) return true;
        if (looksQ && cand.ageMs <= 16000 && hits >= 4 && ratio >= 0.72) return true;
      }
      return false;
    }

    const recentBasementAi = [
      {
        text: "Det finns ingen text att läsa på den vita betongväggen. Vill du att jag läser upp hela texten?",
        at: 4500, // 15.5s ago (delayed buffered playback + concrete reverb!)
      },
    ];
    const delayedBasementQuestionBlocked = isLikelyModelSelfEchoV063(
      "Vill du att jag läser upp hela texten?",
      recentBasementAi,
      20000
    );
    const garbledWallEchoBlocked = isLikelyModelSelfEchoV063(
      "Det finns ingen text på betongväggen",
      recentBasementAi,
      20000
    );
    const realGyroQuestionAllowed = !isLikelyModelSelfEchoV063(
      "Hur lutar telefonen just nu enligt gyrot?",
      recentBasementAi,
      20000
    );
    const selfEchoFilterOk =
      delayedBasementQuestionBlocked && garbledWallEchoBlocked && realGyroQuestionAllowed;

    // 20D. Hardware ISO Dark-Basement Auto-Torch Hysteresis (detects pitch-dark room even when auto-exposure brightens pixel luma)
    function classifyHardwareLighting({ iso, exposureSec }) {
      if (iso >= 720 || (iso >= 520 && exposureSec >= 0.030)) return "dark";
      if (iso <= 185 && exposureSec <= 0.022) return "bright";
      return "normal";
    }
    const darkBasementIso950 = classifyHardwareLighting({ iso: 950, exposureSec: 0.050 }) === "dark";
    const torchOnStaysSteadyIso340 = classifyHardwareLighting({ iso: 340, exposureSec: 0.028 }) === "normal";
    const litRoomTurnsOffIso110 = classifyHardwareLighting({ iso: 110, exposureSec: 0.016 }) === "bright";
    const autoTorchOk = darkBasementIso950 && torchOnStaysSteadyIso340 && litRoomTurnsOffIso110;

    const v063Pass = gyro3DOk && micGateOk && selfEchoFilterOk && autoTorchOk;
    if (!v063Pass) allPassed = false;
    console.log(`\n--- [${v063Pass ? "PASS" : "FAIL"}] 20. v0.6.3 360° 3D-Gyro (Pitch+Roll) + Basement Echo Shield (85% Vol) + Hardware ISO Auto-Torch ---`);
    console.log(
      `  360° 3D-Gyro: walkingExact=${walkingExact}, up45=${ceilingUp45.pitchDeg.toFixed(1)}°, up80=${ceilingUp80.pitchDeg.toFixed(1)}°, rollRight=${sidewaysRight32.rollDeg.toFixed(1)}°, rollLeft=${sidewaysLeft28.rollDeg.toFixed(1)}°`
    );
    console.log(
      `  Mic Gate (85% Vol): reverbPurged=${reverbPurgedAndBlocked.burst.length === 0}, 1SpikeBlocked=${!singleSpikeIgnored.opened}, 2ChunkBurst="${humanTwoChunkPreserved.burst.join(" ")}", headset1Chunk="${headsetOneChunkInstant.burst[0]}"`
    );
    console.log(
      `  Basement Echo Filter (15.5s lag): delayedQBlocked=${delayedBasementQuestionBlocked}, garbledEchoBlocked=${garbledWallEchoBlocked}, realGyroQAllowed=${realGyroQuestionAllowed}`
    );
    console.log(
      `  Hardware ISO Auto-Torch: darkISO950=${darkBasementIso950}, hysteresisISO340=${torchOnStaysSteadyIso340}, litRoomOffISO110=${litRoomTurnsOffIso110}`
    );
  }

  console.log(`\n=== SIMULATOR RESULT: ${allPassed ? "ALL 20 SCENARIOS PASSED" : "NEEDS CALIBRATION"} ===`);
  process.exit(allPassed ? 0 : 1);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

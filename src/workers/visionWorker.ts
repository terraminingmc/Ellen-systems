import * as ort from "onnxruntime-web/all";

export type VisionBackend = "webgpu" | "webgl" | "wasm";
export type DepthFreeSide = "left" | "right" | "unknown";

export interface WorkerRawBox {
  classId: number;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DepthFrameMetrics {
  p05: number;
  p50: number;
  p95: number;
  torso25: number;
  torso50: number;
  torso80: number;
  torsoNorm: number;
  lowMid80: number;
  floorNear50: number;
  torsoToFloorRatio: number;
  lowMidToFloorRatio: number;
  left50: number;
  right50: number;
  freeSide: DepthFreeSide;
  strips: [number, number, number, number, number, number];
  hvEdgeRatio: number;
  stepRowPeaks: number;
  hasDropOffTrough: boolean;
  hasRisingStepWall: boolean;
}

export type VisionWorkerInMessage =
  | { type: "init"; origin: string }
  | {
      type: "detect_rgba";
      rgba: ArrayBuffer;
      padX: number;
      padY: number;
      drawW: number;
      drawH: number;
      timestamp: number;
    }
  | {
      type: "estimate_depth_rgba";
      rgba: ArrayBuffer;
      timestamp: number;
    }
  | { type: "dispose" };

export type VisionWorkerOutMessage =
  | { type: "status"; stage: string }
  | { type: "progress"; model: "yolo" | "depth"; ratio: number; stage: string }
  | { type: "yolo_ready"; backend: VisionBackend; loadMs: number; warmupMs: number }
  | { type: "yolo_error"; message: string }
  | { type: "yolo_frame_error"; message: string }
  | { type: "depth_ready"; backend: VisionBackend; loadMs: number; warmupMs: number }
  | { type: "depth_unavailable"; message: string }
  | {
      type: "detections";
      boxes: WorkerRawBox[];
      inferenceMs: number;
      preprocessMs: number;
      postprocessMs: number;
      timestamp: number;
    }
  | {
      type: "depth";
      metrics: DepthFrameMetrics;
      inferenceMs: number;
      preprocessMs: number;
      postprocessMs: number;
      timestamp: number;
    }
  | { type: "busy_skip"; timestamp: number };

const YOLO_SIZE = 320;
const DEPTH_SIZE = 256;

const CLASS_MIN_CONF: Record<number, number> = {
  0: 0.56, // person
  1: 0.44, // bicycle
  2: 0.44, // car
  3: 0.44, // motorcycle
  5: 0.44, // bus
  7: 0.44, // truck
  10: 0.38, // fire hydrant
  11: 0.40, // stop sign
  12: 0.38, // parking meter
  13: 0.37, // bench
  16: 0.45, // dog
  17: 0.48, // horse
  24: 0.40, // backpack
  25: 0.42, // umbrella
  28: 0.40, // suitcase
  36: 0.44, // skateboard / scooter
  56: 0.40, // chair
  57: 0.38, // couch / armchair
  58: 0.42, // potted plant
  59: 0.42, // bed (paired with 3D-depth open-floor guard in ControlLayer to reject floor rugs)
  60: 0.36, // dining table
  61: 0.56, // toilet (raised so dressers/cabinets aren't misclassified)
  62: 0.48, // tv
  69: 0.45, // oven
  71: 0.38, // sink / kitchen counter basin
  72: 0.56, // refrigerator (raised so white door panels/frames aren't misclassified)
};

const ALLOWED_CLASS_IDS = Object.keys(CLASS_MIN_CONF).map(Number);

// Single shared ONNX Runtime Web instance inside ONE worker (halves WASM + WebGPU RAM vs two workers!)
let yoloSession: ort.InferenceSession | null = null;
let yoloBackend: VisionBackend | null = null;
let yoloInputName = "images";
let yoloOutputName = "output0";

let depthSession: ort.InferenceSession | null = null;
let depthBackend: VisionBackend | null = null;
let depthInputName = "input_image";
let depthOutputName = "output_depth";
let depthInitAttempted = false;

let initializing = false;
let gpuQueueBusy = false;

const yoloInputData = new Float32Array(3 * YOLO_SIZE * YOLO_SIZE);
const depthInputData = new Float32Array(3 * DEPTH_SIZE * DEPTH_SIZE);
const depthScratch = new Float32Array(DEPTH_SIZE * DEPTH_SIZE);

function postOut(msg: VisionWorkerOutMessage) {
  (self as unknown as { postMessage: (data: VisionWorkerOutMessage) => void }).postMessage(msg);
}

function computeIoU(a: WorkerRawBox, b: WorkerRawBox): number {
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

function runClassNms(boxes: WorkerRawBox[], iouThreshold = 0.48): WorkerRawBox[] {
  if (boxes.length <= 1) return boxes;
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: WorkerRawBox[] = [];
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

function quantileFromScratch(count: number, q: number): number {
  if (count <= 0) return 0;
  const sub = depthScratch.subarray(0, count);
  sub.sort();
  const idx = Math.min(count - 1, Math.max(0, Math.floor(q * (count - 1))));
  return sub[idx];
}

function sampleRegionQuantile(
  depth: Float32Array,
  nx1: number,
  ny1: number,
  nx2: number,
  ny2: number,
  q: number,
  step = 2
): number {
  const xStart = Math.max(0, Math.min(DEPTH_SIZE - 1, Math.floor(nx1 * DEPTH_SIZE)));
  const xEnd = Math.max(xStart + 1, Math.min(DEPTH_SIZE, Math.ceil(nx2 * DEPTH_SIZE)));
  const yStart = Math.max(0, Math.min(DEPTH_SIZE - 1, Math.floor(ny1 * DEPTH_SIZE)));
  const yEnd = Math.max(yStart + 1, Math.min(DEPTH_SIZE, Math.ceil(ny2 * DEPTH_SIZE)));

  let count = 0;
  for (let y = yStart; y < yEnd; y += step) {
    const rowOff = y * DEPTH_SIZE;
    for (let x = xStart; x < xEnd; x += step) {
      const val = depth[rowOff + x];
      if (Number.isFinite(val)) {
        depthScratch[count++] = val;
      }
    }
  }
  return quantileFromScratch(count, q);
}

async function createAndWarmupSession(
  modelBuffer: Uint8Array,
  backend: VisionBackend,
  inputTensor: Float32Array,
  size: number,
  fallbackInputName: string
): Promise<{ sess: ort.InferenceSession; warmupMs: number }> {
  const sess = await ort.InferenceSession.create(modelBuffer, {
    executionProviders: [backend],
    graphOptimizationLevel: "all",
  });
  const inName = sess.inputNames[0] ?? fallbackInputName;
  const disposeOutputs = (out: Record<string, ort.Tensor>) => {
    for (const key of Object.keys(out)) {
      try {
        out[key]?.dispose();
      } catch {
        // Ignore dispose error
      }
    }
  };
  const warmup1 = new ort.Tensor("float32", inputTensor, [1, 3, size, size]);
  const t0 = performance.now();
  const out1 = await sess.run({ [inName]: warmup1 });
  let warmupMs = Math.round(performance.now() - t0);
  disposeOutputs(out1);

  // On iOS Safari WebGPU, the 1st run compiles Metal shaders (can spike to 1.5–2.8s while real inference is ~85ms).
  // Always time a 2nd steady-state pass on WebGPU so cold shader compilation never disables 3D depth!
  if (backend === "webgpu") {
    const warmup2 = new ort.Tensor("float32", inputTensor, [1, 3, size, size]);
    const t1 = performance.now();
    const out2 = await sess.run({ [inName]: warmup2 });
    warmupMs = Math.round(performance.now() - t1);
    disposeOutputs(out2);
  }
  return { sess, warmupMs };
}

async function waitForGpuIdle(maxWaitMs = 3000): Promise<void> {
  const deadline = performance.now() + maxWaitMs;
  while (gpuQueueBusy && performance.now() < deadline) {
    await new Promise((r) => setTimeout(r, 20));
  }
}

const MODEL_CACHE_NAME = "ledsagare-onnx-models-v1";

async function fetchModelWithProgress(
  url: string,
  model: "yolo" | "depth",
  stagePrefix: string,
  expectedFallbackBytes: number,
  minValidBytes: number
): Promise<Uint8Array> {
  postOut({ type: "progress", model, ratio: 0.04, stage: `${stagePrefix}...` });

  // 1. Check persistent browser Cache API first (turns 70–116s cold downloads into ~100ms instant local reads on iOS Safari)
  let modelCache: Cache | null = null;
  try {
    if (typeof caches !== "undefined") {
      modelCache = await caches.open(MODEL_CACHE_NAME);
      const cachedResp = await modelCache.match(url);
      if (cachedResp && cachedResp.ok) {
        const cachedBuf = new Uint8Array(await cachedResp.arrayBuffer());
        if (cachedBuf.byteLength >= minValidBytes) {
          postOut({ type: "progress", model, ratio: 0.78, stage: `${stagePrefix} (sparad i telefonen)` });
          return cachedBuf;
        }
      }
    }
  } catch {
    modelCache = null;
  }

  // 2. Network fetch with live byte-level progress
  const resp = await fetch(url, { cache: "force-cache" });
  if (!resp.ok) {
    throw new Error(`${stagePrefix} misslyckades (HTTP ${resp.status})`);
  }
  const contentLength = Number(resp.headers.get("content-length") || 0) || expectedFallbackBytes;
  let out: Uint8Array;
  if (!resp.body || typeof resp.body.getReader !== "function") {
    out = new Uint8Array(await resp.arrayBuffer());
  } else {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    let lastEmitAt = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        chunks.push(value);
        received += value.byteLength;
        const now = performance.now();
        if (now - lastEmitAt >= 120) {
          lastEmitAt = now;
          const dlFrac = Math.min(1, received / Math.max(1, contentLength));
          const pct = Math.min(99, Math.round(dlFrac * 100));
          postOut({
            type: "progress",
            model,
            ratio: Number((0.04 + dlFrac * 0.74).toFixed(3)),
            stage: `${stagePrefix} (${pct} %)`,
          });
        }
      }
    }

    out = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.byteLength;
    }
  }

  if (out.byteLength < minValidBytes) {
    throw new Error(`${stagePrefix} blev ofullständig (${out.byteLength} bytes)`);
  }

  // 3. Persist downloaded ONNX binary in Cache API so future walks start in seconds
  if (modelCache) {
    try {
      const cachePayload = new Uint8Array(out.byteLength);
      cachePayload.set(out);
      await modelCache.put(
        url,
        new Response(cachePayload.buffer, {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(out.byteLength),
          },
        })
      );
    } catch {
      // Non-fatal if browser storage quota is full
    }
  }

  postOut({ type: "progress", model, ratio: 0.78, stage: `${stagePrefix} klar` });
  return out;
}

async function initDepthModel(
  cleanOrigin: string,
  prefetchedBufferPromise?: Promise<Uint8Array | null>
) {
  if (depthSession && depthBackend) {
    postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djupmodell klar" });
    postOut({ type: "depth_ready", backend: depthBackend, loadMs: 0, warmupMs: 0 });
    return;
  }
  if (depthInitAttempted) return;
  depthInitAttempted = true;

  const tStart = performance.now();
  try {
    // Only accept fast hardware-accelerated WebGPU depth (never 1500ms WASM CPU which starves YOLO)
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djup ej tillgängligt" });
      postOut({
        type: "depth_unavailable",
        message: "WebGPU saknas — kör YOLO + lokal trapp-/väggvakt utan 3D-djup",
      });
      return;
    }

    postOut({ type: "status", stage: "Hämtar lokal 3D-djupmodell..." });
    const prefetched = prefetchedBufferPromise ? await prefetchedBufferPromise : null;
    const modelBuffer =
      prefetched ??
      (await fetchModelWithProgress(
        `${cleanOrigin}/api/models/midas_v21_small_256.onnx`,
        "depth",
        "Laddar ner 3D-djupmodell",
        33_500_000,
        20_000_000
      ));

    // CRITICAL: Acquire gpuQueueBusy so MiDaS create/warmup NEVER overlaps yoloSession.run() ("Session mismatch")
    await waitForGpuIdle(3000);
    gpuQueueBusy = true;
    try {
      postOut({ type: "status", stage: "Initierar 3D-djup (WEBGPU)..." });
      postOut({ type: "progress", model: "depth", ratio: 0.88, stage: "Värmer upp 3D-djupmodell..." });
      const created = await createAndWarmupSession(
        modelBuffer,
        "webgpu",
        depthInputData,
        DEPTH_SIZE,
        "input_image"
      );
      if (created.warmupMs > 450) {
        try {
          await created.sess.release();
        } catch {
          // Ignore release error
        }
        postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djup ej aktivt" });
        postOut({
          type: "depth_unavailable",
          message: `3D-djup för långsamt (${created.warmupMs} ms) — fortsätter med YOLO + lokal trappvakt`,
        });
        return;
      }
      depthSession = created.sess;
      depthBackend = "webgpu";
      depthInputName = depthSession.inputNames[0] ?? "input_image";
      depthOutputName = depthSession.outputNames[0] ?? "output_depth";
      const loadMs = Math.round(performance.now() - tStart);
      postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djupmodell klar" });
      postOut({ type: "depth_ready", backend: "webgpu", loadMs, warmupMs: created.warmupMs });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djup ej aktivt" });
      postOut({
        type: "depth_unavailable",
        message: `3D-djup WebGPU avstängt (fortsätter med YOLO + lokal trappvakt): ${msg}`,
      });
    } finally {
      gpuQueueBusy = false;
    }
  } catch (err) {
    postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djup ej aktivt" });
    postOut({
      type: "depth_unavailable",
      message: err instanceof Error ? err.message : "3D-djup kunde inte laddas",
    });
  }
}

async function initModels(origin: string) {
  const cleanOrigin = origin.replace(/\/+$/, "");

  if (yoloSession && yoloBackend) {
    postOut({ type: "progress", model: "yolo", ratio: 1, stage: "Hinderdetektering klar" });
    postOut({ type: "yolo_ready", backend: yoloBackend, loadMs: 0, warmupMs: 0 });
    if (depthSession && depthBackend) {
      postOut({ type: "progress", model: "depth", ratio: 1, stage: "3D-djupmodell klar" });
      postOut({ type: "depth_ready", backend: depthBackend, loadMs: 0, warmupMs: 0 });
    } else if (!depthInitAttempted) {
      await initDepthModel(cleanOrigin);
    }
    return;
  }
  if (initializing) return;
  initializing = true;

  const tStart = performance.now();
  try {
    ort.env.wasm.wasmPaths = `${cleanOrigin}/api/ort/`;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;

    // Kick off BOTH downloads (or instant Cache API reads) in parallel to cut cold start nearly in half!
    postOut({ type: "status", stage: "Hämtar YOLO11n och 3D-djupmodell..." });
    const depthBufferPromise: Promise<Uint8Array | null> | undefined = hasWebGpu
      ? fetchModelWithProgress(
          `${cleanOrigin}/api/models/midas_v21_small_256.onnx`,
          "depth",
          "Laddar ner 3D-djupmodell",
          33_500_000,
          20_000_000
        ).catch(() => null)
      : undefined;

    const modelBuffer = await fetchModelWithProgress(
      `${cleanOrigin}/api/models/yolo11n_320.onnx`,
      "yolo",
      "Laddar ner hinderdetektering",
      11_000_000,
      5_000_000
    );

    const candidates: VisionBackend[] = [];
    if (hasWebGpu) {
      candidates.push("webgpu");
    }
    candidates.push("webgl", "wasm");

    const errors: string[] = [];
    let loaded = false;
    for (const backend of candidates) {
      try {
        postOut({ type: "status", stage: `Initierar YOLO (${backend.toUpperCase()})...` });
        postOut({ type: "progress", model: "yolo", ratio: 0.88, stage: "Värmer upp hinderdetektering..." });
        const created = await createAndWarmupSession(
          modelBuffer,
          backend,
          yoloInputData,
          YOLO_SIZE,
          "images"
        );
        yoloSession = created.sess;
        yoloBackend = backend;
        yoloInputName = yoloSession.inputNames[0] ?? "images";
        yoloOutputName = yoloSession.outputNames[0] ?? "output0";
        const loadMs = Math.round(performance.now() - tStart);
        postOut({ type: "progress", model: "yolo", ratio: 1, stage: "Hinderdetektering klar" });
        postOut({ type: "yolo_ready", backend, loadMs, warmupMs: created.warmupMs });
        loaded = true;
        break;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${backend}: ${msg}`);
      }
    }

    if (!loaded) {
      throw new Error(`Ingen YOLO-backend fungerade (${errors.join(" | ")})`);
    }

    // Warm up 3D Depth cleanly inside the SAME worker & WebGPU device (buffer already downloaded in parallel!)
    await initDepthModel(cleanOrigin, depthBufferPromise);
  } catch (err) {
    postOut({
      type: "yolo_error",
      message: err instanceof Error ? err.message : "Vision worker init failed",
    });
  } finally {
    initializing = false;
  }
}

async function runYolo(
  rgba: Uint8ClampedArray,
  padX: number,
  padY: number,
  drawW: number,
  drawH: number,
  timestamp: number
) {
  if (!yoloSession) return;
  const tPre0 = performance.now();
  const planeSize = YOLO_SIZE * YOLO_SIZE;
  const inv255 = 1 / 255;
  for (let i = 0; i < planeSize; i += 1) {
    const p = i * 4;
    yoloInputData[i] = rgba[p] * inv255;
    yoloInputData[planeSize + i] = rgba[p + 1] * inv255;
    yoloInputData[planeSize * 2 + i] = rgba[p + 2] * inv255;
  }
  const preprocessMs = Math.round(performance.now() - tPre0);

  let outputs: Record<string, ort.Tensor> | null = null;
  const rawBoxes: WorkerRawBox[] = [];
  const tInf0 = performance.now();
  let inferenceMs = 0;
  let postprocessMs = 0;

  try {
    const tensor = new ort.Tensor("float32", yoloInputData, [1, 3, YOLO_SIZE, YOLO_SIZE]);
    outputs = await yoloSession.run({ [yoloInputName]: tensor });
    inferenceMs = Math.round(performance.now() - tInf0);

    const tPost0 = performance.now();
    const outTensor = outputs[yoloOutputName];
    const outData = outTensor.data as Float32Array;
    const numBoxes = outTensor.dims[2] ?? 2100;
    const safeDrawW = Math.max(1, drawW);
    const safeDrawH = Math.max(1, drawH);

    for (let b = 0; b < numBoxes; b += 1) {
      let bestClass = -1;
      let bestScore = 0.34;
      for (let idx = 0; idx < ALLOWED_CLASS_IDS.length; idx += 1) {
        const c = ALLOWED_CLASS_IDS[idx];
        const score = outData[(4 + c) * numBoxes + b];
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }
      if (bestClass < 0) continue;
      const minConf = CLASS_MIN_CONF[bestClass];
      if (minConf === undefined || bestScore < minConf) continue;

      const cx = outData[b];
      const cy = outData[numBoxes + b];
      const w = outData[2 * numBoxes + b];
      const h = outData[3 * numBoxes + b];

      const x1 = Math.max(0, Math.min(1, (cx - w * 0.5 - padX) / safeDrawW));
      const y1 = Math.max(0, Math.min(1, (cy - h * 0.5 - padY) / safeDrawH));
      const x2 = Math.max(0, Math.min(1, (cx + w * 0.5 - padX) / safeDrawW));
      const y2 = Math.max(0, Math.min(1, (cy + h * 0.5 - padY) / safeDrawH));
      const bw = x2 - x1;
      const bh = y2 - y1;
      if (bw < 0.035 || bh < 0.05) continue;

      if (bestClass === 0) {
        const area = bw * bh;
        const aspectHOverW = bh / Math.max(0.01, bw);
        const looksLikeOwnLapOrBottomArm = y2 >= 0.94 && y1 >= 0.38 && aspectHOverW < 1.05;
        const looksLikeOutstretchedEdgeArm =
          y1 >= 0.28 && (x2 >= 0.97 || x1 <= 0.03) && aspectHOverW < 1.15 && bw >= 0.35;
        const looksLikeFullFrameShadow = area > 0.82 && bestScore < 0.86;
        if (looksLikeOwnLapOrBottomArm || looksLikeOutstretchedEdgeArm || looksLikeFullFrameShadow) {
          continue;
        }
        let minLuma = 255;
        let maxLuma = 0;
        let chromaSum = 0;
        let samples = 0;
        for (let gy = 0; gy < 4; gy += 1) {
          const py = Math.min(
            YOLO_SIZE - 1,
            Math.max(0, Math.round(padY + (y1 + (gy + 0.5) * 0.25 * bh) * safeDrawH))
          );
          for (let gx = 0; gx < 4; gx += 1) {
            const px = Math.min(
              YOLO_SIZE - 1,
              Math.max(0, Math.round(padX + (x1 + (gx + 0.5) * 0.25 * bw) * safeDrawW))
            );
            const idx4 = (py * YOLO_SIZE + px) * 4;
            const r = rgba[idx4];
            const g = rgba[idx4 + 1];
            const bVal = rgba[idx4 + 2];
            const luma = 0.299 * r + 0.587 * g + 0.114 * bVal;
            if (luma < minLuma) minLuma = luma;
            if (luma > maxLuma) maxLuma = luma;
            chromaSum += Math.max(r, g, bVal) - Math.min(r, g, bVal);
            samples += 1;
          }
        }
        const avgChroma = samples > 0 ? chromaSum / samples : 99;
        const lumaRange = maxLuma - minLuma;
        if (avgChroma < 11 && lumaRange < 44 && bestScore < 0.92) {
          continue;
        }
      }

      rawBoxes.push({ classId: bestClass, confidence: bestScore, x1, y1, x2, y2 });
    }

    const boxes = runClassNms(rawBoxes, 0.48);
    postprocessMs = Math.round(performance.now() - tPost0);
    postOut({
      type: "detections",
      boxes,
      inferenceMs,
      preprocessMs,
      postprocessMs,
      timestamp,
    });
  } catch (err) {
    // Non-fatal frame error: NEVER permanently disable YOLO on a transient inference hiccup
    postOut({
      type: "yolo_frame_error",
      message: err instanceof Error ? err.message : "YOLO inferensfel",
    });
  } finally {
    if (outputs) {
      for (const key of Object.keys(outputs)) {
        try {
          outputs[key]?.dispose();
        } catch {
          // Ignore dispose error
        }
      }
    }
  }
}

async function runDepth(rgba: Uint8ClampedArray, timestamp: number) {
  if (!depthSession) return;
  const tPre0 = performance.now();
  const planeSize = DEPTH_SIZE * DEPTH_SIZE;
  const inv255 = 1 / 255;

  for (let i = 0; i < planeSize; i += 1) {
    const p = i * 4;
    depthInputData[i] = rgba[p] * inv255;
    depthInputData[planeSize + i] = rgba[p + 1] * inv255;
    depthInputData[planeSize * 2 + i] = rgba[p + 2] * inv255;
  }
  const preprocessMs = Math.round(performance.now() - tPre0);

  let outputs: Record<string, ort.Tensor> | null = null;
  const tInf0 = performance.now();
  let inferenceMs = 0;
  let postprocessMs = 0;

  try {
    const tensor = new ort.Tensor("float32", depthInputData, [1, 3, DEPTH_SIZE, DEPTH_SIZE]);
    outputs = await depthSession.run({ [depthInputName]: tensor });
    inferenceMs = Math.round(performance.now() - tInf0);

    const tPost0 = performance.now();
    const outTensor = outputs[depthOutputName];
    const depth = outTensor.data as Float32Array;

    // Exclude the bottom 18% of the frame (y > 0.82) where a chest-held phone can catch the user's
    // shirt/coat/lanyard 5 cm from the lens, which otherwise hijacks p95 and floorNear50 and blinds
    // 3D depth against plain white refrigerators/walls straight ahead.
    const validBottomY = Math.floor(0.82 * DEPTH_SIZE);
    let gCount = 0;
    for (let y = Math.floor(0.04 * DEPTH_SIZE); y < validBottomY; y += 3) {
      const rowOff = y * DEPTH_SIZE;
      for (let x = 0; x < DEPTH_SIZE; x += 3) {
        const val = depth[rowOff + x];
        if (Number.isFinite(val)) {
          depthScratch[gCount++] = val;
        }
      }
    }
    const gSub = depthScratch.subarray(0, gCount);
    gSub.sort();
    const p05 = gCount > 0 ? gSub[Math.floor(0.05 * (gCount - 1))] : 0;
    const p50 = gCount > 0 ? gSub[Math.floor(0.5 * (gCount - 1))] : 0;
    const p95 = gCount > 0 ? gSub[Math.floor(0.95 * (gCount - 1))] : 1;
    const span = Math.max(1, p95 - p05);

    // Tighter center corridor [0.36..0.64, 0.30..0.64] avoids doorway lintels & side jambs;
    // torso25 (most-open quarter) lets ControlLayer distinguish an open doorway from a solid wall!
    const torso25 = sampleRegionQuantile(depth, 0.38, 0.32, 0.62, 0.62, 0.25, 2);
    const torso50 = sampleRegionQuantile(depth, 0.36, 0.30, 0.64, 0.64, 0.5, 2);
    const torso80 = sampleRegionQuantile(depth, 0.36, 0.30, 0.64, 0.64, 0.8, 2);
    const lowMid80 = sampleRegionQuantile(depth, 0.34, 0.46, 0.66, 0.72, 0.8, 2);
    const floorNear50 = sampleRegionQuantile(depth, 0.30, 0.68, 0.70, 0.82, 0.5, 2);
    const left50 = sampleRegionQuantile(depth, 0.06, 0.24, 0.30, 0.70, 0.5, 2);
    const right50 = sampleRegionQuantile(depth, 0.70, 0.24, 0.94, 0.70, 0.5, 2);

    // Bigger MiDaS value = CLOSER (blocked); smaller value = FARTHER (open)
    const freeSide: DepthFreeSide =
      left50 < right50 * 0.86 ? "left" : right50 < left50 * 0.86 ? "right" : "unknown";

    const torsoNorm = Math.max(0, Math.min(1, (torso80 - p05) / span));
    const torsoToFloorRatio = torso50 / Math.max(1, floorNear50);
    const lowMidToFloorRatio = lowMid80 / Math.max(1, floorNear50);

    const s0 = sampleRegionQuantile(depth, 0.30, 0.73, 0.70, 0.82, 0.5, 2);
    const s1 = sampleRegionQuantile(depth, 0.30, 0.64, 0.70, 0.73, 0.5, 2);
    const s2 = sampleRegionQuantile(depth, 0.30, 0.55, 0.70, 0.64, 0.5, 2);
    const s3 = sampleRegionQuantile(depth, 0.30, 0.46, 0.70, 0.55, 0.5, 2);
    const s4 = sampleRegionQuantile(depth, 0.30, 0.37, 0.70, 0.46, 0.5, 2);
    const s5 = sampleRegionQuantile(depth, 0.30, 0.28, 0.70, 0.37, 0.5, 2);
    const strips: [number, number, number, number, number, number] = [
      Math.round(s0),
      Math.round(s1),
      Math.round(s2),
      Math.round(s3),
      Math.round(s4),
      Math.round(s5),
    ];

    const ex1 = Math.floor(0.26 * DEPTH_SIZE);
    const ex2 = Math.ceil(0.74 * DEPTH_SIZE);
    const ey1 = Math.floor(0.46 * DEPTH_SIZE);
    const ey2 = Math.ceil(0.88 * DEPTH_SIZE);
    let hEdge = 0;
    let vEdge = 0;
    const rowMeans: number[] = [];
    for (let y = ey1; y < ey2; y += 2) {
      const rowUp = (y - 2) * DEPTH_SIZE;
      const rowCur = y * DEPTH_SIZE;
      const rowDn = (y + 2) * DEPTH_SIZE;
      let rowLumaSum = 0;
      let rowLumaCount = 0;
      for (let x = ex1; x < ex2; x += 2) {
        const iUp = (rowUp + x) * 4;
        const iCur = (rowCur + x) * 4;
        const iDn = (rowDn + x) * 4;
        const iLt = (rowCur + x - 2) * 4;
        const iRt = (rowCur + x + 2) * 4;
        const lUp = 0.299 * rgba[iUp] + 0.587 * rgba[iUp + 1] + 0.114 * rgba[iUp + 2];
        const lCur = 0.299 * rgba[iCur] + 0.587 * rgba[iCur + 1] + 0.114 * rgba[iCur + 2];
        const lDn = 0.299 * rgba[iDn] + 0.587 * rgba[iDn + 1] + 0.114 * rgba[iDn + 2];
        const lLt = 0.299 * rgba[iLt] + 0.587 * rgba[iLt + 1] + 0.114 * rgba[iLt + 2];
        const lRt = 0.299 * rgba[iRt] + 0.587 * rgba[iRt + 1] + 0.114 * rgba[iRt + 2];
        hEdge += Math.abs(lDn - lUp);
        vEdge += Math.abs(lRt - lLt);
        rowLumaSum += lCur;
        rowLumaCount += 1;
      }
      rowMeans.push(rowLumaCount > 0 ? rowLumaSum / rowLumaCount : 0);
    }
    const hvEdgeRatio = Number((hEdge / Math.max(1, vEdge)).toFixed(2));

    const meanRowLuma =
      rowMeans.length > 0
        ? rowMeans.reduce((acc, v) => acc + v, 0) / rowMeans.length
        : 90;
    // Brightness-adaptive step tread threshold: stays at 11 in bright rooms (zero kitchen counter spam),
    // adapts smoothly down to 4.5 in dim basement stairwells so dark wooden treads are still detected!
    const minPeakGrad = Math.max(4.5, Math.min(11, meanRowLuma * 0.12));

    let stepRowPeaks = 0;
    let lastPeakIdx = -10;
    for (let k = 1; k < rowMeans.length - 1; k += 1) {
      const grad = Math.abs(rowMeans[k + 1] - rowMeans[k - 1]);
      if (grad >= minPeakGrad && k - lastPeakIdx >= 2) {
        const prevGrad = k >= 2 ? Math.abs(rowMeans[k] - rowMeans[k - 2]) : 0;
        const nextGrad = k + 2 < rowMeans.length ? Math.abs(rowMeans[k + 2] - rowMeans[k]) : 0;
        if (grad >= prevGrad && grad >= nextGrad) {
          stepRowPeaks += 1;
          lastPeakIdx = k;
        }
      }
    }

    const midValley = Math.min(s2, s3, s4);
    // Strict downward-stairwell geometry: ALWAYS require repeated horizontal step treads (stepRowPeaks >= 4)
    // and strong horizontal-over-vertical edge dominance (hvEdgeRatio >= 1.65) so flat hallways, doorways,
    // rugs, rooms, and outdoor sidewalks NEVER trigger false "Trappa nedåt" beeps!
    const hasStepDownPastS1 = s1 >= s0 * 0.72 && midValley <= s1 * 0.88;
    const hasDeepStairwellValley =
      s0 >= 230 &&
      hasStepDownPastS1 &&
      midValley <= s0 * 0.70 &&
      s2 <= s0 * 0.82 &&
      s5 >= midValley * 1.40 &&
      torso50 >= floorNear50 * 0.92 &&
      hvEdgeRatio >= 1.65 &&
      stepRowPeaks >= 4;
    const hasEdgeStairwellTrough =
      hasDeepStairwellValley ||
      (s0 >= 220 &&
        hasStepDownPastS1 &&
        midValley <= s0 * 0.76 &&
        s2 <= s0 * 0.84 &&
        s5 >= midValley * 1.38 &&
        torso50 >= floorNear50 * 0.95 &&
        hvEdgeRatio >= 1.75 &&
        stepRowPeaks >= 4);
    // 2) Approaching deep stairwell trough (deep valley at s3/s4 + bounce at s5 + clear step treads)
    const hasApproachStairwellTrough =
      s0 >= 260 &&
      stepRowPeaks >= 4 &&
      ((s3 <= s0 * 0.34 && s4 <= s0 * 0.26 && s5 >= s4 * 1.22 && hvEdgeRatio >= 1.70) ||
        (s3 <= s0 * 0.26 && s4 <= s0 * 0.16 && s5 >= s4 && hvEdgeRatio >= 1.75));
    // 3) Steep near-foot drop into descending steps (must have real horizontal step edges, never flat receding floor)
    const hasNearFootCliffDrop =
      s0 >= 340 &&
      s1 >= s0 * 0.58 &&
      s2 <= s1 * 0.46 &&
      s3 <= s1 * 0.34 &&
      hvEdgeRatio >= 1.75 &&
      stepRowPeaks >= 4;
    const hasDropOffTrough =
      hasEdgeStairwellTrough || hasApproachStairwellTrough || hasNearFootCliffDrop;

    // MiDaS inverse depth going UP stairs: stairs rise into the mid/upper frame (t2f in 0.38..0.72, s5 >= 0.34*s0,
    // torsoNorm >= 0.26) with horizontal tread dominance (2.05 in dim stairwells, 2.55 in bright rooms)
    // — catches dim basement stairs while cleanly rejecting bright kitchen counters & dining tables!
    const upHvMin = meanRowLuma < 75 ? 2.05 : 2.55;
    const hasRisingStepWall =
      !hasDropOffTrough &&
      s0 >= 250 &&
      s0 > s3 * 1.30 &&
      s5 >= s0 * 0.34 &&
      torsoNorm >= 0.26 &&
      torsoToFloorRatio >= 0.38 &&
      torsoToFloorRatio <= 0.72 &&
      hvEdgeRatio >= upHvMin &&
      stepRowPeaks >= 4;

    postprocessMs = Math.round(performance.now() - tPost0);
    postOut({
      type: "depth",
      metrics: {
        p05: Math.round(p05),
        p50: Math.round(p50),
        p95: Math.round(p95),
        torso25: Math.round(torso25),
        torso50: Math.round(torso50),
        torso80: Math.round(torso80),
        torsoNorm: Number(torsoNorm.toFixed(2)),
        lowMid80: Math.round(lowMid80),
        floorNear50: Math.round(floorNear50),
        torsoToFloorRatio: Number(torsoToFloorRatio.toFixed(2)),
        lowMidToFloorRatio: Number(lowMidToFloorRatio.toFixed(2)),
        left50: Math.round(left50),
        right50: Math.round(right50),
        freeSide,
        strips,
        hvEdgeRatio,
        stepRowPeaks,
        hasDropOffTrough,
        hasRisingStepWall,
      },
      inferenceMs,
      preprocessMs,
      postprocessMs,
      timestamp,
    });
  } catch (err) {
    // Never kill YOLO if a depth frame fails — just log depth unavailability cleanly
    postOut({
      type: "depth_unavailable",
      message: err instanceof Error ? err.message : "Djupinferens misslyckades",
    });
    depthSession = null;
    depthBackend = null;
  } finally {
    if (outputs) {
      for (const key of Object.keys(outputs)) {
        try {
          outputs[key]?.dispose();
        } catch {
          // Ignore dispose error
        }
      }
    }
  }
}

self.onmessage = async (event: MessageEvent<VisionWorkerInMessage>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === "init") {
    await initModels(msg.origin);
    return;
  }

  if (msg.type === "dispose") {
    if (depthSession) {
      try {
        await depthSession.release();
      } catch {
        // Ignore
      }
      depthSession = null;
      depthBackend = null;
      depthInitAttempted = false;
    }
    if (yoloSession) {
      try {
        await yoloSession.release();
      } catch {
        // Ignore
      }
      yoloSession = null;
      yoloBackend = null;
    }
    return;
  }

  if (msg.type === "detect_rgba") {
    if (!yoloSession || gpuQueueBusy) {
      postOut({ type: "busy_skip", timestamp: msg.timestamp });
      return;
    }
    gpuQueueBusy = true;
    try {
      const rgba = new Uint8ClampedArray(msg.rgba);
      await runYolo(rgba, msg.padX, msg.padY, msg.drawW, msg.drawH, msg.timestamp);
    } finally {
      gpuQueueBusy = false;
    }
    return;
  }

  if (msg.type === "estimate_depth_rgba") {
    if (!depthSession || gpuQueueBusy) {
      postOut({ type: "busy_skip", timestamp: msg.timestamp });
      return;
    }
    gpuQueueBusy = true;
    try {
      const rgba = new Uint8ClampedArray(msg.rgba);
      await runDepth(rgba, msg.timestamp);
    } finally {
      gpuQueueBusy = false;
    }
  }
};

import { useCallback, useEffect, useRef, useState } from "react";
import { APP_BUILD_ID } from "../buildInfo";
import {
  analyzePcm16VoicePacket,
  createMicWorkletBlobUrl,
  createSilentPcm16Packet,
  float32ToPcm16BinaryPacket,
  pcm24kBinaryToFloat32,
  playFarewellMelody,
  playReadyMelody,
  playStairsDownWarning,
} from "../utils/audioPcm";
import { RoomChangeDetector } from "../utils/roomChangeDetector";
import {
  requestDeviceMotionPermission,
  WalkingGaitDetector,
} from "../utils/walkingGaitDetector";
import { ControlLayer, type ControlDecision } from "../utils/controlLayer";
import type { MotionTelemetry } from "../utils/walkingGaitDetector";
import {
  buildCautionPhrase,
  buildOfflineStopPhrase,
  cancelLocalSpeech,
  speakLocalSwedish,
} from "../utils/localVoiceAlerts";
import type {
  DepthFrameMetrics,
  VisionBackend,
  VisionWorkerOutMessage,
} from "../workers/visionWorker";
import {
  captureCompactSnapshotDataUrl,
  localWalkRecorder,
} from "../utils/localWalkLogStore";

export type GuideStatus = "idle" | "connecting" | "calibrating" | "active" | "reconnecting";
export type StartupStage =
  | "idle"
  | "connecting"
  | "describing"
  | "downloading"
  | "countdown"
  | "active";

export interface GroundedLink {
  title: string;
  url: string;
  snippet?: string;
}

export interface StepOneGuideState {
  status: GuideStatus;
  startupStage: StartupStage;
  startupProgress: number;
  startupProgressLabel: string;
  countdownNumber: number | null;
  justUnlocked: boolean;
  isSpeaking: boolean;
  latestText: string;
  groundedSources: GroundedLink[];
  error: string | null;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  start: () => Promise<void>;
  stop: () => void;
  describeNow: () => void;
}

const FRAME_MAX_WIDTH = 512;
const FRAME_JPEG_QUALITY = 0.68;
const ROOM_SAMPLE_MS = 300;
const ROOM_COOLDOWN_MS = 4800;
const WALK_AHEAD_COOLDOWN_MS = 3600;
const WALK_AHEAD_POST_SPEECH_GAP_MS = 2200;
const TURN_COOLDOWN_MS = 2800;
const TURN_POST_SPEECH_GAP_MS = 1500;
const NEW_ROOM_POST_SPEECH_GAP_MS = 1400;
const STATIONARY_DWELL_FOR_NEW_ROOM_MS = 350;
const MIC_RMS_OPEN = 0.064;
const MIC_SPEECH_RMS_OPEN = 0.042;
const MIC_RMS_HOLD = 0.032;
const MIC_SPEECH_RMS_HOLD = 0.020;
const MIC_SPEECH_TAIL_MS = 2350;
const MIC_HANGOVER_MS = 680;
const MIC_TRAIL_SILENCE_MS = 550;
const YOLO_INPUT_SIZE = 320;
const DEPTH_INPUT_SIZE = 256;
const YOLO_WATCHDOG_MS = 1000;
const YOLO_MIN_INTERVAL_WALK_MS = 85;
const YOLO_MIN_INTERVAL_IDLE_MS = 280;
const DEPTH_MIN_INTERVAL_WALK_MS = 420;
const DEPTH_MIN_INTERVAL_IDLE_MS = 1800;
const DEPTH_LOG_INTERVAL_MS = 4000;
const VISION_INFLIGHT_TIMEOUT_MS = 2500;
// Auto-flashlight (torch) hysteresis — ONLY for genuinely dark spaces (avoids overheating iPhone 13 mini indoors)
const TORCH_ON_LUMA = 28;
const TORCH_OFF_LUMA = 88;
const TORCH_ON_STREAK = 6; // ~1.8s genuine darkness before torch turns on
const TORCH_OFF_STREAK = 10; // ~3.0s normal light before turning off
const TORCH_MIN_SWITCH_MS = 7000;

const YOLO_TELEMETRY_INTERVAL_MS = 2000;

function postYoloTelemetry(payload: Record<string, unknown>): void {
  const sid = typeof payload.sessionId === "string" ? payload.sessionId : null;
  if (!sid) return;
  const evName = `yolo_${String(payload.event || "sample").slice(0, 32)}`;
  localWalkRecorder.recordEvent(sid, "client", evName, payload);
  try {
    void fetch("/api/telemetry/yolo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      keepalive: true,
    }).catch(() => {});
  } catch {
    // Ignore network telemetry errors — local safety never depends on network
  }
}

function postWalkEvent(
  sessionId: string | null,
  event: string,
  data: Record<string, unknown> = {},
  snapshotJpegBase64?: string
): void {
  if (!sessionId) return;
  const enrichedData: Record<string, unknown> =
    "clientAt" in data ? data : { ...data, clientAt: Date.now() };
  localWalkRecorder.recordEvent(sessionId, "client", event, enrichedData, snapshotJpegBase64);
  try {
    void fetch("/api/walk-log/event", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sessionId,
        event,
        data: enrichedData,
        snapshotJpegBase64,
      }),
      keepalive: true,
    }).catch(() => {});
  } catch {
    // Never let logging interfere with local navigation
  }
}

export function useStepOneGuide(): StepOneGuideState {
  const [status, setStatus] = useState<GuideStatus>("idle");
  const [startupStage, setStartupStage] = useState<StartupStage>("idle");
  const [startupProgress, setStartupProgress] = useState(0);
  const [startupProgressLabel, setStartupProgressLabel] = useState("");
  const [countdownNumber, setCountdownNumber] = useState<number | null>(null);
  const [justUnlocked, setJustUnlocked] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [latestText, setLatestText] = useState("");
  const [groundedSources, setGroundedSources] = useState<GroundedLink[]>([]);
  const [error, setError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const inputAudioCtxRef = useRef<AudioContext | null>(null);
  const outputAudioCtxRef = useRef<AudioContext | null>(null);
  const micWorkletNodeRef = useRef<AudioWorkletNode | null>(null);
  const micProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const micWorkletUrlRef = useRef<string | null>(null);
  const activeSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const playbackGainRef = useRef<GainNode | null>(null);
  const nextPlayTimeRef = useRef<number>(0);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const roomDetectorRef = useRef<RoomChangeDetector | null>(null);
  const gaitDetectorRef = useRef<WalkingGaitDetector | null>(null);
  const controlLayerRef = useRef<ControlLayer | null>(null);
  const yoloWorkerRef = useRef<Worker | null>(null);
  const yoloReadyRef = useRef(false);
  const yoloFailedRef = useRef(false);
  const yoloBackendRef = useRef<VisionBackend | null>(null);
  const yoloLoadMsRef = useRef(0);
  const depthReadyRef = useRef(false);
  const depthFailedRef = useRef(false);
  const depthLoadMsRef = useRef(0);
  const depthBackendRef = useRef<VisionBackend | null>(null);
  const depthCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const depthLastDispatchAtRef = useRef(0);
  const lastDepthLogAtRef = useRef(0);
  const latestDepthMetricsRef = useRef<DepthFrameMetrics | null>(null);
  const latestRawBoxesRef = useRef<
    Array<{ c: number; conf: number; b: [number, number, number, number] }>
  >([]);
  const lastNearMissSnapAtRef = useRef(0);
  const lastCloudSnapAtRef = useRef(0);
  const lastCloudHoldbackLogAtRef = useRef(0);
  const minuteBucketStartRef = useRef(0);
  const minuteIndexRef = useRef(0);
  const minuteYoloFramesRef = useRef(0);
  const minuteTotalMsRef = useRef<number[]>([]);
  const minuteInfMsRef = useRef<number[]>([]);
  const minuteDepthInfMsRef = useRef<number[]>([]);
  const yoloInFlightRef = useRef(false);
  const yoloInFlightSinceRef = useRef(0);
  const yoloLastDispatchAtRef = useRef(0);
  const yoloNextTimerRef = useRef<number | null>(null);
  const yoloRafRef = useRef<number | null>(null);
  const yoloCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const yoloFrameTimesRef = useRef<number[]>([]);
  const yoloTotalMsWindowRef = useRef<number[]>([]);
  const yoloPreMsWindowRef = useRef<number[]>([]);
  const yoloInfMsWindowRef = useRef<number[]>([]);
  const yoloPostMsWindowRef = useRef<number[]>([]);
  const yoloWorstMsRef = useRef(0);
  const lastMetricsPushAtRef = useRef(0);
  const stannaRawBytesRef = useRef<ArrayBuffer | null>(null);
  const stannaBufferRef = useRef<AudioBuffer | null>(null);
  const welcomeRawBytesRef = useRef<ArrayBuffer | null>(null);
  const loadingModelsRawBytesRef = useRef<ArrayBuffer | null>(null);
  const countdownRawBytesRef = useRef<ArrayBuffer | null>(null);
  const countdownYoloOnlyRawBytesRef = useRef<ArrayBuffer | null>(null);
  const welcomeSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const countdownSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const countdownTimerRef = useRef<number | null>(null);
  const sampleTimerRef = useRef<number | null>(null);
  const yoloInitTimerRef = useRef<number | null>(null);
  const yoloTimerRef = useRef<number | null>(null);
  const yoloFollowupTimerRef = useRef<number | null>(null);
  const pendingCloudPromptTimerRef = useRef<number | null>(null);
  const cloudReplyWatchdogRef = useRef<number | null>(null);
  const startupUnlockTimerRef = useRef<number | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const wakeLockRef = useRef<{ release: () => Promise<void> } | null>(null);
  const walkSessionIdRef = useRef<string | null>(null);
  const walkStartedAtRef = useRef<number>(0);
  const inFlightFramePromiseRef = useRef<Promise<boolean> | null>(null);

  const runningRef = useRef(false);
  const startupLockedRef = useRef(false);
  const startupTurnCompleteRef = useRef(false);
  const cameraReadyRef = useRef(false);
  const liveReadyRef = useRef(false);
  const localModelsReadyAtRef = useRef(0);
  const liveReadyWaitTimerRef = useRef<number | null>(null);
  const yoloProgressRef = useRef(0);
  const depthProgressRef = useRef(0);
  const modelStageTextRef = useRef("Förbereder hinderdetektering...");
  const countdownStepTimersRef = useRef<number[]>([]);
  const justUnlockedTimerRef = useRef<number | null>(null);
  const welcomePlayingRef = useRef(false);
  const welcomeSpokenRef = useRef(false);
  const countdownPlayingRef = useRef(false);
  const loadingPromptSpokenRef = useRef(false);
  const startupStartedAtRef = useRef(0);
  const cameraStartedAtRef = useRef(0);
  const isSpeakingRef = useRef(false);
  const lastAudioPacketAtRef = useRef(0);
  const lastTurnEndedAtRef = useRef(0);
  const awaitingCloudReplyUntilRef = useRef(0);
  const cloudAudioEndAtRef = useRef(0);
  const localSpeechUntilRef = useRef(0);
  const muteIncomingAudioUntilRef = useRef(0);
  const lastRoomSentAtRef = useRef(0);
  const lastYoloAfterStopAtRef = useRef(0);
  const lastManualDescribeAtRef = useRef(0);
  const lastUserVoiceAtRef = useRef(0);
  const lastFrameSentAtRef = useRef(0);
  const stationarySinceRef = useRef(0);
  const hadWalkedSinceAnchorRef = useRef(false);
  const staleWalkStreakRef = useRef(0);
  const walkDriftStreakRef = useRef(0);
  const micMutedUntilRef = useRef(0);
  const micGateOpenUntilRef = useRef(0);
  const micTrailUntilRef = useRef(0);
  const micStreamOpenRef = useRef(false);
  const micLoudStreakRef = useRef(0);
  const micPrerollRef = useRef<(Uint8Array<ArrayBuffer> | ArrayBuffer)[]>([]);
  const pendingEndAfterSpeechRef = useRef(false);
  const currentTurnTextRef = useRef("");
  const encodingFrameRef = useRef(false);
  const torchSupportedRef = useRef(false);
  const torchOnRef = useRef(false);
  const torchBusyRef = useRef(false);
  const torchDarkStreakRef = useRef(0);
  const torchBrightStreakRef = useRef(0);
  const torchLastChangedAtRef = useRef(0);
  const latestAvgLumaRef = useRef<number | null>(null);
  const lastLocalStairsDownToneAtRef = useRef(0);
  const geoWatchIdRef = useRef<number | null>(null);
  const latestGeoRef = useRef<{
    latitude: number;
    longitude: number;
    accuracyMeters: number;
    headingDeg: number | null;
  } | null>(null);

  const setCameraTorch = useCallback(async (nextOn: boolean, avgLuma: number, reason: string) => {
    if (!torchSupportedRef.current || torchBusyRef.current) return;
    if (torchOnRef.current === nextOn && reason !== "teardown") return;
    const videoTrack = mediaStreamRef.current?.getVideoTracks()[0];
    if (!videoTrack || videoTrack.readyState !== "live") return;
    torchBusyRef.current = true;
    try {
      await videoTrack.applyConstraints({
        advanced: [{ torch: nextOn } as MediaTrackConstraintSet],
      });
      torchOnRef.current = nextOn;
      torchLastChangedAtRef.current = Date.now();
      torchDarkStreakRef.current = 0;
      torchBrightStreakRef.current = 0;
      postWalkEvent(walkSessionIdRef.current, "torch_changed", {
        on: nextOn,
        avgLuma,
        reason,
        success: true,
      });
    } catch (err) {
      // If Safari rejects torch constraints at runtime, stop retrying every tick
      if (nextOn) {
        torchSupportedRef.current = false;
      }
      postWalkEvent(walkSessionIdRef.current, "torch_changed", {
        on: nextOn,
        avgLuma,
        reason,
        success: false,
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      torchBusyRef.current = false;
    }
  }, []);

  // Pre-warm audio & ONNX model HTTP caches immediately on page load (before user even taps Start)
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const [stannaRes, countdownRes, countdownYoloRes] = await Promise.all([
          fetch("/api/alerts/stanna.wav", { cache: "force-cache" }).catch(() => null),
          fetch("/api/alerts/countdown.wav", { cache: "force-cache" }).catch(() => null),
          fetch("/api/alerts/countdown_yolo_only.wav", { cache: "force-cache" }).catch(() => null),
        ]);
        if (!cancelled && stannaRes?.ok) {
          stannaRawBytesRef.current = await stannaRes.arrayBuffer();
        }
        if (!cancelled && countdownRes?.ok) {
          countdownRawBytesRef.current = await countdownRes.arrayBuffer();
        }
        if (!cancelled && countdownYoloRes?.ok) {
          countdownYoloOnlyRawBytesRef.current = await countdownYoloRes.arrayBuffer();
        }
      } catch {
        // Non-fatal pre-warm failure
      }
      // Start compiling YOLO11n + MiDaS WebGPU shaders in the background right on page load
      // so the first bedroom table/bed are already protected the moment the user taps Start!
      if (!cancelled) {
        initYoloWorkerRef.current(true);
      }
    })();
    // Warn gently if opened inside Google App (GSA) or social in-app browsers on iOS where WebGPU & cache are throttled
    try {
      const ua = navigator.userAgent || "";
      if (/iPhone|iPad/i.test(ua) && /\bGSA\/|FBAN|FBAV|Instagram/i.test(ua)) {
        setLatestText(
          "Tips: Öppna gärna länken i Safari (tryck på kompassikonen) för snabbast hindervarning och 3D-djup."
        );
      }
    } catch {
      // Ignore UA detection errors
    }
    return () => {
      cancelled = true;
    };
  }, []);

  const clearCountdownStepTimers = useCallback(() => {
    for (const id of countdownStepTimersRef.current) {
      window.clearTimeout(id);
    }
    countdownStepTimersRef.current = [];
  }, []);

  const recomputeStartupProgress = useCallback(() => {
    const camPct = cameraReadyRef.current ? 10 : 0;
    const livePct = liveReadyRef.current ? 10 : 0;
    const yoloFrac = yoloReadyRef.current ? 1 : Math.max(0, Math.min(1, yoloProgressRef.current));
    const depthFrac =
      depthReadyRef.current || depthFailedRef.current
        ? 1
        : Math.max(0, Math.min(1, depthProgressRef.current));
    const total = Math.min(
      100,
      camPct + livePct + Math.round(yoloFrac * 40) + Math.round(depthFrac * 40)
    );
    setStartupProgress(total);

    if (countdownPlayingRef.current) {
      setStartupProgressLabel("100 % laddat — räknar ner 3, 2, 1");
    } else if (!cameraReadyRef.current) {
      setStartupProgressLabel("Startar kamera och sensorer...");
    } else if (!yoloReadyRef.current) {
      setStartupProgressLabel(modelStageTextRef.current || "Laddar ner hinderdetektering...");
    } else if (!depthReadyRef.current && !depthFailedRef.current) {
      setStartupProgressLabel(modelStageTextRef.current || "Laddar ner 3D-djupmodell...");
    } else if (!liveReadyRef.current) {
      setStartupProgressLabel("Ansluter röst och bild...");
    } else {
      setStartupProgressLabel("100 % klart — startar nedräkning...");
    }
  }, []);

  const triggerInitialCloudDescriptionRef = useRef<() => void>(() => {});

  const finishStartupCalibration = useCallback((reason: string) => {
    if (!startupLockedRef.current || !runningRef.current) return;
    startupLockedRef.current = false;
    startupTurnCompleteRef.current = false;
    welcomePlayingRef.current = false;
    countdownPlayingRef.current = false;
    loadingPromptSpokenRef.current = false;
    clearCountdownStepTimers();
    if (startupUnlockTimerRef.current !== null) {
      window.clearTimeout(startupUnlockTimerRef.current);
      startupUnlockTimerRef.current = null;
    }
    if (countdownTimerRef.current !== null) {
      window.clearTimeout(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    const now = Date.now();
    roomDetectorRef.current?.markDescribed(videoRef.current);
    gaitDetectorRef.current?.finishStartupCalibration();
    controlLayerRef.current?.reset();
    hadWalkedSinceAnchorRef.current = false;
    staleWalkStreakRef.current = 0;
    walkDriftStreakRef.current = 0;
    lastRoomSentAtRef.current = now;
    lastTurnEndedAtRef.current = now;
    minuteBucketStartRef.current = now;
    minuteIndexRef.current = 0;
    minuteYoloFramesRef.current = 0;
    minuteTotalMsRef.current = [];
    minuteInfMsRef.current = [];
    minuteDepthInfMsRef.current = [];
    micMutedUntilRef.current = Math.max(micMutedUntilRef.current, now + 850);
    if (reason !== "reconnect_ready") {
      playReadyMelody(outputAudioCtxRef.current);
    }
    const telemetry = gaitDetectorRef.current?.getTelemetry();
    postWalkEvent(walkSessionIdRef.current, "startup_calibration_complete", {
      reason,
      durationMs: startupStartedAtRef.current > 0 ? now - startupStartedAtRef.current : 0,
      yoloReady: yoloReadyRef.current,
      depthReady: depthReadyRef.current,
      depthFailed: depthFailedRef.current,
      yoloLoadMs: yoloLoadMsRef.current,
      depthLoadMs: depthLoadMsRef.current,
      yoloBackend: yoloBackendRef.current,
      depthBackend: depthBackendRef.current,
      hasImu: Boolean(telemetry?.hasImu),
      pitchDeg: telemetry?.cameraPitchDeg ?? null,
    });
    setStartupProgress(100);
    setCountdownNumber(0);
    setStartupStage("active");
    setStatus("active");
    setJustUnlocked(true);
    if (justUnlockedTimerRef.current !== null) {
      window.clearTimeout(justUnlockedTimerRef.current);
    }
    justUnlockedTimerRef.current = window.setTimeout(() => {
      justUnlockedTimerRef.current = null;
      setJustUnlocked(false);
    }, 3500);
    if (yoloReadyRef.current) {
      dispatchNextYoloFrameRef.current();
    }
    // Only now — after 100% load + countdown unlock — let Gemini 4 Live speak its first concise overview
    if (reason !== "reconnect_ready") {
      window.setTimeout(() => {
        triggerInitialCloudDescriptionRef.current();
      }, 280);
    }
  }, [clearCountdownStepTimers]);

  const finishStartupCalibrationRef = useRef(finishStartupCalibration);
  finishStartupCalibrationRef.current = finishStartupCalibration;

  const playStartupClip = useCallback(
    async (
      rawRef: React.MutableRefObject<ArrayBuffer | null>,
      url: string,
      fallbackText: string,
      onDone?: () => void
    ): Promise<void> => {
      const outCtx = outputAudioCtxRef.current;
      let finished = false;
      const doneOnce = () => {
        if (finished) return;
        finished = true;
        onDone?.();
      };

      if (outCtx && outCtx.state !== "closed") {
        try {
          let raw = rawRef.current;
          if (!raw) {
            const resp = await Promise.race([
              fetch(url, { cache: "force-cache" }).catch(() => null),
              new Promise<null>((resolve) => window.setTimeout(() => resolve(null), 2200)),
            ]);
            if (resp && resp.ok) {
              raw = await resp.arrayBuffer();
              rawRef.current = raw;
            }
          }
          if (raw && runningRef.current && outputAudioCtxRef.current === outCtx && (outCtx.state as AudioContextState) !== "closed") {
            if (outCtx.state === "suspended") {
              void outCtx.resume().catch(() => {});
            }
            const decoded = await outCtx.decodeAudioData(raw.slice(0));
            if (!runningRef.current || outputAudioCtxRef.current !== outCtx) {
              doneOnce();
              return;
            }
            const src = outCtx.createBufferSource();
            src.buffer = decoded;
            const gain = outCtx.createGain();
            gain.gain.setValueAtTime(1.0, outCtx.currentTime);
            src.connect(gain);
            gain.connect(outCtx.destination);
            countdownSourceRef.current = src;
            const durMs = Math.round(decoded.duration * 1000);
            localSpeechUntilRef.current = Math.max(localSpeechUntilRef.current, Date.now() + durMs + 350);
            micMutedUntilRef.current = Math.max(micMutedUntilRef.current, Date.now() + durMs + MIC_SPEECH_TAIL_MS);
            src.onended = () => {
              if (countdownSourceRef.current === src) {
                countdownSourceRef.current = null;
              }
              try {
                src.disconnect();
                gain.disconnect();
              } catch {
                // Ignore
              }
              doneOnce();
            };
            if (countdownTimerRef.current !== null) {
              window.clearTimeout(countdownTimerRef.current);
            }
            countdownTimerRef.current = window.setTimeout(doneOnce, durMs + 1200);
            src.start(outCtx.currentTime + 0.04);
            return;
          }
        } catch {
          // Fall back cleanly to Swedish speechSynthesis below
        }
      }

      const estMs = Math.max(2600, Math.min(7500, fallbackText.length * 72));
      localSpeechUntilRef.current = Math.max(localSpeechUntilRef.current, Date.now() + estMs);
      micMutedUntilRef.current = Math.max(micMutedUntilRef.current, Date.now() + estMs + MIC_SPEECH_TAIL_MS);
      speakLocalSwedish(fallbackText, false);
      if (countdownTimerRef.current !== null) {
        window.clearTimeout(countdownTimerRef.current);
      }
      countdownTimerRef.current = window.setTimeout(doneOnce, estMs);
    },
    []
  );

  const maybeFinishStartupCalibration = useCallback(
    (reason: string) => {
      if (!startupLockedRef.current || !runningRef.current || countdownPlayingRef.current) return;

      // If YOLO itself failed completely, stop honestly rather than letting the user walk unprotected
      if (yoloFailedRef.current) {
        setError("Hinderdetekteringen kunde inte startas. Ladda om sidan och försök igen.");
        teardownRef.current(false);
        return;
      }

      const localModelsReady =
        cameraReadyRef.current &&
        yoloReadyRef.current &&
        (depthReadyRef.current || depthFailedRef.current);

      if (!localModelsReady) {
        recomputeStartupProgress();
        setStartupStage("downloading");
        return;
      }

      // Wait briefly (up to 4s) for Gemini Live WebSocket so the 3-2-1 countdown starts with
      // BOTH local protection and cloud voice 100% ready. If genuinely offline, still start after 4s!
      const nowMs = Date.now();
      if (!liveReadyRef.current) {
        if (localModelsReadyAtRef.current === 0) {
          localModelsReadyAtRef.current = nowMs;
          if (liveReadyWaitTimerRef.current !== null) {
            window.clearTimeout(liveReadyWaitTimerRef.current);
          }
          liveReadyWaitTimerRef.current = window.setTimeout(() => {
            liveReadyWaitTimerRef.current = null;
            maybeFinishStartupCalibrationRef.current("live_wait_timeout");
          }, 4000);
        }
        if (nowMs - localModelsReadyAtRef.current < 3900) {
          recomputeStartupProgress();
          setStartupProgressLabel("Ansluter röstguide...");
          setStartupStage("downloading");
          return;
        }
      }

      if (liveReadyWaitTimerRef.current !== null) {
        window.clearTimeout(liveReadyWaitTimerRef.current);
        liveReadyWaitTimerRef.current = null;
      }

      // All required models (YOLO + 3D depth, or honest fallback if depth unsupported) are 100% ready -> run countdown!
      countdownPlayingRef.current = true;
      setStartupProgress(100);
      setStartupProgressLabel("100 % laddat — räknar ner 3, 2, 1");
      setStartupStage("countdown");
      clearCountdownStepTimers();
      const fullReady = depthReadyRef.current;
      const offsetMs = fullReady ? 0 : 2800;
      setCountdownNumber(3);
      countdownStepTimersRef.current.push(
        window.setTimeout(() => {
          if (countdownPlayingRef.current) setCountdownNumber(2);
        }, offsetMs + 1250),
        window.setTimeout(() => {
          if (countdownPlayingRef.current) setCountdownNumber(1);
        }, offsetMs + 2500)
      );
      const countdownText = fullReady
        ? "Tre. Två. Ett. Allt är klart. Du kan börja gå."
        : "Djupmodellen kunde inte laddas, men hinderdetekteringen är klar. Tre. Två. Ett. Du kan börja gå.";
      setLatestText("");
      postWalkEvent(walkSessionIdRef.current, "startup_countdown_started", {
        reason,
        yoloReady: yoloReadyRef.current,
        depthReady: depthReadyRef.current,
        depthFailed: depthFailedRef.current,
        liveReady: liveReadyRef.current,
        elapsedMs: startupStartedAtRef.current > 0 ? Date.now() - startupStartedAtRef.current : 0,
      });

      // Quietly prime Gemini Live with 1–2 fresh frames during the 3-2-1 countdown (zero speech yet!)
      if (liveReadyRef.current) {
        void sendVideoFrameRef.current();
        countdownStepTimersRef.current.push(
          window.setTimeout(() => {
            if (runningRef.current) {
              void sendVideoFrameRef.current();
            }
          }, 1400)
        );
      }

      void playStartupClip(
        fullReady ? countdownRawBytesRef : countdownYoloOnlyRawBytesRef,
        fullReady ? "/api/alerts/countdown.wav" : "/api/alerts/countdown_yolo_only.wav",
        countdownText,
        () => {
          finishStartupCalibrationRef.current(`countdown_${reason}`);
        }
      );
    },
    [clearCountdownStepTimers, playStartupClip, recomputeStartupProgress]
  );

  const maybeFinishStartupCalibrationRef = useRef(maybeFinishStartupCalibration);
  maybeFinishStartupCalibrationRef.current = maybeFinishStartupCalibration;

  const stopPlayback = useCallback(() => {
    const ctx = outputAudioCtxRef.current;
    const oldSources = Array.from(activeSourcesRef.current);
    activeSourcesRef.current.clear();

    const oldGain = playbackGainRef.current;
    playbackGainRef.current = null;

    if (ctx && ctx.state !== "closed" && oldGain && oldSources.length > 0) {
      // Smooth 35ms fade-out eliminates harsh digital clicks/glitches when cutting off speech
      const now = ctx.currentTime;
      try {
        oldGain.gain.cancelScheduledValues(now);
        oldGain.gain.setValueAtTime(Math.max(0.0001, oldGain.gain.value), now);
        oldGain.gain.linearRampToValueAtTime(0.0001, now + 0.035);
      } catch {
        // Ignore ramp error if context closing
      }
      window.setTimeout(() => {
        for (const src of oldSources) {
          try {
            src.stop();
            src.disconnect();
          } catch {
            // Already ended
          }
        }
        try {
          oldGain.disconnect();
        } catch {
          // Ignore
        }
      }, 45);
    } else {
      for (const src of oldSources) {
        try {
          src.stop();
          src.disconnect();
        } catch {
          // Already ended
        }
      }
      try {
        oldGain?.disconnect();
      } catch {
        // Ignore
      }
    }

    if (ctx && ctx.state !== "closed") {
      nextPlayTimeRef.current = ctx.currentTime + 0.04;
    }
    const stopNow = Date.now();
    // Keep mic muted across the 35ms fade-out + CoreAudio hardware tail so stopped speech never echoes back
    cloudAudioEndAtRef.current = Math.max(cloudAudioEndAtRef.current, stopNow + 260);
    micMutedUntilRef.current = Math.max(micMutedUntilRef.current, stopNow + 650);
    awaitingCloudReplyUntilRef.current = 0;
    lastTurnEndedAtRef.current = stopNow;
    isSpeakingRef.current = false;
    setIsSpeaking(false);
  }, []);

  const playInstantLocalStanna = useCallback((delaySec = 0) => {
    const ctx = outputAudioCtxRef.current;
    const buf = stannaBufferRef.current;
    if (ctx && ctx.state !== "closed" && buf) {
      try {
        if (ctx.state === "suspended") {
          void ctx.resume().catch(() => {});
        }
        const src = ctx.createBufferSource();
        src.buffer = buf;
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(1.0, ctx.currentTime);
        src.connect(gain);
        gain.connect(ctx.destination);
        const startAt = ctx.currentTime + 0.005 + Math.max(0, delaySec);
        src.start(startAt);
        // Keep Gemini's follow-up scheduled cleanly right after "Stanna!" finishes
        nextPlayTimeRef.current = Math.max(nextPlayTimeRef.current, startAt + buf.duration + 0.04);
        localSpeechUntilRef.current = Math.max(
          localSpeechUntilRef.current,
          Date.now() + Math.round((delaySec + buf.duration) * 1000) + 320
        );
        src.onended = () => {
          try {
            src.disconnect();
            gain.disconnect();
          } catch {
            // Ignore
          }
        };
        return;
      } catch {
        // Fall through to speechSynthesis fallback below
      }
    }

    // Fallback ONLY if cached Zephyr WAV hasn't finished decoding yet (never beeps!)
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        localSpeechUntilRef.current = Math.max(localSpeechUntilRef.current, Date.now() + 900);
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance("Stanna!");
        utter.lang = "sv-SE";
        utter.rate = 1.15;
        window.speechSynthesis.speak(utter);
      } catch {
        // Ignore speechSynthesis errors
      }
    }
  }, []);

  const schedulePcm24kChunk = useCallback((buffer: ArrayBuffer) => {
    const ctx = outputAudioCtxRef.current;
    if (!ctx || ctx.state === "closed") return;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }

    const float32 = pcm24kBinaryToFloat32(buffer, 1);
    if (float32.length === 0) return;

    let gainNode = playbackGainRef.current;
    if (!gainNode) {
      gainNode = ctx.createGain();
      gainNode.gain.setValueAtTime(1.0, ctx.currentTime);
      gainNode.connect(ctx.destination);
      playbackGainRef.current = gainNode;
    }

    const audioBuffer = ctx.createBuffer(1, float32.length, 24000);
    audioBuffer.copyToChannel(float32 as Float32Array<ArrayBuffer>, 0);

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(gainNode);

    const now = ctx.currentTime;
    // Give the start of a spoken turn a 75ms mobile network jitter cushion so mid-sentence chunks never underrun/glitch
    const leadSec = activeSourcesRef.current.size === 0 ? 0.075 : 0.008;
    const startAt = Math.max(now + leadSec, nextPlayTimeRef.current);
    nextPlayTimeRef.current = startAt + audioBuffer.duration;
    const remainingMs = Math.max(0, (nextPlayTimeRef.current - now) * 1000);
    const nowWall = Date.now();
    awaitingCloudReplyUntilRef.current = 0;
    cloudAudioEndAtRef.current = Math.max(cloudAudioEndAtRef.current, nowWall + remainingMs);

    activeSourcesRef.current.add(source);
    isSpeakingRef.current = true;
    lastAudioPacketAtRef.current = nowWall;
    setIsSpeaking(true);

    source.onended = () => {
      activeSourcesRef.current.delete(source);
      if (activeSourcesRef.current.size === 0) {
        const endNow = Date.now();
        // Anchor tail to actual hardware source completion + full room/speaker echo margin
        cloudAudioEndAtRef.current = endNow;
        micMutedUntilRef.current = Math.max(micMutedUntilRef.current, endNow + MIC_SPEECH_TAIL_MS);
        lastTurnEndedAtRef.current = endNow;
        isSpeakingRef.current = false;
        setIsSpeaking(false);
        if (pendingEndAfterSpeechRef.current) {
          pendingEndAfterSpeechRef.current = false;
          teardownRef.current(true);
        } else {
          maybeFinishStartupCalibration("room_description_audio_ended");
        }
      }
    };

    source.start(startAt);
  }, [maybeFinishStartupCalibration]);

  const sendVideoFrame = useCallback((): Promise<boolean> => {
    if (encodingFrameRef.current && inFlightFramePromiseRef.current) {
      return inFlightFramePromiseRef.current;
    }

    const promise = new Promise<boolean>((resolve) => {
      const ws = wsRef.current;
      const video = videoRef.current;
      if (
        !ws ||
        ws.readyState !== WebSocket.OPEN ||
        ws.bufferedAmount > 256_000 ||
        !video ||
        video.readyState < 2 ||
        video.videoWidth === 0
      ) {
        resolve(false);
        return;
      }

      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const canvas = captureCanvasRef.current;
      const scale = Math.min(1, FRAME_MAX_WIDTH / video.videoWidth);
      const w = Math.max(160, Math.round(video.videoWidth * scale));
      const h = Math.max(120, Math.round(video.videoHeight * scale));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        resolve(false);
        return;
      }

      encodingFrameRef.current = true;
      ctx.drawImage(video, 0, 0, w, h);
      canvas.toBlob(
        async (blob) => {
          try {
            if (!blob || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
              resolve(false);
              return;
            }
            const bytes = new Uint8Array(await blob.arrayBuffer());
            const packet = new Uint8Array(1 + bytes.length);
            packet[0] = 0x01;
            packet.set(bytes, 1);
            wsRef.current.send(packet);
            lastFrameSentAtRef.current = Date.now();
            resolve(true);
          } catch {
            resolve(false);
          } finally {
            encodingFrameRef.current = false;
            inFlightFramePromiseRef.current = null;
          }
        },
        "image/jpeg",
        FRAME_JPEG_QUALITY
      );
    });

    if (encodingFrameRef.current) {
      inFlightFramePromiseRef.current = promise;
    }
    return promise;
  }, []);

  const sendVideoFrameRef = useRef(sendVideoFrame);
  sendVideoFrameRef.current = sendVideoFrame;

  const triggerInitialCloudDescription = useCallback(async () => {
    if (!runningRef.current || startupLockedRef.current) return;
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;

    // If user is still lifting phone up right after tapping Start (pitch <= -44° or lens briefly covered),
    // wait up to ~1.1s so the opening room description sees straight ahead instead of fingers/shoes.
    for (let attempt = 0; attempt < 5; attempt += 1) {
      const tCheck = gaitDetectorRef.current?.getTelemetry();
      const pitch = tCheck?.cameraPitchDeg ?? null;
      const luma = latestAvgLumaRef.current;
      const stillRaisingPhone =
        (pitch !== null && pitch <= -44) || (luma !== null && luma < 10);
      if (!stillRaisingPhone) break;
      await new Promise<void>((resolve) => window.setTimeout(resolve, 220));
      if (!runningRef.current || startupLockedRef.current || wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
        return;
      }
    }

    const video = videoRef.current;
    roomDetectorRef.current?.markDescribed(video);
    gaitDetectorRef.current?.resetGyroTurnAnchor();
    lastRoomSentAtRef.current = Date.now();
    await sendVideoFrame();
    await new Promise<void>((resolve) => window.setTimeout(resolve, 260));
    if (!runningRef.current || startupLockedRef.current || wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
      return;
    }
    const tNow = gaitDetectorRef.current?.getTelemetry();
    const syncCtx = controlLayerRef.current?.buildCloudSyncContext(tNow, Date.now()) ?? null;
    ws.send(
      JSON.stringify({
        type: "start",
        pitchDeg: tNow?.cameraPitchDeg ?? null,
        speedMps: tNow?.speedMps ?? null,
        motionState: tNow?.state ?? null,
        syncContext: syncCtx,
      })
    );
  }, [sendVideoFrame]);
  triggerInitialCloudDescriptionRef.current = () => {
    void triggerInitialCloudDescription();
  };

  const teardown = useCallback(
    (playFarewell = false) => {
      if (walkSessionIdRef.current && walkStartedAtRef.current > 0) {
        const durationSec = Number(((Date.now() - walkStartedAtRef.current) / 1000).toFixed(1));
        postWalkEvent(walkSessionIdRef.current, "walk_stopped", { durationSec, playFarewell });
        localWalkRecorder.finishSession(walkSessionIdRef.current);
      }
      walkStartedAtRef.current = 0;
      runningRef.current = false;
      (window as Window & { __ledsagareWalkActive?: boolean; __ledsagareCheckForUpdate?: () => void }).__ledsagareWalkActive = false;
      window.setTimeout(() => {
        (window as Window & { __ledsagareCheckForUpdate?: () => void }).__ledsagareCheckForUpdate?.();
      }, 2500);
      startupLockedRef.current = false;
      startupTurnCompleteRef.current = false;
      cameraReadyRef.current = false;
      liveReadyRef.current = false;
      welcomePlayingRef.current = false;
      welcomeSpokenRef.current = false;
      countdownPlayingRef.current = false;
      loadingPromptSpokenRef.current = false;
      clearCountdownStepTimers();
      if (justUnlockedTimerRef.current !== null) {
        window.clearTimeout(justUnlockedTimerRef.current);
        justUnlockedTimerRef.current = null;
      }
      setCountdownNumber(null);
      setJustUnlocked(false);
      setStartupProgress(0);
      setStartupProgressLabel("");
      startupStartedAtRef.current = 0;
      cameraStartedAtRef.current = 0;
      pendingEndAfterSpeechRef.current = false;
      staleWalkStreakRef.current = 0;
      walkDriftStreakRef.current = 0;
      micMutedUntilRef.current = 0;
      micGateOpenUntilRef.current = 0;
      micTrailUntilRef.current = 0;
      micStreamOpenRef.current = false;
      micLoudStreakRef.current = 0;

      if (welcomeSourceRef.current) {
        try {
          welcomeSourceRef.current.stop();
          welcomeSourceRef.current.disconnect();
        } catch {
          // Ignore
        }
        welcomeSourceRef.current = null;
      }
      if (countdownSourceRef.current) {
        try {
          countdownSourceRef.current.stop();
          countdownSourceRef.current.disconnect();
        } catch {
          // Ignore
        }
        countdownSourceRef.current = null;
      }
      if (countdownTimerRef.current !== null) {
        window.clearTimeout(countdownTimerRef.current);
        countdownTimerRef.current = null;
      }
      if (startupUnlockTimerRef.current !== null) {
        window.clearTimeout(startupUnlockTimerRef.current);
        startupUnlockTimerRef.current = null;
      }
      if (liveReadyWaitTimerRef.current !== null) {
        window.clearTimeout(liveReadyWaitTimerRef.current);
        liveReadyWaitTimerRef.current = null;
      }
      localModelsReadyAtRef.current = 0;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (sampleTimerRef.current !== null) {
        window.clearInterval(sampleTimerRef.current);
        sampleTimerRef.current = null;
      }
      if (yoloInitTimerRef.current !== null) {
        window.clearTimeout(yoloInitTimerRef.current);
        yoloInitTimerRef.current = null;
      }
      if (yoloNextTimerRef.current !== null) {
        window.clearTimeout(yoloNextTimerRef.current);
        yoloNextTimerRef.current = null;
      }
      if (yoloTimerRef.current !== null) {
        window.clearInterval(yoloTimerRef.current);
        yoloTimerRef.current = null;
      }
      if (yoloFollowupTimerRef.current !== null) {
        window.clearTimeout(yoloFollowupTimerRef.current);
        yoloFollowupTimerRef.current = null;
      }
      if (pendingCloudPromptTimerRef.current !== null) {
        window.clearTimeout(pendingCloudPromptTimerRef.current);
        pendingCloudPromptTimerRef.current = null;
      }
      if (cloudReplyWatchdogRef.current !== null) {
        window.clearTimeout(cloudReplyWatchdogRef.current);
        cloudReplyWatchdogRef.current = null;
      }
      if (yoloRafRef.current !== null) {
        window.cancelAnimationFrame(yoloRafRef.current);
        yoloRafRef.current = null;
      }

      yoloInFlightRef.current = false;
      depthLastDispatchAtRef.current = 0;
      lastDepthLogAtRef.current = 0;
      latestDepthMetricsRef.current = null;
      cloudAudioEndAtRef.current = 0;
      localSpeechUntilRef.current = 0;
      lastTurnEndedAtRef.current = 0;
      lastYoloAfterStopAtRef.current = 0;
      awaitingCloudReplyUntilRef.current = 0;
      stationarySinceRef.current = 0;
      hadWalkedSinceAnchorRef.current = false;
      yoloFrameTimesRef.current = [];
      yoloTotalMsWindowRef.current = [];
      yoloPreMsWindowRef.current = [];
      yoloInfMsWindowRef.current = [];
      yoloPostMsWindowRef.current = [];
      yoloWorstMsRef.current = 0;
      stannaBufferRef.current = null;
      cancelLocalSpeech();
      stopPlayback();

      if (playFarewell && outputAudioCtxRef.current && outputAudioCtxRef.current.state !== "closed") {
        playFarewellMelody(outputAudioCtxRef.current);
      }

      if (wsRef.current) {
        try {
          wsRef.current.onclose = null;
          wsRef.current.onerror = null;
          wsRef.current.onmessage = null;
          wsRef.current.close();
        } catch {
          // Ignore
        }
        wsRef.current = null;
      }

      if (micWorkletNodeRef.current) {
        try {
          micWorkletNodeRef.current.disconnect();
        } catch {
          // Ignore
        }
        micWorkletNodeRef.current = null;
      }
      if (micProcessorRef.current) {
        try {
          micProcessorRef.current.disconnect();
        } catch {
          // Ignore
        }
        micProcessorRef.current = null;
      }
      if (micWorkletUrlRef.current) {
        URL.revokeObjectURL(micWorkletUrlRef.current);
        micWorkletUrlRef.current = null;
      }

      if (inputAudioCtxRef.current) {
        void inputAudioCtxRef.current.close().catch(() => {});
        inputAudioCtxRef.current = null;
      }

      const outCtx = outputAudioCtxRef.current;
      outputAudioCtxRef.current = null;
      if (outCtx) {
        window.setTimeout(() => {
          void outCtx.close().catch(() => {});
        }, playFarewell ? 1700 : 120);
      }

      if (mediaStreamRef.current) {
        const vt = mediaStreamRef.current.getVideoTracks()[0];
        if (vt && torchOnRef.current) {
          void vt
            .applyConstraints({
              advanced: [{ torch: false } as MediaTrackConstraintSet],
            })
            .catch(() => {});
        }
        for (const track of mediaStreamRef.current.getTracks()) {
          track.stop();
        }
        mediaStreamRef.current = null;
      }
      torchSupportedRef.current = false;
      torchOnRef.current = false;
      torchBusyRef.current = false;
      torchDarkStreakRef.current = 0;
      torchBrightStreakRef.current = 0;
      torchLastChangedAtRef.current = 0;
      lastLocalStairsDownToneAtRef.current = 0;

      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }

      if (wakeLockRef.current) {
        void wakeLockRef.current.release().catch(() => {});
        wakeLockRef.current = null;
      }

      if (geoWatchIdRef.current !== null && typeof navigator !== "undefined" && navigator.geolocation) {
        try {
          navigator.geolocation.clearWatch(geoWatchIdRef.current);
        } catch {
          // Ignore geolocation teardown error
        }
        geoWatchIdRef.current = null;
      }

      roomDetectorRef.current?.reset();
      gaitDetectorRef.current?.stop();
      gaitDetectorRef.current?.reset();
      controlLayerRef.current?.reset();
      setStartupStage("idle");
      setStatus("idle");
      setIsSpeaking(false);
    },
    [stopPlayback]
  );

  const teardownRef = useRef(teardown);
  teardownRef.current = teardown;

  const scheduleNextVisionTick = useCallback((delayMs: number) => {
    if (yoloNextTimerRef.current !== null) {
      window.clearTimeout(yoloNextTimerRef.current);
    }
    yoloNextTimerRef.current = window.setTimeout(() => {
      yoloNextTimerRef.current = null;
      if (yoloRafRef.current !== null) {
        window.cancelAnimationFrame(yoloRafRef.current);
      }
      yoloRafRef.current = window.requestAnimationFrame(() => {
        yoloRafRef.current = null;
        dispatchNextYoloFrameRef.current();
      });
    }, Math.max(16, delayMs));
  }, []);

  const dispatchNextYoloFrame = useCallback(() => {
    if (!runningRef.current || !yoloReadyRef.current) return;
    const worker = yoloWorkerRef.current;
    const video = videoRef.current;
    const gait = gaitDetectorRef.current;
    if (!worker || !video || video.readyState < 2 || video.videoWidth === 0) return;

    const telemetry = gait?.getTelemetry();
    if (!telemetry || !telemetry.isCameraAimedForward) return;

    const now = Date.now();
    // Single-worker backpressure: never run YOLO and MiDaS concurrently on iPhone GPU
    if (yoloInFlightRef.current && now - yoloInFlightSinceRef.current < VISION_INFLIGHT_TIMEOUT_MS) {
      return;
    }

    const activeMotion =
      telemetry.state === "walking" ||
      telemetry.recentlyWalked ||
      telemetry.visualMotionPercent >= 3.5;

    const yoloMinInterval = activeMotion ? YOLO_MIN_INTERVAL_WALK_MS : YOLO_MIN_INTERVAL_IDLE_MS;
    const depthMinInterval = activeMotion ? DEPTH_MIN_INTERVAL_WALK_MS : DEPTH_MIN_INTERVAL_IDLE_MS;
    const yoloDue = now - yoloLastDispatchAtRef.current >= yoloMinInterval;
    const depthDue =
      depthReadyRef.current && now - depthLastDispatchAtRef.current >= depthMinInterval;

    // Interleave MiDaS 256x256 cleanly between YOLO frames (~2.3 Hz walking, ~0.8 Hz idle)
    const runDepthNow =
      depthDue && (!yoloDue || now - depthLastDispatchAtRef.current >= depthMinInterval * 1.45);

    if (runDepthNow) {
      try {
        if (!depthCanvasRef.current) {
          depthCanvasRef.current = document.createElement("canvas");
          depthCanvasRef.current.width = DEPTH_INPUT_SIZE;
          depthCanvasRef.current.height = DEPTH_INPUT_SIZE;
        }
        const dc = depthCanvasRef.current;
        const dctx = dc.getContext("2d", { willReadFrequently: true });
        if (!dctx) return;

        dctx.drawImage(video, 0, 0, video.videoWidth, video.videoHeight, 0, 0, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE);
        const imgData = dctx.getImageData(0, 0, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE);
        const buf = imgData.data.buffer;

        yoloInFlightRef.current = true;
        yoloInFlightSinceRef.current = now;
        depthLastDispatchAtRef.current = now;
        worker.postMessage(
          {
            type: "estimate_depth_rgba",
            rgba: buf,
            timestamp: now,
          },
          [buf]
        );
      } catch {
        yoloInFlightRef.current = false;
      }
      return;
    }

    if (!yoloDue) {
      return;
    }

    try {
      if (!yoloCanvasRef.current) {
        yoloCanvasRef.current = document.createElement("canvas");
        yoloCanvasRef.current.width = YOLO_INPUT_SIZE;
        yoloCanvasRef.current.height = YOLO_INPUT_SIZE;
      }
      const c = yoloCanvasRef.current;
      const ctx2d = c.getContext("2d", { willReadFrequently: true });
      if (!ctx2d) return;

      // Exact YOLO11 letterbox preserving aspect ratio (100% Safari iOS compatible!)
      const srcW = video.videoWidth;
      const srcH = video.videoHeight;
      const scale = Math.min(YOLO_INPUT_SIZE / srcW, YOLO_INPUT_SIZE / srcH);
      const drawW = Math.max(1, Math.round(srcW * scale));
      const drawH = Math.max(1, Math.round(srcH * scale));
      const padX = Math.floor((YOLO_INPUT_SIZE - drawW) / 2);
      const padY = Math.floor((YOLO_INPUT_SIZE - drawH) / 2);

      ctx2d.fillStyle = "#727272";
      ctx2d.fillRect(0, 0, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE);
      ctx2d.drawImage(video, 0, 0, srcW, srcH, padX, padY, drawW, drawH);

      const imgData = ctx2d.getImageData(0, 0, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE);
      const buf = imgData.data.buffer;

      yoloInFlightRef.current = true;
      yoloInFlightSinceRef.current = now;
      yoloLastDispatchAtRef.current = now;
      worker.postMessage(
        {
          type: "detect_rgba",
          rgba: buf,
          padX,
          padY,
          drawW,
          drawH,
          timestamp: now,
        },
        [buf]
      );
    } catch {
      yoloInFlightRef.current = false;
    }
  }, []);

  const dispatchNextYoloFrameRef = useRef(dispatchNextYoloFrame);
  dispatchNextYoloFrameRef.current = dispatchNextYoloFrame;

  const initYoloWorker = useCallback((isPrewarm = false) => {
    if (!isPrewarm && !runningRef.current) return;

    if (!isPrewarm) {
      postYoloTelemetry({
        sessionId: walkSessionIdRef.current,
        event: "init_start",
        phase: yoloReadyRef.current ? "ready" : "loading",
        backend: yoloBackendRef.current,
        loadMs: yoloLoadMsRef.current,
        stageText: yoloReadyRef.current ? "Återanvänder aktiv vision-worker" : "Startar YOLO11n + djupmodell...",
      });

      // Pre-fetch & decode cached Zephyr "Stanna!" WAV cleanly in the background after startup audio
      const outCtx = outputAudioCtxRef.current;
      if (outCtx && outCtx.state !== "closed" && !stannaBufferRef.current) {
        void (async () => {
          try {
            let raw = stannaRawBytesRef.current;
            if (!raw) {
              const resp = await fetch("/api/alerts/stanna.wav", { cache: "force-cache" });
              if (resp.ok) {
                raw = await resp.arrayBuffer();
                stannaRawBytesRef.current = raw;
              }
            }
            if (raw && runningRef.current && outputAudioCtxRef.current === outCtx && outCtx.state !== "closed") {
              stannaBufferRef.current = await outCtx.decodeAudioData(raw.slice(0));
            }
          } catch {
            // Non-fatal: fallback to sv-SE speechSynthesis if needed
          }
        })();
      }
    }

    if (yoloWorkerRef.current) {
      if (yoloReadyRef.current && !isPrewarm) {
        postYoloTelemetry({
          sessionId: walkSessionIdRef.current,
          event: "ready",
          phase: "ready",
          backend: yoloBackendRef.current,
          loadMs: yoloLoadMsRef.current,
          stageText: `Aktiv (${(yoloBackendRef.current ?? "wasm").toUpperCase()}${depthReadyRef.current ? " + 3D" : ""})`,
        });
        dispatchNextYoloFrameRef.current();
      } else if (!yoloReadyRef.current && !isPrewarm) {
        yoloWorkerRef.current.postMessage({ type: "init", origin: window.location.origin });
      }
      return;
    }

    try {
      const worker = new Worker(new URL("../workers/visionWorker.ts", import.meta.url), {
        type: "module",
      });
      worker.onmessage = (ev: MessageEvent<VisionWorkerOutMessage>) => {
        const msg = ev.data;
        if (!msg) return;

        if (msg.type === "status") {
          postYoloTelemetry({
            sessionId: walkSessionIdRef.current,
            event: "status",
            phase: "loading",
            stageText: msg.stage,
          });
          return;
        }

        if (msg.type === "progress") {
          if (msg.model === "yolo") {
            yoloProgressRef.current = Math.max(yoloProgressRef.current, msg.ratio);
          } else if (msg.model === "depth") {
            depthProgressRef.current = Math.max(depthProgressRef.current, msg.ratio);
          }
          modelStageTextRef.current = msg.stage;
          if (runningRef.current && startupLockedRef.current) {
            recomputeStartupProgress();
          }
          return;
        }

        if (msg.type === "yolo_ready") {
          yoloReadyRef.current = true;
          yoloProgressRef.current = 1;
          yoloFailedRef.current = false;
          yoloBackendRef.current = msg.backend;
          yoloLoadMsRef.current = msg.loadMs;
          yoloInFlightRef.current = false;
          postYoloTelemetry({
            sessionId: walkSessionIdRef.current,
            event: "ready",
            phase: "ready",
            backend: msg.backend,
            loadMs: msg.loadMs,
            warmupMs: msg.warmupMs,
            stageText: `YOLO aktiv (${msg.backend.toUpperCase()})`,
          });
          if (runningRef.current) {
            recomputeStartupProgress();
            dispatchNextYoloFrameRef.current();
            maybeFinishStartupCalibrationRef.current("yolo_ready");
          }
          return;
        }

        if (msg.type === "depth_ready") {
          depthReadyRef.current = true;
          depthProgressRef.current = 1;
          depthFailedRef.current = false;
          depthLoadMsRef.current = msg.loadMs;
          depthBackendRef.current = msg.backend;
          postWalkEvent(walkSessionIdRef.current, "depth_ready", {
            backend: msg.backend,
            loadMs: msg.loadMs,
            warmupMs: msg.warmupMs,
          });
          if (runningRef.current) {
            recomputeStartupProgress();
            maybeFinishStartupCalibrationRef.current("depth_ready");
          }
          return;
        }

        if (msg.type === "depth_unavailable") {
          depthReadyRef.current = false;
          depthProgressRef.current = 1;
          depthFailedRef.current = true;
          depthBackendRef.current = null;
          postWalkEvent(walkSessionIdRef.current, "depth_unavailable", {
            message: msg.message,
          });
          if (runningRef.current) {
            recomputeStartupProgress();
            maybeFinishStartupCalibrationRef.current("depth_unavailable");
          }
          return;
        }

        if (msg.type === "yolo_frame_error") {
          // Non-fatal frame error: recover cleanly on the next tick and NEVER kill YOLO
          yoloInFlightRef.current = false;
          postWalkEvent(walkSessionIdRef.current, "yolo_frame_error", {
            message: msg.message,
          });
          if (runningRef.current) {
            scheduleNextVisionTick(220);
          }
          return;
        }

        if (msg.type === "yolo_error") {
          yoloReadyRef.current = false;
          yoloFailedRef.current = true;
          depthReadyRef.current = false;
          depthFailedRef.current = true;
          yoloInFlightRef.current = false;
          console.warn("[vision-worker]", msg.message);
          postYoloTelemetry({
            sessionId: walkSessionIdRef.current,
            event: "error",
            phase: "error",
            stageText: "Fel vid start",
            errorText: msg.message,
          });
          if (runningRef.current) {
            maybeFinishStartupCalibrationRef.current("yolo_error");
          }
          return;
        }

        if (msg.type === "busy_skip") {
          yoloInFlightRef.current = false;
          if (runningRef.current) {
            scheduleNextVisionTick(45);
          }
          return;
        }

        if (msg.type === "depth") {
          yoloInFlightRef.current = false;
          if (!runningRef.current) return;
          const control = controlLayerRef.current;
          const gait = gaitDetectorRef.current;
          if (!control || !gait) return;

          const now = Date.now();
          latestDepthMetricsRef.current = msg.metrics;
          if (!startupLockedRef.current && minuteDepthInfMsRef.current.length < 400) {
            minuteDepthInfMsRef.current.push(msg.inferenceMs);
          }
          const telemetry = gait.getTelemetry();
          const depthDecision = control.evaluateDepth(msg.metrics, telemetry, now);

          if (now - lastDepthLogAtRef.current >= DEPTH_LOG_INTERVAL_MS) {
            lastDepthLogAtRef.current = now;
            postWalkEvent(walkSessionIdRef.current, "depth_sample", {
              backend: depthBackendRef.current,
              infMs: msg.inferenceMs,
              preMs: msg.preprocessMs,
              postMs: msg.postprocessMs,
              strips: msg.metrics.strips,
              torsoNorm: msg.metrics.torsoNorm,
              torsoToFloor: msg.metrics.torsoToFloorRatio,
              lowMidToFloor: msg.metrics.lowMidToFloorRatio,
              freeSide: msg.metrics.freeSide,
              hvEdge: msg.metrics.hvEdgeRatio,
              stepPeaks: msg.metrics.stepRowPeaks,
              dropOff: msg.metrics.hasDropOffTrough,
              risingStep: msg.metrics.hasRisingStepWall,
              pitchDeg: telemetry.cameraPitchDeg,
              state: telemetry.state,
              avgLuma: latestAvgLumaRef.current !== null ? Math.round(latestAvgLumaRef.current) : null,
              torchOn: torchOnRef.current,
            });
          }

          // Immediately schedule next YOLO frame after depth finishes
          const activeMotion =
            telemetry.state === "walking" ||
            telemetry.recentlyWalked ||
            telemetry.visualMotionPercent >= 3.5;
          const yoloTargetMs = activeMotion ? YOLO_MIN_INTERVAL_WALK_MS : YOLO_MIN_INTERVAL_IDLE_MS;
          const waitMs = Math.max(16, yoloTargetMs - (now - yoloLastDispatchAtRef.current));
          scheduleNextVisionTick(waitMs);

          if (depthDecision && depthDecision.action !== "none") {
            handleLocalDecisionRef.current(depthDecision, telemetry, depthCanvasRef.current, msg.timestamp);
          }
          return;
        }

        if (msg.type === "detections") {
          yoloInFlightRef.current = false;
          if (!runningRef.current) return;
          const control = controlLayerRef.current;
          const gait = gaitDetectorRef.current;
          if (!control || !gait) return;

          const now = Date.now();
          const totalMs = Math.max(1, now - msg.timestamp);

          latestRawBoxesRef.current = msg.boxes.slice(0, 8).map((b) => ({
            c: b.classId,
            conf: Number(b.confidence.toFixed(2)),
            b: [
              Number(b.x1.toFixed(2)),
              Number(b.y1.toFixed(2)),
              Number(b.x2.toFixed(2)),
              Number(b.y2.toFixed(2)),
            ],
          }));

          // Rolling FPS & latency measurements (true Safari/iPhone 13 mini performance)
          const times = yoloFrameTimesRef.current;
          times.push(now);
          while (times.length > 0 && now - times[0] > 2000) {
            times.shift();
          }
          const totals = yoloTotalMsWindowRef.current;
          totals.push(totalMs);
          if (totals.length > 20) totals.shift();

          const pres = yoloPreMsWindowRef.current;
          pres.push(msg.preprocessMs);
          if (pres.length > 20) pres.shift();

          const infs = yoloInfMsWindowRef.current;
          infs.push(msg.inferenceMs);
          if (infs.length > 20) infs.shift();

          const posts = yoloPostMsWindowRef.current;
          posts.push(msg.postprocessMs);
          if (posts.length > 20) posts.shift();

          if (totalMs > yoloWorstMsRef.current) {
            yoloWorstMsRef.current = totalMs;
          }

          // Minute-by-minute thermal & FPS curve (catches warm-device throttling after 3–10 min)
          if (!startupLockedRef.current) {
            if (minuteBucketStartRef.current === 0) {
              minuteBucketStartRef.current = now;
            }
            minuteYoloFramesRef.current += 1;
            if (minuteTotalMsRef.current.length < 900) {
              minuteTotalMsRef.current.push(totalMs);
              minuteInfMsRef.current.push(msg.inferenceMs);
            }
            const bucketElapsedMs = now - minuteBucketStartRef.current;
            if (bucketElapsedMs >= 60_000) {
              minuteIndexRef.current += 1;
              const sortedTotals = [...minuteTotalMsRef.current].sort((a, b) => a - b);
              const avgTot = Math.round(
                sortedTotals.reduce((acc, v) => acc + v, 0) / Math.max(1, sortedTotals.length)
              );
              const p95Tot =
                sortedTotals.length > 0
                  ? sortedTotals[Math.min(sortedTotals.length - 1, Math.floor(sortedTotals.length * 0.95))]
                  : 0;
              const worstTot = sortedTotals.length > 0 ? sortedTotals[sortedTotals.length - 1] : 0;
              const avgInf = Math.round(
                minuteInfMsRef.current.reduce((acc, v) => acc + v, 0) /
                  Math.max(1, minuteInfMsRef.current.length)
              );
              const avgDepthInf =
                minuteDepthInfMsRef.current.length > 0
                  ? Math.round(
                      minuteDepthInfMsRef.current.reduce((acc, v) => acc + v, 0) /
                        minuteDepthInfMsRef.current.length
                    )
                  : null;
              postWalkEvent(walkSessionIdRef.current, "minute_summary", {
                minute: minuteIndexRef.current,
                yoloFps: Number((minuteYoloFramesRef.current / (bucketElapsedMs / 1000)).toFixed(1)),
                avgTotalMs: avgTot,
                p95TotalMs: p95Tot,
                worstTotalMs: worstTot,
                avgInfMs: avgInf,
                avgDepthInfMs: avgDepthInf,
                backend: yoloBackendRef.current,
                depthReady: depthReadyRef.current,
                torchOn: torchOnRef.current,
              });
              minuteBucketStartRef.current = now;
              minuteYoloFramesRef.current = 0;
              minuteTotalMsRef.current = [];
              minuteInfMsRef.current = [];
              minuteDepthInfMsRef.current = [];
            }
          }

          const telemetry = gait.getTelemetry();
          const decision = control.evaluate(msg.boxes, telemetry, now);

          // Observational "why didn't it warn?" diagnostic for near-misses (<= 2.6m)
          const nearMiss = control.consumeNearMiss();
          if (nearMiss && !startupLockedRef.current) {
            let nearMissSnap: string | undefined;
            if (now - lastNearMissSnapAtRef.current >= 7000) {
              lastNearMissSnapAtRef.current = now;
              nearMissSnap = captureCompactSnapshotDataUrl(yoloCanvasRef.current, 320, 0.54);
            }
            postWalkEvent(
              walkSessionIdRef.current,
              "near_miss",
              {
                ...nearMiss,
                yoloBoxes: latestRawBoxesRef.current,
                depthTorsoToFloor: latestDepthMetricsRef.current?.torsoToFloorRatio ?? null,
              },
              nearMissSnap
            );
          }

          // Silently report live vision metrics (full latency budget) to the server every 2s
          if (now - lastMetricsPushAtRef.current >= YOLO_TELEMETRY_INTERVAL_MS) {
            lastMetricsPushAtRef.current = now;
            const spanSec =
              times.length >= 2 ? Math.max(0.2, (times[times.length - 1] - times[0]) / 1000) : 1;
            const fps =
              times.length >= 2 ? Number(((times.length - 1) / spanSec).toFixed(1)) : 0;
            const avgTotalMs = Math.round(
              totals.reduce((acc, v) => acc + v, 0) / Math.max(1, totals.length)
            );
            const avgPreprocessMs = Math.round(
              pres.reduce((acc, v) => acc + v, 0) / Math.max(1, pres.length)
            );
            const avgInferenceMs = Math.round(
              infs.reduce((acc, v) => acc + v, 0) / Math.max(1, infs.length)
            );
            const avgPostprocessMs = Math.round(
              posts.reduce((acc, v) => acc + v, 0) / Math.max(1, posts.length)
            );
            const top = control.getLatestTopObstacle();
            const topObjectText = top
              ? `${top.labelSv} · ${top.approxMeters.toFixed(1).replace(".", ",")} m · ${Math.round(top.confidence * 100)}%${top.inCorridor ? " (rakt fram)" : " (åt sidan)"}`
              : "Inget objekt i bild";
            const motionText =
              telemetry.state === "walking"
                ? `Går · ${telemetry.speedMps.toFixed(1).replace(".", ",")} m/s (${telemetry.stepCountRecent} steg, v=${telemetry.visualMotionPercent}%, ve=${telemetry.vertEnergy}, a=${telemetry.accelEnergy})`
                : telemetry.state === "turning"
                  ? `Svänger (v=${telemetry.visualMotionPercent}%, ve=${telemetry.vertEnergy}, a=${telemetry.accelEnergy})`
                  : `Står stilla (${telemetry.hasImu ? `IMU, v=${telemetry.visualMotionPercent}%, ve=${telemetry.vertEnergy}, a=${telemetry.accelEnergy}` : "inga stegsensorer"})`;

            postYoloTelemetry({
              sessionId: walkSessionIdRef.current,
              event: "sample",
              phase: "ready",
              stageText: `Aktiv (${(yoloBackendRef.current ?? "wasm").toUpperCase()}${depthReadyRef.current ? "+3D" : ""})`,
              backend: yoloBackendRef.current,
              loadMs: yoloLoadMsRef.current,
              fps,
              avgTotalMs,
              avgPreprocessMs,
              avgInferenceMs,
              avgPostprocessMs,
              worstTotalMs: yoloWorstMsRef.current,
              detectionsCount: msg.boxes.length,
              topObjectText,
              motionText,
            });
          }

          // Smart duty-cycle pacing (~9-10 FPS YOLO + ~2.3 FPS MiDaS walking; ~4 FPS YOLO + ~0.8 FPS MiDaS idle)
          const activeYoloMotion =
            telemetry.state === "walking" ||
            telemetry.recentlyWalked ||
            telemetry.visualMotionPercent >= 3.5;
          const yoloTargetMs = activeYoloMotion ? YOLO_MIN_INTERVAL_WALK_MS : YOLO_MIN_INTERVAL_IDLE_MS;
          const depthTargetMs = activeYoloMotion ? DEPTH_MIN_INTERVAL_WALK_MS : DEPTH_MIN_INTERVAL_IDLE_MS;
          const depthDueNow =
            depthReadyRef.current && now - depthLastDispatchAtRef.current >= depthTargetMs;
          const nextWaitMs = depthDueNow
            ? 16
            : Math.max(16, yoloTargetMs - (now - yoloLastDispatchAtRef.current));
          scheduleNextVisionTick(nextWaitMs);

          if (!decision || decision.action === "none") return;
          handleLocalDecisionRef.current(decision, telemetry, yoloCanvasRef.current, msg.timestamp);
        }
      };
      worker.onerror = (err) => {
        const msg = err.message || "Bakgrundstråden kraschade i webbläsaren";
        console.warn("[vision-worker onerror]", msg);
        yoloReadyRef.current = false;
        depthReadyRef.current = false;
        yoloInFlightRef.current = false;
        postYoloTelemetry({
          sessionId: walkSessionIdRef.current,
          event: "worker_error",
          phase: "error",
          stageText: "Worker-fel",
          errorText: msg,
        });
      };
      yoloWorkerRef.current = worker;
      worker.postMessage({ type: "init", origin: window.location.origin });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Kunde inte starta Web Worker";
      yoloReadyRef.current = false;
      depthReadyRef.current = false;
      postYoloTelemetry({
        sessionId: walkSessionIdRef.current,
        event: "worker_error",
        phase: "error",
        stageText: "Worker-fel",
        errorText: msg,
      });
    }
  }, [scheduleNextVisionTick]);

  const handleLocalDecision = useCallback(
    (
      decision: ControlDecision,
      telemetry: MotionTelemetry,
      snapCanvas: HTMLCanvasElement | null,
      frameTimestamp?: number
    ) => {
      const control = controlLayerRef.current;
      const gait = gaitDetectorRef.current;
      if (!control || !gait || !runningRef.current || startupLockedRef.current) return;

      const now = Date.now();
      const source = decision.source ?? "yolo";
      const captureToDecisionMs =
        typeof frameTimestamp === "number" && frameTimestamp > 0
          ? Math.max(0, now - frameTimestamp)
          : null;

      // Grab compact camera frame evaluated for the walk test log
      const snapB64 = captureCompactSnapshotDataUrl(snapCanvas ?? videoRef.current, 320, 0.58);

      // Level 2: CAUTION — short, calm 100% local Swedish warning (preempts cloud, never resumed)
      if (decision.action === "caution") {
        control.acknowledgeCaution(
          decision.trackId,
          decision.approxMeters,
          now,
          decision.labelSv,
          decision.direction
        );
        const cautionPhrase = buildCautionPhrase(
          decision.labelSv,
          decision.direction,
          decision.approxMeters
        );
        const cautionEventName =
          source === "depth"
            ? "depth_caution"
            : source === "barrier"
              ? "barrier_caution"
              : "yolo_caution";

        const phraseMs = Math.max(1800, cautionPhrase.length * 75);
        muteIncomingAudioUntilRef.current = Math.max(
          muteIncomingAudioUntilRef.current,
          now + phraseMs + 350
        );
        localSpeechUntilRef.current = Math.max(localSpeechUntilRef.current, now + phraseMs);
        micMutedUntilRef.current = Math.max(micMutedUntilRef.current, now + phraseMs + MIC_SPEECH_TAIL_MS);
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          if (micStreamOpenRef.current) {
            micStreamOpenRef.current = false;
            wsRef.current.send(JSON.stringify({ type: "audio_stream_end" }));
          }
          wsRef.current.send(JSON.stringify({ type: "local_preempt", level: "caution" }));
        }
        if (pendingCloudPromptTimerRef.current !== null) {
          window.clearTimeout(pendingCloudPromptTimerRef.current);
          pendingCloudPromptTimerRef.current = null;
        }
        stopPlayback();
        currentTurnTextRef.current = "";
        staleWalkStreakRef.current = 0;
        walkDriftStreakRef.current = 0;

        speakLocalSwedish(cautionPhrase, false);
        const captureToAudioStartMs =
          typeof frameTimestamp === "number" && frameTimestamp > 0
            ? Math.max(0, Date.now() - frameTimestamp)
            : null;
        postWalkEvent(
          walkSessionIdRef.current,
          cautionEventName,
          {
            source,
            labelSv: decision.labelSv,
            direction: decision.direction,
            suggestedFreeSide: decision.suggestedFreeSide,
            approxMeters: decision.approxMeters,
            ttcSeconds: decision.ttcSeconds,
            closingSpeedMps: decision.closingSpeedMps,
            confidence: Number(decision.confidence.toFixed(2)),
            box: decision.box,
            yoloBoxes: latestRawBoxesRef.current,
            captureToDecisionMs,
            captureToAudioStartMs,
            motionState: telemetry.state,
            speedMps: telemetry.speedMps,
            spokenPhrase: cautionPhrase,
            depth: source === "depth" ? latestDepthMetricsRef.current : undefined,
          },
          snapB64
        );
        setLatestText(cautionPhrase);
        return;
      }

      // Level 1: ACUTE STOP — highest priority, silences everything immediately (works 100% offline!)
      control.acknowledgeAcuteStop(
        decision.trackId,
        decision.approxMeters,
        now,
        decision.labelSv,
        decision.direction
      );
      const cloudOnline = wsRef.current?.readyState === WebSocket.OPEN;
      const stopEventName =
        source === "depth"
          ? "depth_acute_stop"
          : source === "barrier"
            ? "barrier_acute_stop"
            : "yolo_acute_stop";

      const isStairStop = /trappa/i.test(decision.labelSv);
      const stairSpokenLabel =
        decision.labelSv === "trappa nedåt" ? "Trappa nedåt!" : "Trappa uppåt!";

      // 1. Silence any ongoing cloud or lower-priority local speech immediately
      cancelLocalSpeech();
      muteIncomingAudioUntilRef.current = now + (isStairStop ? 1450 : 550);
      localSpeechUntilRef.current = Math.max(
        localSpeechUntilRef.current,
        now + (isStairStop ? 1750 : 950)
      );
      micMutedUntilRef.current = Math.max(
        micMutedUntilRef.current,
        now + (isStairStop ? 2150 : 1500)
      );
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        if (micStreamOpenRef.current) {
          micStreamOpenRef.current = false;
          wsRef.current.send(JSON.stringify({ type: "audio_stream_end" }));
        }
        wsRef.current.send(JSON.stringify({ type: "local_preempt", level: "stop" }));
      }
      if (pendingCloudPromptTimerRef.current !== null) {
        window.clearTimeout(pendingCloudPromptTimerRef.current);
        pendingCloudPromptTimerRef.current = null;
      }
      stopPlayback();
      currentTurnTextRef.current = "";
      staleWalkStreakRef.current = 0;
      walkDriftStreakRef.current = 0;

      // 2. Play instant local natural Swedish "Stanna!" (<5ms latency).
      // For downward stairs, ALWAYS play the unmistakable 3-step descending cockpit tone 100% LOCALLY
      // at t=0 right before "Stanna!" + "Trappa nedåt!" so it never depends on internet or gets suppressed.
      const isStairsDownStop = decision.labelSv === "trappa nedåt";
      let localStairsTonePlayed = false;
      if (isStairsDownStop) {
        localStairsTonePlayed = playStairsDownWarning(outputAudioCtxRef.current, true);
        if (localStairsTonePlayed) {
          lastLocalStairsDownToneAtRef.current = now;
          postWalkEvent(walkSessionIdRef.current, "stairs_down_tone_played", {
            source: "local_depth",
            promptType: "local_acute_stop",
            excerpt: "Trappa nedåt",
            audioAlreadyActive: false,
          });
        }
      }
      const stannaLeadSec = localStairsTonePlayed ? 0.28 : 0;
      const labelDelayMs = localStairsTonePlayed ? 640 : 360;

      if (cloudOnline) {
        playInstantLocalStanna(stannaLeadSec);
        if (isStairStop) {
          window.setTimeout(() => {
            if (!runningRef.current) return;
            speakLocalSwedish(stairSpokenLabel, true);
          }, labelDelayMs);
          setLatestText(`Stanna! ${stairSpokenLabel}`);
        } else {
          setLatestText("Stanna!");
        }
      } else {
        const offlinePhrase = buildOfflineStopPhrase(decision.labelSv, decision.direction);
        localSpeechUntilRef.current = Math.max(
          localSpeechUntilRef.current,
          now + Math.max(2300, offlinePhrase.length * 80) + (localStairsTonePlayed ? 280 : 0)
        );
        playInstantLocalStanna(stannaLeadSec);
        window.setTimeout(() => {
          if (!runningRef.current) return;
          speakLocalSwedish(
            isStairStop
              ? stairSpokenLabel
              : `${decision.labelSv} ${decision.direction === "left" ? "snett till vänster" : decision.direction === "right" ? "snett till höger" : "rakt fram"}.`,
            true
          );
        }, labelDelayMs + 20);
        setLatestText(offlinePhrase);
      }

      const captureToAudioStartMs =
        typeof frameTimestamp === "number" && frameTimestamp > 0
          ? Math.max(0, Date.now() - frameTimestamp)
          : null;
      postWalkEvent(
        walkSessionIdRef.current,
        stopEventName,
        {
          source,
          labelSv: decision.labelSv,
          direction: decision.direction,
          suggestedFreeSide: decision.suggestedFreeSide,
          approxMeters: decision.approxMeters,
          ttcSeconds: decision.ttcSeconds,
          closingSpeedMps: decision.closingSpeedMps,
          confidence: Number(decision.confidence.toFixed(2)),
          box: decision.box,
          yoloBoxes: latestRawBoxesRef.current,
          captureToDecisionMs,
          captureToAudioStartMs,
          motionState: telemetry.state,
          speedMps: telemetry.speedMps,
          cloudOnline,
          depth: source === "depth" ? latestDepthMetricsRef.current : undefined,
        },
        snapB64
      );

      // 3. Anchor room detector & schedule calm 1-sentence cloud follow-up if online (throttled to avoid backlog)
      roomDetectorRef.current?.markDescribed(videoRef.current);
      gait.resetGyroTurnAnchor();
      hadWalkedSinceAnchorRef.current = false;
      lastRoomSentAtRef.current = now;

      if (yoloFollowupTimerRef.current !== null) {
        window.clearTimeout(yoloFollowupTimerRef.current);
      }
      const canSendCloudFollowup =
        cloudOnline && (isStairStop || now - lastYoloAfterStopAtRef.current >= 2600);
      if (canSendCloudFollowup) {
        lastYoloAfterStopAtRef.current = now;
        const followupDelayMs = isStairStop ? 950 : 380;
        // Keep microphone cleanly muted across the local "Stanna!" -> cloud follow-up handoff so footsteps never cut off Gemini
        micMutedUntilRef.current = Math.max(
          micMutedUntilRef.current,
          now + followupDelayMs + 1650
        );
        yoloFollowupTimerRef.current = window.setTimeout(() => {
          yoloFollowupTimerRef.current = null;
          if (!runningRef.current) return;
          void sendVideoFrame().then((sent) => {
            if (!sent || !runningRef.current) return;
            const ws = wsRef.current;
            if (ws && ws.readyState === WebSocket.OPEN) {
              const sendNow = Date.now();
              awaitingCloudReplyUntilRef.current = Math.max(
                awaitingCloudReplyUntilRef.current,
                sendNow + 3000
              );
              const tNow = gaitDetectorRef.current?.getTelemetry();
              const syncContext =
                controlLayerRef.current?.buildCloudSyncContext(tNow, sendNow) ?? null;
              ws.send(
                JSON.stringify({
                  type: "yolo_after_stop",
                  labelSv: decision.labelSv,
                  direction: decision.direction,
                  suggestedFreeSide: decision.suggestedFreeSide,
                  approxMeters: decision.approxMeters,
                  pitchDeg: tNow?.cameraPitchDeg ?? null,
                  speedMps: tNow?.speedMps ?? null,
                  motionState: tNow?.state ?? null,
                  syncContext,
                })
              );
            }
          });
        }, followupDelayMs);
      }
    },
    [playInstantLocalStanna, sendVideoFrame, stopPlayback]
  );

  const handleLocalDecisionRef = useRef(handleLocalDecision);
  handleLocalDecisionRef.current = handleLocalDecision;

  const initYoloWorkerRef = useRef(initYoloWorker);
  initYoloWorkerRef.current = initYoloWorker;

  const connectSocket = useCallback(
    (isReconnect: boolean) => {
      if (!runningRef.current) return;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (wsRef.current) {
        try {
          wsRef.current.onclose = null;
          wsRef.current.onerror = null;
          wsRef.current.onmessage = null;
          wsRef.current.close();
        } catch {
          // Ignore close error on stale socket
        }
        wsRef.current = null;
      }

      const scheduleReconnect = (delayMs: number, reason: string) => {
        if (!runningRef.current) return;
        if (yoloFollowupTimerRef.current !== null) {
          window.clearTimeout(yoloFollowupTimerRef.current);
          yoloFollowupTimerRef.current = null;
        }
        postYoloTelemetry({
          sessionId: walkSessionIdRef.current,
          event: "live_disconnect",
          phase: "reconnecting",
          stageText: "Molnlagret återansluter",
          errorText: reason,
        });
        setStatus("reconnecting");
        if (reconnectTimerRef.current !== null) {
          window.clearTimeout(reconnectTimerRef.current);
        }
        reconnectTimerRef.current = window.setTimeout(() => {
          reconnectTimerRef.current = null;
          connectSocket(true);
        }, delayMs);
      };

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const sidParam = walkSessionIdRef.current
        ? `sid=${encodeURIComponent(walkSessionIdRef.current)}&reconnect=${isReconnect ? "1" : "0"}`
        : `reconnect=${isReconnect ? "1" : "0"}`;
      const ws = new WebSocket(`${protocol}//${window.location.host}/live?${sidParam}`);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onmessage = (event) => {
        if (!runningRef.current || wsRef.current !== ws) return;

        if (event.data instanceof ArrayBuffer) {
          const view = new Uint8Array(event.data);
          if (view.length > 1 && view[0] === 0x03) {
            if (cloudReplyWatchdogRef.current !== null) {
              window.clearTimeout(cloudReplyWatchdogRef.current);
              cloudReplyWatchdogRef.current = null;
            }
            if (Date.now() < muteIncomingAudioUntilRef.current) return;
            schedulePcm24kChunk(event.data);
          }
          return;
        }

        try {
          const msg = JSON.parse(String(event.data)) as {
            type?: string;
            text?: string;
            message?: string;
            recoverable?: boolean;
            callId?: string;
            name?: string;
            promptType?: string;
            excerpt?: string;
            note?: string;
            source?: string;
            event?: string;
            data?: Record<string, unknown>;
            sources?: Array<{ title?: string; url?: string; snippet?: string }>;
          };

          if (msg.type === "ready") {
            setError(null);
            liveReadyRef.current = true;
            if (latestGeoRef.current && ws.readyState === WebSocket.OPEN) {
              ws.send(
                JSON.stringify({
                  type: "location_context",
                  ...latestGeoRef.current,
                })
              );
            }
            if (!isReconnect) {
              // Strictly silent during 0–100% startup lock: NEVER speak or send { type: "start" } before 100% + countdown!
              if (startupLockedRef.current) {
                setStatus("calibrating");
                recomputeStartupProgress();
                maybeFinishStartupCalibrationRef.current("live_ready");
              } else {
                setStatus("active");
                setStartupStage("active");
                triggerInitialCloudDescriptionRef.current();
              }
            } else {
              if (startupLockedRef.current) {
                recomputeStartupProgress();
                maybeFinishStartupCalibrationRef.current("reconnect_ready");
              } else {
                setStatus("active");
                setStartupStage("active");
              }
              // Immediately restore active cloud guidance after mobile Wi-Fi/5G reconnect (no 10s dead silence!)
              isSpeakingRef.current = false;
              awaitingCloudReplyUntilRef.current = 0;
              lastTurnEndedAtRef.current = Date.now() - 4000;
              lastRoomSentAtRef.current = Date.now() - 5000;
              gaitDetectorRef.current?.resetGyroTurnAnchor();
              void sendVideoFrame();
            }
          } else if (msg.type === "log_mirror" && msg.event && msg.data) {
            localWalkRecorder.recordEvent(walkSessionIdRef.current, "server", msg.event, msg.data);
          } else if (msg.type === "bookmark_captured" && msg.note) {
            const snapDataUrl = captureCompactSnapshotDataUrl(videoRef.current, 320, 0.6);
            const tNow = gaitDetectorRef.current?.getTelemetry();
            postWalkEvent(
              walkSessionIdRef.current,
              "voice_bookmark",
              {
                note: msg.note,
                source: msg.source ?? "voice",
                yoloBoxes: latestRawBoxesRef.current,
                depth: latestDepthMetricsRef.current,
                motionState: tNow?.state ?? null,
                speedMps: tNow?.speedMps ?? null,
                pitchDeg: tNow?.cameraPitchDeg ?? null,
                avgLuma: latestAvgLumaRef.current !== null ? Math.round(latestAvgLumaRef.current) : null,
              },
              snapDataUrl
            );
          } else if (msg.type === "stairs_down_alert") {
            const nowMs = Date.now();
            const recentlyPlayedLocally = nowMs - lastLocalStairsDownToneAtRef.current < 4200;
            const isAfterStopConfirm = msg.promptType === "yolo_after_stop";
            // Never let isCloudLocked block the stairs-down tone when cloud confirms "Trappa nedåt" right after a stop!
            const suppressedByLocal =
              welcomePlayingRef.current ||
              recentlyPlayedLocally ||
              nowMs < muteIncomingAudioUntilRef.current ||
              (!isAfterStopConfirm &&
                (Boolean(controlLayerRef.current?.isCloudLocked(nowMs)) ||
                  nowMs < localSpeechUntilRef.current));
            if (suppressedByLocal) {
              postWalkEvent(walkSessionIdRef.current, "stairs_down_tone_suppressed", {
                reason: welcomePlayingRef.current
                  ? "welcome_playing"
                  : recentlyPlayedLocally
                    ? "already_played_locally"
                    : "local_safety_priority",
                promptType: msg.promptType ?? null,
                excerpt: msg.excerpt ?? "",
              });
            } else {
              const ctx = outputAudioCtxRef.current;
              const played = playStairsDownWarning(ctx, isAfterStopConfirm);
              if (played) {
                // If speech audio has not started playing yet, queue it cleanly right after the 0.36s tone
                if (ctx && ctx.state !== "closed" && activeSourcesRef.current.size === 0) {
                  nextPlayTimeRef.current = Math.max(nextPlayTimeRef.current, ctx.currentTime + 0.34);
                }
                // Keep microphone muted across the warning tone + speaker echo tail
                micMutedUntilRef.current = Math.max(
                  micMutedUntilRef.current,
                  nowMs + 420 + MIC_SPEECH_TAIL_MS
                );
                postWalkEvent(walkSessionIdRef.current, "stairs_down_tone_played", {
                  source: "cloud",
                  promptType: msg.promptType ?? null,
                  excerpt: msg.excerpt ?? "",
                  audioAlreadyActive: activeSourcesRef.current.size > 0,
                });
              }
            }
          } else if (msg.type === "output_transcript" && msg.text) {
            if (Date.now() < muteIncomingAudioUntilRef.current) {
              return;
            }
            if (cloudReplyWatchdogRef.current !== null) {
              window.clearTimeout(cloudReplyWatchdogRef.current);
              cloudReplyWatchdogRef.current = null;
            }
            currentTurnTextRef.current += msg.text;
            setLatestText(currentTurnTextRef.current.trim());
          } else if (msg.type === "grounded_sources" && Array.isArray(msg.sources)) {
            const cleaned = msg.sources
              .filter((s): s is { title?: string; url: string; snippet?: string } =>
                Boolean(s && typeof s.url === "string" && /^https?:\/\//i.test(s.url))
              )
              .map((s) => ({
                title: (typeof s.title === "string" && s.title.trim()) || s.url,
                url: s.url,
                ...(typeof s.snippet === "string" && s.snippet.trim()
                  ? { snippet: s.snippet.trim() }
                  : {}),
              }));
            setGroundedSources(cleaned);
          } else if (msg.type === "request_location_refresh") {
            if (typeof navigator !== "undefined" && navigator.geolocation) {
              navigator.geolocation.getCurrentPosition(
                (pos) => {
                  const payload = {
                    latitude: pos.coords.latitude,
                    longitude: pos.coords.longitude,
                    accuracyMeters: pos.coords.accuracy || 25,
                    headingDeg:
                      typeof pos.coords.heading === "number" && Number.isFinite(pos.coords.heading)
                        ? pos.coords.heading
                        : null,
                  };
                  latestGeoRef.current = payload;
                  if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "location_context", ...payload }));
                  }
                },
                (err) => {
                  if (ws.readyState === WebSocket.OPEN && err.code === 1) {
                    ws.send(JSON.stringify({ type: "location_status", status: "denied" }));
                  }
                },
                { enableHighAccuracy: true, maximumAge: 10000, timeout: 2000 }
              );
            }
          } else if (msg.type === "turn_complete") {
            if (cloudReplyWatchdogRef.current !== null) {
              window.clearTimeout(cloudReplyWatchdogRef.current);
              cloudReplyWatchdogRef.current = null;
            }
            currentTurnTextRef.current = "";
            if (startupLockedRef.current) {
              startupTurnCompleteRef.current = true;
              recomputeStartupProgress();
            }
            if (activeSourcesRef.current.size === 0) {
              isSpeakingRef.current = false;
              setIsSpeaking(false);
              if (pendingEndAfterSpeechRef.current) {
                pendingEndAfterSpeechRef.current = false;
                teardownRef.current(true);
              } else {
                maybeFinishStartupCalibration("turn_complete_no_active_audio");
              }
            }
          } else if (msg.type === "interrupted") {
            currentTurnTextRef.current = "";
            stopPlayback();
          } else if (msg.type === "tool_call" && msg.name === "end_navigation_session" && msg.callId) {
            pendingEndAfterSpeechRef.current = true;
            ws.send(
              JSON.stringify({
                type: "tool_response",
                id: msg.callId,
                name: msg.name,
                response: { result: "OK" },
              })
            );
            window.setTimeout(() => {
              if (pendingEndAfterSpeechRef.current) {
                pendingEndAfterSpeechRef.current = false;
                teardownRef.current(true);
              }
            }, 3500);
          } else if (msg.type === "session_go_away") {
            scheduleReconnect(400, "Gemini Live goAway (roterar session)");
          } else if (msg.type === "session_closed" && msg.recoverable) {
            stopPlayback();
            scheduleReconnect(1000, msg.message || "session_closed");
          } else if (msg.type === "error") {
            postYoloTelemetry({
              sessionId: walkSessionIdRef.current,
              event: "live_error",
              phase: "error",
              stageText: "Molnlagret fel",
              errorText: msg.message || "Okänt Live-fel",
            });
            setError(msg.message || "Anslutningen avbröts.");
            teardownRef.current(false);
          }
        } catch {
          // Ignore malformed frame
        }
      };

      ws.onerror = () => {
        if (!runningRef.current || wsRef.current !== ws) return;
        setStatus("reconnecting");
      };

      ws.onclose = (ev) => {
        if (!runningRef.current || wsRef.current !== ws) return;
        scheduleReconnect(1200, `WebSocket onclose (kod ${ev.code}${ev.reason ? `: ${ev.reason}` : ""})`);
      };
    },
    [maybeFinishStartupCalibration, schedulePcm24kChunk, sendVideoFrame, stopPlayback]
  );

  const start = useCallback(async () => {
    if (runningRef.current) return;
    const newSid = `walk-${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}-${Math.random().toString(36).slice(2, 6)}`;
    walkSessionIdRef.current = newSid;
    walkStartedAtRef.current = Date.now();
    startupStartedAtRef.current = Date.now();
    startupLockedRef.current = true;
    startupTurnCompleteRef.current = false;
    cameraReadyRef.current = false;
    liveReadyRef.current = false;
    welcomePlayingRef.current = false;
    welcomeSpokenRef.current = false;
    countdownPlayingRef.current = false;
    loadingPromptSpokenRef.current = false;
    clearCountdownStepTimers();
    if (justUnlockedTimerRef.current !== null) {
      window.clearTimeout(justUnlockedTimerRef.current);
      justUnlockedTimerRef.current = null;
    }
    setCountdownNumber(null);
    setJustUnlocked(false);
    localWalkRecorder.startSession(newSid, APP_BUILD_ID, navigator.userAgent);
    postWalkEvent(newSid, "walk_started", {
      appBuildId: APP_BUILD_ID,
      ua: navigator.userAgent.slice(0, 140),
      screenWidth: window.screen?.width ?? 0,
      screenHeight: window.screen?.height ?? 0,
      screenAngle: window.screen?.orientation?.angle ?? 0,
    });
    setError(null);
    setLatestText("");
    setGroundedSources([]);
    setStartupStage("connecting");
    setStatus("connecting");
    recomputeStartupProgress();
    runningRef.current = true;
    (window as Window & { __ledsagareWalkActive?: boolean }).__ledsagareWalkActive = true;

    try {
      // 1. Create & start resuming AudioContexts synchronously inside the tap gesture (required on iOS Safari)
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const outCtx = new AudioCtx({ sampleRate: 24000 });
      const inCtx = new AudioCtx({ sampleRate: 16000 });
      outputAudioCtxRef.current = outCtx;
      inputAudioCtxRef.current = inCtx;
      nextPlayTimeRef.current = outCtx.currentTime;
      const audioResumePromise = Promise.all([
        outCtx.resume().catch(() => {}),
        inCtx.resume().catch(() => {}),
      ]);

      // 2. Request iOS motion/gyro permission FIRST while the synchronous tap gesture is active,
      //    and AWAIT it before getUserMedia() so the motion dialog NEVER gets buried behind camera/mic!
      const motionPerm = await requestDeviceMotionPermission();
      postWalkEvent(newSid, "motion_permission", {
        granted: motionPerm.granted,
        status: motionPerm.status,
        inIframe: motionPerm.inIframe,
      });
      await audioResumePromise;
      if (!runningRef.current) return;

      // Start loading local YOLO + WebGPU depth immediately in parallel with camera permission & startup
      initYoloWorkerRef.current();

      // Check BEFORE getUserMedia if a rear ultra-wide lens is already visible (never call getUserMedia twice on mobile!)
      let preferredWideDeviceId: string | undefined;
      try {
        if (navigator.mediaDevices?.enumerateDevices) {
          const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
          const ultraWideCam = devices.find(
            (d) =>
              d.kind === "videoinput" &&
              Boolean(d.deviceId) &&
              /ultra\s*wide|0\.5x|super\s*wide/i.test(d.label) &&
              !/front|user|selfie|face/i.test(d.label)
          );
          if (ultraWideCam?.deviceId) {
            preferredWideDeviceId = ultraWideCam.deviceId;
          }
        }
      } catch {
        // Ignore enumerateDevices errors and fall back to facingMode: environment
      }

      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: preferredWideDeviceId
            ? {
                deviceId: { ideal: preferredWideDeviceId },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              }
            : {
                facingMode: { ideal: "environment" },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              },
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      }

      if (!runningRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      // Safely set the widest hardware zoom on the single active video track (never open a second camera stream)
      try {
        const videoTrack = stream.getVideoTracks()[0];
        if (videoTrack && typeof videoTrack.getCapabilities === "function") {
          const caps = videoTrack.getCapabilities() as MediaTrackCapabilities & {
            zoom?: { min?: number; max?: number };
          };
          if (caps.zoom && typeof caps.zoom.min === "number") {
            await videoTrack
              .applyConstraints({
                advanced: [{ zoom: caps.zoom.min } as MediaTrackConstraintSet],
              })
              .catch(() => {});
          }
        }
      } catch {
        // Keep current track cleanly if zoom constraint is unsupported
      }

      mediaStreamRef.current = stream;
      cameraStartedAtRef.current = Date.now();
      cameraReadyRef.current = true;
      recomputeStartupProgress();

      try {
        const vt = stream.getVideoTracks()[0];
        const settings = vt && typeof vt.getSettings === "function" ? vt.getSettings() : {};
        let torchSupported = false;
        if (vt && typeof vt.getCapabilities === "function") {
          const caps = vt.getCapabilities() as MediaTrackCapabilities & { torch?: boolean };
          torchSupported = Boolean(caps.torch);
        }
        torchSupportedRef.current = torchSupported;
        torchOnRef.current = false;
        torchBusyRef.current = false;
        torchDarkStreakRef.current = 0;
        torchBrightStreakRef.current = 0;
        torchLastChangedAtRef.current = 0;
        postWalkEvent(walkSessionIdRef.current, "camera_started", {
          label: vt?.label ?? "",
          facingMode: settings.facingMode ?? "unknown",
          width: settings.width ?? 0,
          height: settings.height ?? 0,
          frameRate: settings.frameRate ?? 0,
          torchSupported,
          screenAngle: window.screen?.orientation?.angle ?? 0,
        });
      } catch {
        // Ignore camera metadata log errors
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        void videoRef.current.play().catch(() => {});
      }

      if (!roomDetectorRef.current) {
        roomDetectorRef.current = new RoomChangeDetector();
      } else {
        roomDetectorRef.current.reset();
      }

      if (!gaitDetectorRef.current) {
        gaitDetectorRef.current = new WalkingGaitDetector();
      }
      gaitDetectorRef.current.start();

      if (!controlLayerRef.current) {
        controlLayerRef.current = new ControlLayer();
      } else {
        controlLayerRef.current.reset();
      }

      // Enter strictly silent 0–100% locked loading gate:
      // ZERO welcome chatter, ZERO Gemini speech, ZERO visible app controls until 100% of models are loaded & warmed up!
      setStatus("calibrating");
      setStartupStage("downloading");
      setLatestText("");
      if (startupUnlockTimerRef.current !== null) {
        window.clearTimeout(startupUnlockTimerRef.current);
      }
      // Generous failsafe (140s) for cold 4G downloads so 3D depth is never prematurely skipped,
      // while still never letting the user stay permanently stuck if a download fails.
      const scheduleStartupFailsafe = (delayMs: number, extensionsLeft: number) => {
        startupUnlockTimerRef.current = window.setTimeout(() => {
          startupUnlockTimerRef.current = null;
          if (!startupLockedRef.current || !runningRef.current) return;
          if (extensionsLeft > 0 && countdownPlayingRef.current) {
            scheduleStartupFailsafe(5000, extensionsLeft - 1);
            return;
          }
          if (yoloReadyRef.current) {
            if (!depthReadyRef.current) {
              depthFailedRef.current = true;
            }
            maybeFinishStartupCalibrationRef.current("failsafe_timeout");
          } else {
            setError(
              "Nedladdningen av hinderdetekteringen tog för lång tid. Kontrollera nätverket och försök igen."
            );
            teardownRef.current(false);
          }
        }, delayMs);
      };
      scheduleStartupFailsafe(140000, 3);

      // Connect Gemini Live WebSocket silently in the background (stays 100% quiet until 100% + countdown unlock)
      connectSocket(false);

      // Ensure local vision worker is initialized (or immediately check if prewarmed cache already reached 100%!)
      if (yoloInitTimerRef.current !== null) {
        window.clearTimeout(yoloInitTimerRef.current);
        yoloInitTimerRef.current = null;
      }
      if (!yoloWorkerRef.current) {
        initYoloWorkerRef.current();
      } else if (yoloReadyRef.current) {
        recomputeStartupProgress();
        dispatchNextYoloFrameRef.current();
        maybeFinishStartupCalibrationRef.current("prewarmed_models_ready");
      }

      // Keep screen awake during active testing
      const navWithWake = navigator as Navigator & {
        wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> };
      };
      if (navWithWake.wakeLock) {
        navWithWake.wakeLock
          .request("screen")
          .then((lock) => {
            wakeLockRef.current = lock;
          })
          .catch(() => {});
      }

      if (typeof navigator !== "undefined" && navigator.geolocation) {
        try {
          geoWatchIdRef.current = navigator.geolocation.watchPosition(
            (pos) => {
              const payload = {
                latitude: pos.coords.latitude,
                longitude: pos.coords.longitude,
                accuracyMeters: pos.coords.accuracy || 25,
                headingDeg:
                  typeof pos.coords.heading === "number" && Number.isFinite(pos.coords.heading)
                    ? pos.coords.heading
                    : null,
              };
              latestGeoRef.current = payload;
              const liveWs = wsRef.current;
              if (liveWs && liveWs.readyState === WebSocket.OPEN && liveReadyRef.current) {
                liveWs.send(JSON.stringify({ type: "location_context", ...payload }));
              }
            },
            (err) => {
              const liveWs = wsRef.current;
              if (
                err.code === 1 &&
                liveWs &&
                liveWs.readyState === WebSocket.OPEN &&
                liveReadyRef.current
              ) {
                liveWs.send(JSON.stringify({ type: "location_status", status: "denied" }));
              }
            },
            { enableHighAccuracy: true, maximumAge: 15000, timeout: 10000 }
          );
        } catch {
          // Ignore if geolocation unavailable
        }
      }

      // Strict half-duplex echo-free 16kHz PCM mic uplink:
      // Completely mutes microphone while ANY local or cloud audio plays (+ 1350ms hardware/room echo tail)
      // and during automatic-prompt round-trips, and uses speech-band VAD (320-3500 Hz + ZCR)
      // with a 3-packet pre-roll buffer so footsteps/rustling never trigger hallucinated ASR turns.
      const handleMicPacket = (packet: Uint8Array<ArrayBuffer> | ArrayBuffer) => {
        const ws = wsRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN || ws.bufferedAmount > 128_000) return;

        const now = Date.now();
        const appSpeakingNow =
          startupLockedRef.current ||
          welcomePlayingRef.current ||
          isSpeakingRef.current ||
          activeSourcesRef.current.size > 0 ||
          now < localSpeechUntilRef.current ||
          now < cloudAudioEndAtRef.current + MIC_SPEECH_TAIL_MS ||
          now < awaitingCloudReplyUntilRef.current ||
          now < micMutedUntilRef.current;

        if (appSpeakingNow) {
          micLoudStreakRef.current = 0;
          micPrerollRef.current = [];
          micGateOpenUntilRef.current = 0;
          micTrailUntilRef.current = 0;
          if (micStreamOpenRef.current) {
            micStreamOpenRef.current = false;
            ws.send(JSON.stringify({ type: "audio_stream_end" }));
          }
          return;
        }

        const { rms, speechBandRms, zcr } = analyzePcm16VoicePacket(packet);
        const gateAlreadyOpen = now <= micGateOpenUntilRef.current;
        const speechBandRatio = speechBandRms / Math.max(0.0001, rms);
        const isVoiceOpenCandidate =
          rms >= MIC_RMS_OPEN &&
          speechBandRms >= MIC_SPEECH_RMS_OPEN &&
          speechBandRatio >= 0.46 &&
          zcr >= 0.025 &&
          zcr <= 0.36;
        const isVoiceHoldCandidate =
          rms >= MIC_RMS_HOLD &&
          speechBandRms >= MIC_SPEECH_RMS_HOLD &&
          speechBandRatio >= 0.40 &&
          zcr >= 0.02 &&
          zcr <= 0.42;

        if (gateAlreadyOpen) {
          if (isVoiceHoldCandidate) {
            lastUserVoiceAtRef.current = now;
            micGateOpenUntilRef.current = now + MIC_HANGOVER_MS;
            micTrailUntilRef.current = micGateOpenUntilRef.current + MIC_TRAIL_SILENCE_MS;
          }
        } else {
          // Maintain a 5-packet (~320ms) pre-roll ring buffer so the opening syllable at chest distance is never clipped
          micPrerollRef.current.push(packet);
          if (micPrerollRef.current.length > 5) {
            micPrerollRef.current.shift();
          }

          if (isVoiceOpenCandidate) {
            micLoudStreakRef.current += 1;
            // Require 3 voice-band packets (~192ms) with gradual decay across brief consonant stops
            if (micLoudStreakRef.current >= 3) {
              lastUserVoiceAtRef.current = now;
              micGateOpenUntilRef.current = now + MIC_HANGOVER_MS;
              micTrailUntilRef.current = micGateOpenUntilRef.current + MIC_TRAIL_SILENCE_MS;
              postWalkEvent(walkSessionIdRef.current, "mic_gate_opened", {
                rms: Number(rms.toFixed(3)),
                speechBandRms: Number(speechBandRms.toFixed(3)),
                speechRatio: Number(speechBandRatio.toFixed(2)),
                zcr: Number(zcr.toFixed(3)),
              });
              // Flush pre-roll packets (excluding current packet, sent below) to preserve the start of the word
              const preroll = micPrerollRef.current.slice(0, -1);
              micPrerollRef.current = [];
              for (const pre of preroll) {
                micStreamOpenRef.current = true;
                ws.send(pre);
              }
              if (now - lastFrameSentAtRef.current > 1100) {
                void sendVideoFrame();
              }
            }
          } else {
            micLoudStreakRef.current = Math.max(0, micLoudStreakRef.current - 1);
          }
        }

        if (now <= micGateOpenUntilRef.current) {
          micStreamOpenRef.current = true;
          ws.send(packet);
        } else if (now <= micTrailUntilRef.current) {
          micStreamOpenRef.current = true;
          const byteLen = packet instanceof ArrayBuffer ? packet.byteLength : packet.byteLength;
          ws.send(createSilentPcm16Packet(byteLen));
        } else if (micStreamOpenRef.current) {
          // Explicitly tell Gemini Live that the user stopped speaking AND reserve 2.6s so walk_ahead
          // never stomps over Gemini's reply to the user's question!
          micStreamOpenRef.current = false;
          micLoudStreakRef.current = 0;
          micPrerollRef.current = [];
          awaitingCloudReplyUntilRef.current = Math.max(
            awaitingCloudReplyUntilRef.current,
            now + 2600
          );
          ws.send(JSON.stringify({ type: "audio_stream_end" }));
        }
      };

      const micSource = inCtx.createMediaStreamSource(stream);
      let workletReady = false;
      if (inCtx.audioWorklet) {
        try {
          const url = createMicWorkletBlobUrl();
          micWorkletUrlRef.current = url;
          await inCtx.audioWorklet.addModule(url);
          const workletNode = new AudioWorkletNode(inCtx, "pcm16-mic-processor");
          workletNode.port.onmessage = (ev) => {
            if (ev.data instanceof ArrayBuffer) {
              handleMicPacket(ev.data);
            }
          };
          micSource.connect(workletNode);
          micWorkletNodeRef.current = workletNode;
          workletReady = true;
        } catch {
          workletReady = false;
        }
      }

      if (!workletReady) {
        const processor = inCtx.createScriptProcessor(2048, 1, 1);
        processor.onaudioprocess = (ev) => {
          const packet = float32ToPcm16BinaryPacket(
            ev.inputBuffer.getChannelData(0),
            inCtx.sampleRate
          );
          handleMicPacket(packet);
        };
        micSource.connect(processor);
        processor.connect(inCtx.destination);
        micProcessorRef.current = processor;
      }

      // Clean 300ms loop: updates gait & zero-VRAM close-wall guard ALWAYS (even offline!),
      // and paces cloud look-ahead / turns / new-room descriptions cleanly when online.
      sampleTimerRef.current = window.setInterval(() => {
        if (!runningRef.current) return;
        const video = videoRef.current;
        const detector = roomDetectorRef.current;
        const gait = gaitDetectorRef.current;
        const control = controlLayerRef.current;
        if (!video || !detector) return;

        const sample = detector.sample(video);
        latestAvgLumaRef.current = sample.avgLuma;
        const now = Date.now();
        gait?.updateVisualMotion(sample.motionPercent, sample.panStepPx, false, sample.roomDriftPercent);
        const telemetry = gait?.getTelemetry();

        // Automatic low-light flashlight (torch) with clean hysteresis so it never flickers at dusk
        if (
          torchSupportedRef.current &&
          !torchBusyRef.current &&
          now - torchLastChangedAtRef.current >= TORCH_MIN_SWITCH_MS
        ) {
          if (!torchOnRef.current) {
            if (sample.avgLuma <= TORCH_ON_LUMA) {
              torchDarkStreakRef.current += 1;
              torchBrightStreakRef.current = 0;
              if (torchDarkStreakRef.current >= TORCH_ON_STREAK) {
                void setCameraTorch(true, sample.avgLuma, "low_light");
              }
            } else {
              torchDarkStreakRef.current = 0;
            }
          } else {
            if (sample.avgLuma >= TORCH_OFF_LUMA) {
              torchBrightStreakRef.current += 1;
              torchDarkStreakRef.current = 0;
              if (torchBrightStreakRef.current >= TORCH_OFF_STREAK) {
                void setCameraTorch(false, sample.avgLuma, "bright_light");
              }
            } else {
              torchBrightStreakRef.current = 0;
            }
          }
        }

        // While locked in startup welcome & room description, keep calibrating sensors silently — zero alerts or triggers
        if (startupLockedRef.current) {
          return;
        }

        // Zero-VRAM local close-wall / closed-door barrier guard (backup ONLY when 3D depth is unavailable/stale)
        if (control && telemetry) {
          const barrierDecision = control.evaluateVisualBarrier(sample.barrier, telemetry, now);
          if (barrierDecision && barrierDecision.action !== "none") {
            handleLocalDecisionRef.current(barrierDecision, telemetry, yoloCanvasRef.current);
          }
        }

        const ws = wsRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;

        const userSpeaking = now <= micGateOpenUntilRef.current;
        const walkingNow = Boolean(
          telemetry?.state === "walking" || telemetry?.sustainedWalking
        );

        // Remember whether the user actually walked since the last room/view description
        if (telemetry?.sustainedWalking || (telemetry?.stepCountRecent ?? 0) >= 2) {
          hadWalkedSinceAnchorRef.current = true;
        }

        // Realistic handheld stationary dwell (real standing iPhone hand sway is 8-16% motionPercent)
        if (!walkingNow && telemetry?.state === "standing" && sample.motionPercent <= 18) {
          if (stationarySinceRef.current === 0) {
            stationarySinceRef.current = now;
          }
        } else {
          stationarySinceRef.current = 0;
        }
        const stationaryDwellMs =
          stationarySinceRef.current > 0 ? now - stationarySinceRef.current : 0;

        const sendPeriodicFrameIfDue = () => {
          const frameIntervalMs = walkingNow ? 1800 : sample.motionPercent >= 12 ? 3200 : 0;
          if (frameIntervalMs > 0 && now - lastFrameSentAtRef.current >= frameIntervalMs) {
            void sendVideoFrame();
          }
        };

        if (userSpeaking || control?.isCloudLocked(now)) {
          detector.resetStreak();
          staleWalkStreakRef.current = 0;
          walkDriftStreakRef.current = 0;
          sendPeriodicFrameIfDue();
          return;
        }

        // Never fire automatic cloud prompts while user is speaking, during trailing silence, or within 4.2s of user speech!
        const userVoiceActiveOrPending =
          micStreamOpenRef.current ||
          now <= micGateOpenUntilRef.current ||
          now <= micTrailUntilRef.current ||
          now - lastUserVoiceAtRef.current < 4200;

        if (userVoiceActiveOrPending) {
          staleWalkStreakRef.current = 0;
          walkDriftStreakRef.current = 0;
          sendPeriodicFrameIfDue();
          return;
        }

        // If the guide is still speaking an older description while the user already walked far into a new space,
        // preempt cleanly and jump ahead with a fast 1-phrase forward look-ahead so she stays ahead of the feet.
        if (isSpeakingRef.current || now < awaitingCloudReplyUntilRef.current) {
          detector.resetStreak();
          walkDriftStreakRef.current = 0;
          const canPreemptStale =
            isSpeakingRef.current &&
            walkingNow &&
            !sample.isDarkOrBlocked &&
            sample.roomDriftPercent >= 66 &&
            now - lastRoomSentAtRef.current >= 7200 &&
            now - lastManualDescribeAtRef.current >= 6500 &&
            now - lastUserVoiceAtRef.current >= 10000;
          if (canPreemptStale) {
            staleWalkStreakRef.current += 1;
            if (staleWalkStreakRef.current >= 3) {
              staleWalkStreakRef.current = 0;
              muteIncomingAudioUntilRef.current = now + 220;
              stopPlayback();
              currentTurnTextRef.current = "";
              detector.markDescribed(video);
              gait?.resetGyroTurnAnchor();
              hadWalkedSinceAnchorRef.current = false;
              lastRoomSentAtRef.current = now;
              awaitingCloudReplyUntilRef.current = now + 1800;
              void sendVideoFrame().then((sent) => {
                if (!sent || !runningRef.current) return;
                const checkNow = Date.now();
                if (
                  startupLockedRef.current ||
                  controlLayerRef.current?.isCloudLocked(checkNow) ||
                  checkNow < localSpeechUntilRef.current
                ) {
                  return;
                }
                if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                  const holdCheck = controlLayerRef.current?.shouldHoldBackCloudNarration(checkNow);
                  if (holdCheck?.holdBack) {
                    return;
                  }
                  const tNow = gaitDetectorRef.current?.getTelemetry();
                  const syncContext =
                    controlLayerRef.current?.buildCloudSyncContext(tNow, checkNow) ?? null;
                  wsRef.current.send(
                    JSON.stringify({
                      type: "walk_ahead",
                      interrupt: true,
                      pitchDeg: tNow?.cameraPitchDeg ?? null,
                      speedMps: tNow?.speedMps ?? null,
                      motionState: tNow?.state ?? null,
                      syncContext,
                    })
                  );
                }
              });
            }
          } else {
            staleWalkStreakRef.current = 0;
            sendPeriodicFrameIfDue();
          }
          return;
        }

        staleWalkStreakRef.current = 0;
        const postSpeechGapMs =
          lastTurnEndedAtRef.current > 0 ? now - lastTurnEndedAtRef.current : 99999;

        const scheduleGuardedCloudPrompt = (
          payload: Record<string, unknown>,
          delayMs: number
        ) => {
          if (pendingCloudPromptTimerRef.current !== null) {
            window.clearTimeout(pendingCloudPromptTimerRef.current);
            pendingCloudPromptTimerRef.current = null;
          }
          // Reserve the cloud channel against duplicate room ticks, while letting THIS scheduled timer fire
          // unless a newer reservation (e.g. user voice or stop-after-orientation) supersedes it!
          const myReservation = Date.now() + 1800;
          awaitingCloudReplyUntilRef.current = myReservation;
          void sendVideoFrame().then((sent) => {
            if (!sent || !runningRef.current) {
              if (awaitingCloudReplyUntilRef.current === myReservation) {
                awaitingCloudReplyUntilRef.current = 0;
              }
              return;
            }
            const afterEncodeNow = Date.now();
            if (
              startupLockedRef.current ||
              awaitingCloudReplyUntilRef.current > myReservation ||
              controlLayerRef.current?.isCloudLocked(afterEncodeNow) ||
              afterEncodeNow < localSpeechUntilRef.current
            ) {
              if (awaitingCloudReplyUntilRef.current === myReservation) {
                awaitingCloudReplyUntilRef.current = 0;
              }
              return;
            }
            pendingCloudPromptTimerRef.current = window.setTimeout(() => {
              pendingCloudPromptTimerRef.current = null;
              const fireNow = Date.now();
              const holdNow = controlLayerRef.current?.shouldHoldBackCloudNarration(fireNow);
              if (
                !runningRef.current ||
                startupLockedRef.current ||
                isSpeakingRef.current ||
                micStreamOpenRef.current ||
                fireNow <= micGateOpenUntilRef.current ||
                fireNow <= micTrailUntilRef.current ||
                fireNow - lastUserVoiceAtRef.current < 4200 ||
                awaitingCloudReplyUntilRef.current > myReservation ||
                controlLayerRef.current?.isCloudLocked(fireNow) ||
                holdNow?.holdBack ||
                fireNow < localSpeechUntilRef.current
              ) {
                if (holdNow?.holdBack && fireNow - lastCloudHoldbackLogAtRef.current >= 3000) {
                  lastCloudHoldbackLogAtRef.current = fireNow;
                  const tHold = gaitDetectorRef.current?.getTelemetry();
                  postWalkEvent(walkSessionIdRef.current, "cloud_prompt_held_back", {
                    promptType: String(payload.type || "cloud"),
                    reason: holdNow.reason,
                    tempo: controlLayerRef.current?.getWalkingTempo() ?? "stationary",
                    speedMps: tHold?.speedMps ?? null,
                  });
                }
                if (awaitingCloudReplyUntilRef.current === myReservation) {
                  awaitingCloudReplyUntilRef.current = 0;
                }
                return;
              }
              if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                awaitingCloudReplyUntilRef.current = fireNow + 1800;
                walkDriftStreakRef.current = 0;
                if (videoRef.current) {
                  roomDetectorRef.current?.markDescribed(videoRef.current);
                }
                gaitDetectorRef.current?.resetGyroTurnAnchor();
                hadWalkedSinceAnchorRef.current = false;
                lastRoomSentAtRef.current = fireNow;
                const tNow = gaitDetectorRef.current?.getTelemetry();
                const syncContext =
                  controlLayerRef.current?.buildCloudSyncContext(tNow, fireNow) ?? null;
                wsRef.current.send(
                  JSON.stringify({
                    ...payload,
                    pitchDeg: tNow?.cameraPitchDeg ?? null,
                    speedMps: tNow?.speedMps ?? null,
                    motionState: tNow?.state ?? null,
                    syncContext,
                  })
                );
                const pType = String(payload.type || "cloud");
                if (
                  pType === "new_room" ||
                  pType === "turn_view" ||
                  fireNow - lastCloudSnapAtRef.current >= 12_000
                ) {
                  lastCloudSnapAtRef.current = fireNow;
                  const cloudSnap = captureCompactSnapshotDataUrl(videoRef.current, 320, 0.52);
                  localWalkRecorder.recordEvent(
                    walkSessionIdRef.current,
                    "client",
                    `cloud_prompt_${pType}`,
                    {
                      speedMps: tNow?.speedMps ?? null,
                      motionState: tNow?.state ?? null,
                      tempo: syncContext?.tempo ?? null,
                      syncObstacles: syncContext?.obstacles?.length ?? 0,
                      depthHint: syncContext?.depthHint ?? null,
                      hadRecentLocalWarning: Boolean(syncContext?.recentLocalWarning),
                      pitchDeg: tNow?.cameraPitchDeg ?? null,
                    },
                    cloudSnap
                  );
                }
                // Half-open mobile socket watchdog: if server sends zero audio/text within 7.5s, reconnect cleanly!
                if (cloudReplyWatchdogRef.current !== null) {
                  window.clearTimeout(cloudReplyWatchdogRef.current);
                }
                const sentWs = wsRef.current;
                cloudReplyWatchdogRef.current = window.setTimeout(() => {
                  cloudReplyWatchdogRef.current = null;
                  if (
                    runningRef.current &&
                    wsRef.current === sentWs &&
                    sentWs.readyState === WebSocket.OPEN &&
                    !isSpeakingRef.current
                  ) {
                    try {
                      sentWs.close(4001, "cloud_reply_timeout");
                    } catch {
                      // Ignore close error
                    }
                  }
                }, 7500);
              }
            }, delayMs);
          });
        };

        // Update Layer 3 dynamic walking tempo (stationary | slow | normal | fast) with hysteresis
        const currentTempo =
          controlLayerRef.current?.updateWalkingTempo(telemetry, now) ?? "stationary";
        const walkDriftThreshold =
          currentTempo === "slow" ? 22 : currentTempo === "fast" ? 34 : 26;
        const dynamicWalkCooldownMs =
          currentTempo === "slow"
            ? 3000
            : currentTempo === "fast"
              ? 5600
              : WALK_AHEAD_COOLDOWN_MS;
        const dynamicWalkGapMs =
          currentTempo === "slow"
            ? 1800
            : currentTempo === "fast"
              ? 3400
              : WALK_AHEAD_POST_SPEECH_GAP_MS;
        const dynamicHeartbeatMs =
          currentTempo === "slow" ? 6000 : currentTempo === "fast" ? 10500 : 7800;
        const dynamicRoomCooldownMs =
          currentTempo === "slow" ? 4000 : currentTempo === "fast" ? 5500 : ROOM_COOLDOWN_MS;

        // If YOLO or 3D depth sees an imminent corridor hazard (<= 2.5s TTC), hold back automatic
        // background narration so cloud never starts a sentence right before a local "Stanna!"
        const preHold = controlLayerRef.current?.shouldHoldBackCloudNarration(now);
        if (preHold?.holdBack) {
          if (now - lastCloudHoldbackLogAtRef.current >= 3000) {
            lastCloudHoldbackLogAtRef.current = now;
            postWalkEvent(walkSessionIdRef.current, "cloud_prompt_held_back", {
              promptType: "auto_precheck",
              reason: preHold.reason,
              tempo: currentTempo,
              speedMps: telemetry?.speedMps ?? null,
            });
          }
          sendPeriodicFrameIfDue();
          return;
        }

        // Suppress automatic cloud prompts in pitch blackness, during the 1.5s auto-exposure settle
        // window right after the flashlight turns on, or when phone is tilted steeply down (<= -54°)
        // toward user's own shoes while lowering the phone to tap the screen.
        const torchSettling =
          torchOnRef.current && now - torchLastChangedAtRef.current < 1500;
        const tooDarkForCloud =
          sample.isDarkOrBlocked || sample.avgLuma < 8 || torchSettling;
        const pointingSteeplyAtFeet =
          telemetry?.cameraPitchDeg !== null &&
          telemetry?.cameraPitchDeg !== undefined &&
          telemetry.cameraPitchDeg <= -54;

        if (tooDarkForCloud || pointingSteeplyAtFeet) {
          walkDriftStreakRef.current = 0;
          detector.resetStreak();
          sendPeriodicFrameIfDue();
          return;
        }

        // 1. Turned in place in the same room (didn't walk) -> ONE short sentence ("turn_view")
        const gyroTurnReady =
          Boolean(telemetry?.hasGyro) &&
          (telemetry?.gyroTurnDeg ?? 0) >= 55 &&
          !walkingNow &&
          !hadWalkedSinceAnchorRef.current &&
          sample.roomDriftPercent >= 18 &&
          sample.motionPercent <= 20;

        const visualTurnFallbackReady =
          !telemetry?.hasGyro &&
          !walkingNow &&
          !hadWalkedSinceAnchorRef.current &&
          sample.visualTurnAccum >= 16 &&
          sample.roomDriftPercent >= 18;

        if (
          (gyroTurnReady || visualTurnFallbackReady) &&
          now - lastRoomSentAtRef.current >= TURN_COOLDOWN_MS &&
          postSpeechGapMs >= TURN_POST_SPEECH_GAP_MS
        ) {
          scheduleGuardedCloudPrompt({ type: "turn_view" }, 70);
          return;
        }

        // 2. Entered a new room (brief >= 350ms pause OR slow-pace entry with strong scene shift) -> room overview ("new_room")
        const pausedNewRoom =
          !walkingNow &&
          hadWalkedSinceAnchorRef.current &&
          stationaryDwellMs >= STATIONARY_DWELL_FOR_NEW_ROOM_MS &&
          sample.roomDriftPercent >= 24;

        const slowWalkNewRoom =
          walkingNow &&
          currentTempo === "slow" &&
          hadWalkedSinceAnchorRef.current &&
          sample.newRoomReady &&
          sample.roomDriftPercent >= 44;

        if (
          (pausedNewRoom || slowWalkNewRoom) &&
          now - lastRoomSentAtRef.current >= dynamicRoomCooldownMs &&
          postSpeechGapMs >= NEW_ROOM_POST_SPEECH_GAP_MS
        ) {
          scheduleGuardedCloudPrompt({ type: "new_room" }, 90);
          return;
        }

        // 3. Actively walking forward into a new view -> tempo-adaptive look-ahead ("walk_ahead")
        if (walkingNow && sample.roomDriftPercent >= walkDriftThreshold) {
          walkDriftStreakRef.current = Math.min(10, walkDriftStreakRef.current + 1);
        } else {
          walkDriftStreakRef.current = 0;
        }

        const walkDriftTriggered =
          (sample.newRoomReady || walkDriftStreakRef.current >= 3) &&
          sample.roomDriftPercent >= walkDriftThreshold &&
          now - lastRoomSentAtRef.current >= dynamicWalkCooldownMs &&
          postSpeechGapMs >= dynamicWalkGapMs;

        const walkCorridorHeartbeat =
          Boolean(telemetry?.sustainedWalking || (telemetry?.stepCountRecent ?? 0) >= 2) &&
          sample.roomDriftPercent >= 14 &&
          now - lastRoomSentAtRef.current >= dynamicHeartbeatMs &&
          postSpeechGapMs >= Math.max(2200, dynamicWalkGapMs);

        if (walkingNow && (walkDriftTriggered || walkCorridorHeartbeat)) {
          scheduleGuardedCloudPrompt({ type: "walk_ahead" }, 60);
          return;
        }

        sendPeriodicFrameIfDue();
      }, ROOM_SAMPLE_MS);

      // Layer 1 watchdog: keeps self-paced YOLO loop running after camera tilt pause or tab resume
      yoloTimerRef.current = window.setInterval(() => {
        if (!runningRef.current) return;
        if (yoloReadyRef.current) {
          dispatchNextYoloFrameRef.current();
        }
      }, YOLO_WATCHDOG_MS);
    } catch (err) {
      const message =
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Kamera eller mikrofon nekades. Tillåt åtkomst i webbläsaren och försök igen."
          : err instanceof Error
            ? err.message
            : "Kunde inte starta kamera och mikrofon.";
      setError(message);
      teardown(false);
    }
  }, [connectSocket, maybeFinishStartupCalibration, sendVideoFrame, setCameraTorch, stopPlayback, teardown]);

  const stop = useCallback(() => {
    if (startupLockedRef.current) return;
    teardown(true);
  }, [teardown]);

  const describeNow = useCallback(() => {
    const ws = wsRef.current;
    if (!runningRef.current || startupLockedRef.current || !ws || ws.readyState !== WebSocket.OPEN) return;
    cancelLocalSpeech();
    localSpeechUntilRef.current = 0;
    cloudAudioEndAtRef.current = 0;
    stopPlayback();
    currentTurnTextRef.current = "";
    staleWalkStreakRef.current = 0;
    walkDriftStreakRef.current = 0;
    hadWalkedSinceAnchorRef.current = false;
    roomDetectorRef.current?.markDescribed(videoRef.current);
    gaitDetectorRef.current?.resetGyroTurnAnchor();
    const now = Date.now();
    lastRoomSentAtRef.current = now;
    lastManualDescribeAtRef.current = now;
    void sendVideoFrame().then(() => {
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        const nowSend = Date.now();
        const tNow = gaitDetectorRef.current?.getTelemetry();
        const syncContext = controlLayerRef.current?.buildCloudSyncContext(tNow, nowSend) ?? null;
        wsRef.current.send(
          JSON.stringify({
            type: "describe_now",
            pitchDeg: tNow?.cameraPitchDeg ?? null,
            speedMps: tNow?.speedMps ?? null,
            motionState: tNow?.state ?? null,
            syncContext,
          })
        );
      }
    });
  }, [sendVideoFrame, stopPlayback]);

  useEffect(() => {
    return () => {
      teardownRef.current(false);
      if (yoloWorkerRef.current) {
        try {
          yoloWorkerRef.current.postMessage({ type: "dispose" });
          yoloWorkerRef.current.terminate();
        } catch {
          // Ignore terminate error
        }
        yoloWorkerRef.current = null;
        yoloReadyRef.current = false;
        depthReadyRef.current = false;
      }
    };
  }, []);

  return {
    status,
    startupStage,
    startupProgress,
    startupProgressLabel,
    countdownNumber,
    justUnlocked,
    isSpeaking,
    latestText,
    groundedSources,
    error,
    videoRef,
    start,
    stop,
    describeNow,
  };
}

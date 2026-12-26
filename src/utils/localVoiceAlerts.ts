import type { ObstacleDirection } from "./controlLayer";

/**
 * Formats an obstacle distance in natural everyday Swedish (whole or half meters, or decimeters/steps under 1m).
 * Never uses clock-face directions or decimal jargon.
 */
export function formatSwedishDistance(meters: number): string {
  const roundedHalf = Math.max(0.5, Math.round(meters * 2) / 2);
  if (roundedHalf <= 0.5) return "en halv meter";
  if (roundedHalf === 1.0) return "en meter";
  if (roundedHalf === 1.5) return "en och en halv meter";
  if (roundedHalf === 2.0) return "två meter";
  if (roundedHalf === 2.5) return "två och en halv meter";
  if (roundedHalf === 3.0) return "tre meter";
  return `${Math.round(roundedHalf)} meter`;
}

export function formatSwedishDirection(direction: ObstacleDirection): string {
  if (direction === "left") return "snett till vänster";
  if (direction === "right") return "snett till höger";
  return "rakt fram";
}

function capitalizeFirst(text: string): string {
  if (!text) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Short calm Level 2 (caution) phrasing, e.g. "Stol, två meter." or "Cykel snett till vänster, två meter." */
export function buildCautionPhrase(
  labelSv: string,
  direction: ObstacleDirection,
  approxMeters: number
): string {
  const dist = formatSwedishDistance(approxMeters);
  const label = capitalizeFirst(labelSv);
  if (direction === "center") {
    return `${label}, ${dist}.`;
  }
  return `${label} ${formatSwedishDirection(direction)}, ${dist}.`;
}

/** Short urgent Level 1 (stop) fallback phrasing when offline, e.g. "Stanna! Stol rakt fram." */
export function buildOfflineStopPhrase(labelSv: string, direction: ObstacleDirection): string {
  return `Stanna! ${capitalizeFirst(labelSv)} ${formatSwedishDirection(direction)}.`;
}

let cachedSvVoice: SpeechSynthesisVoice | null = null;

function pickSwedishVoice(): SpeechSynthesisVoice | null {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return null;
  if (cachedSvVoice) return cachedSvVoice;
  try {
    const voices = window.speechSynthesis.getVoices();
    const svVoices = voices.filter((v) => /^sv(-SE)?/i.test(v.lang));
    if (svVoices.length > 0) {
      // Prefer local on-device voices so alerts work 100% offline with lowest latency
      cachedSvVoice = svVoices.find((v) => v.localService) ?? svVoices[0];
    }
  } catch {
    // Ignore voice lookup errors
  }
  return cachedSvVoice;
}

/** Cancels any ongoing local SpeechSynthesis utterance immediately (e.g., when Stop preempts Caution). */
export function cancelLocalSpeech(): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // Ignore
  }
}

/**
 * Speaks a short Swedish safety phrase 100% locally on the device (zero network dependency).
 * Priority enforcement: always cancels lower-priority local utterances before speaking.
 */
export function speakLocalSwedish(text: string, urgent = false): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "sv-SE";
    utter.rate = urgent ? 1.16 : 1.08;
    utter.pitch = 1.0;
    utter.volume = 1.0;
    const voice = pickSwedishVoice();
    if (voice) {
      utter.voice = voice;
    }
    window.speechSynthesis.speak(utter);
  } catch {
    // Non-fatal on browsers without SpeechSynthesis
  }
}

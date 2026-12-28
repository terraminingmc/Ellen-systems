import { useState } from "react";

const LATEST_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-latest.ipa";

const ALTLOAD_DEEP_LINK = `altload://install?url=${encodeURIComponent(LATEST_IPA_URL)}`;

function fallbackCopy(text: string): boolean {
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.className = "fixed -top-96 left-0 opacity-0";
  document.body.appendChild(textarea);
  textarea.focus();
  textarea.select();
  textarea.setSelectionRange(0, text.length);
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(textarea);
  return ok;
}

async function copyTextReliably(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return fallbackCopy(text);
    }
  }
  return fallbackCopy(text);
}

function speakStatus(message: string) {
  try {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(message);
      u.lang = "sv-SE";
      window.speechSynthesis.speak(u);
    }
  } catch {
    // VoiceOver live region announces state
  }
}

export function CopyHubPage() {
  const [copied, setCopied] = useState(false);

  const handleCopyLatestIpa = async () => {
    const ok = await copyTextReliably(LATEST_IPA_URL);
    if (ok) {
      setCopied(true);
      speakStatus("Klart! Den fasta länken Ledsagare latest är kopierad. Klistra in en gång i Apple Genvägar.");
    }
  };

  return (
    <main className="min-h-dvh bg-black text-white px-5 py-8 flex flex-col gap-6 max-w-xl mx-auto justify-center">
      <h1 className="text-2xl font-bold">Ledsagare — Fast uppdatering</h1>

      <p role="status" aria-live="assertive" className="text-lg font-semibold text-amber-300">
        {copied
          ? "Kopierad! Klistra in den här fasta länken EN gång i din Siri-genväg i Apple Genvägar."
          : "Samma fasta länk gäller alla framtida versioner. Översta knappen öppnar AltLoad direkt; knappen under kopierar länken till din Siri-genväg."}
      </p>

      <a
        href={ALTLOAD_DEEP_LINK}
        target="_top"
        rel="noreferrer"
        className="w-full min-h-32 px-6 py-5 rounded-2xl bg-emerald-400 text-black text-2xl font-extrabold text-left flex items-center active:scale-[0.98]"
      >
        Öppna AltLoad och uppdatera Ledsagare
      </a>

      <button
        type="button"
        onClick={() => void handleCopyLatestIpa()}
        className="w-full min-h-24 px-6 py-5 rounded-2xl bg-amber-300 text-black text-xl font-extrabold text-left active:scale-[0.98]"
      >
        {copied
          ? "Kopierad! (Fast Siri-genvägslänk)"
          : "Kopiera fast länk till Siri-genväg (en gång)"}
      </button>
    </main>
  );
}

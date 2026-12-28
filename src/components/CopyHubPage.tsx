import { useState } from "react";

const LATEST_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-latest.ipa";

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
      speakStatus("Klart! Länken till Ledsagare version 0.1.6 är kopierad till urklipp.");
    }
  };

  return (
    <main className="min-h-dvh bg-black text-white px-5 py-8 flex flex-col gap-6 max-w-xl mx-auto justify-center">
      <h1 className="text-2xl font-bold">Ledsagare — Kopiera fil-länk</h1>

      <p role="status" aria-live="assertive" className="text-lg font-semibold text-amber-300">
        {copied
          ? "Länken till Ledsagare 0.1.6 ligger nu i ditt urklipp. Klistra in den manuellt i AltLoad när du själv vill."
          : "Den här knappen kopierar bara textlänken till urklipp. Den öppnar inga appar och startar inga genvägar."}
      </p>

      <button
        type="button"
        onClick={() => void handleCopyLatestIpa()}
        className="w-full min-h-32 px-6 py-5 rounded-2xl bg-amber-300 text-black text-2xl font-extrabold text-left active:scale-[0.98]"
      >
        {copied
          ? "Kopierad! (Ledsagare 0.1.6)"
          : "Kopiera länk till Ledsagare 0.1.6"}
      </button>
    </main>
  );
}

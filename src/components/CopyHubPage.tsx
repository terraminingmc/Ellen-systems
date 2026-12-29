import { useState } from "react";

const LATEST_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.5.5.ipa";

const ROLLBACK_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.5.4.ipa";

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
  const [copiedVersion, setCopiedVersion] = useState<"0.5.5" | "0.5.4" | null>(null);

  const handleCopyLatestIpa = async () => {
    const ok = await copyTextReliably(LATEST_IPA_URL);
    if (ok) {
      setCopiedVersion("0.5.5");
      speakStatus("Klart! Länken till nya Ledsagare version 0.5.5 är kopierad till urklipp.");
    }
  };

  const handleCopyRollbackIpa = async () => {
    const ok = await copyTextReliably(ROLLBACK_IPA_URL);
    if (ok) {
      setCopiedVersion("0.5.4");
      speakStatus(
        "Klart! Återställningslänken till föregående version Ledsagare 0.5.4 är kopierad till urklipp."
      );
    }
  };

  return (
    <main className="min-h-dvh bg-black text-white px-5 py-8 flex flex-col gap-6 max-w-xl mx-auto justify-center">
      <h1 className="text-2xl font-bold">Ledsagare — Kopiera fil-länk</h1>

      <p role="status" aria-live="assertive" className="text-lg font-semibold text-amber-300">
        {copiedVersion === "0.5.5"
          ? "Länken till nya Ledsagare 0.5.5 ligger nu i ditt urklipp. Klistra in den manuellt i AltLoad när du själv vill."
          : copiedVersion === "0.5.4"
            ? "Återställningslänken till sparade Ledsagare 0.5.4 ligger nu i ditt urklipp. Klistra in den i AltLoad om du vill rulla tillbaka."
            : "Välj senaste versionen 0.5.5 eller sparad återställning 0.5.4. Knapparna kopierar bara textlänken till urklipp."}
      </p>

      <button
        type="button"
        onClick={() => void handleCopyLatestIpa()}
        className="w-full min-h-32 px-6 py-5 rounded-2xl bg-amber-300 text-black text-2xl font-extrabold text-left active:scale-[0.98]"
      >
        {copiedVersion === "0.5.5"
          ? "Kopierad! (Ledsagare 0.5.5)"
          : "Kopiera länk till Ledsagare 0.5.5"}
      </button>

      <button
        type="button"
        onClick={() => void handleCopyRollbackIpa()}
        className="w-full min-h-24 px-6 py-4 rounded-2xl border-2 border-neutral-400 bg-neutral-900 text-white text-xl font-bold text-left active:scale-[0.98]"
      >
        {copiedVersion === "0.5.4"
          ? "Kopierad återställning! (Ledsagare 0.5.4)"
          : "Återställ föregående version (Ledsagare 0.5.4)"}
      </button>
    </main>
  );
}

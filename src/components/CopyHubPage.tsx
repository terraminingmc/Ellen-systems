import { useState } from "react";

const LATEST_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.2.ipa";

const ROLLBACK_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.1.ipa";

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
  const [copiedSlot, setCopiedSlot] = useState<"latest" | "rollback" | null>(null);
  const [confirmingRollback, setConfirmingRollback] = useState(false);

  const handleCopyLatestIpa = async () => {
    setConfirmingRollback(false);
    const ok = await copyTextReliably(LATEST_IPA_URL);
    if (ok) {
      setCopiedSlot("latest");
      speakStatus("Klart! Länken till Ledsagare version 0.6.2 är kopierad till urklipp.");
    }
  };

  const handleAskRollbackConfirmation = () => {
    setConfirmingRollback(true);
    speakStatus(
      "Säkerhetskontroll. Vill du kopiera den låsta sparade bästa versionen Ledsagare 0.6.1? Välj Ja bekräfta återställning, eller Avbryt."
    );
  };

  const handleCancelRollback = () => {
    setConfirmingRollback(false);
    speakStatus("Återställning avbruten. Ingen reservlänk kopierades.");
  };

  const handleConfirmCopyRollbackIpa = async () => {
    const ok = await copyTextReliably(ROLLBACK_IPA_URL);
    setConfirmingRollback(false);
    if (ok) {
      setCopiedSlot("rollback");
      speakStatus(
        "Bekräftat! Återställningslänken till den låsta bästa versionen Ledsagare 0.6.1 är nu kopierad till urklipp."
      );
    }
  };

  const statusText = confirmingRollback
    ? "Säkerhetskontroll: Du tryckte på återställning. Ingen länk har kopierats än. Bekräfta nedan om du vill kopiera den låsta sparade bästa versionen 0.6.1, eller välj Avbryt."
    : copiedSlot === "latest"
      ? "Länken till nya Ledsagare 0.6.2 ligger nu i ditt urklipp. Klistra in den i AltLoad."
      : copiedSlot === "rollback"
        ? "Återställningslänken till den låsta sparade bästa versionen Ledsagare 0.6.1 ligger nu i ditt urklipp."
        : "Tryck på huvudknappen för att kopiera nya Ledsagare 0.6.2 (med 0.6.1 låst som skyddad reserv nedan).";

  return (
    <main className="min-h-dvh bg-black text-white px-5 py-8 flex flex-col gap-6 max-w-xl mx-auto justify-center">
      <h1 className="text-2xl font-bold">Ledsagare — Kopiera fil-länk</h1>

      <p role="status" aria-live="assertive" className="text-lg font-semibold text-amber-300">
        {statusText}
      </p>

      <button
        type="button"
        onClick={() => void handleCopyLatestIpa()}
        className="w-full min-h-32 px-6 py-5 rounded-2xl bg-amber-300 text-black text-2xl font-extrabold text-left active:scale-[0.98]"
      >
        {copiedSlot === "latest" && !confirmingRollback
          ? "Kopierad! (Ledsagare 0.6.2)"
          : "Kopiera länk till Ledsagare 0.6.2"}
      </button>

      {!confirmingRollback ? (
        <button
          type="button"
          onClick={handleAskRollbackConfirmation}
          className="w-full min-h-24 px-6 py-4 rounded-2xl border-2 border-neutral-400 bg-neutral-900 text-white text-xl font-bold text-left active:scale-[0.98]"
        >
          {copiedSlot === "rollback"
            ? "Kopierad återställning! (Låst bästa version Ledsagare 0.6.1)"
            : "Återställ låst bästa version 0.6.1 (skyddad reserv, kräver bekräftelse)"}
        </button>
      ) : (
        <div
          role="region"
          aria-label="Bekräfta återställning till låst bästa version 0.6.1"
          className="flex flex-col gap-4 p-5 rounded-2xl border-2 border-white bg-neutral-900"
        >
          <p className="text-xl font-bold">
            Vill du kopiera den låsta sparade bästa versionen Ledsagare 0.6.1?
          </p>

          <button
            type="button"
            onClick={handleCancelRollback}
            className="w-full min-h-24 px-6 py-4 rounded-2xl bg-white text-black text-xl font-extrabold text-left active:scale-[0.98]"
          >
            Avbryt återställning
          </button>

          <button
            type="button"
            onClick={() => void handleConfirmCopyRollbackIpa()}
            className="w-full min-h-24 px-6 py-4 rounded-2xl border-2 border-neutral-300 bg-black text-white text-xl font-bold text-left active:scale-[0.98]"
          >
            Ja, bekräfta kopiering av låst version 0.6.1
          </button>
        </div>
      )}
    </main>
  );
}

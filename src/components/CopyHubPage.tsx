import { useState } from "react";

const APPS_JSON_URL =
  "https://github.com/terraminingmc/Ellen-systems/releases/download/latest/apps.json";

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

export function CopyHubPage() {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    const ok = await copyTextReliably(APPS_JSON_URL);
    if (ok) {
      setCopied(true);
      try {
        if ("speechSynthesis" in window) {
          window.speechSynthesis.cancel();
          const u = new SpeechSynthesisUtterance(
            "Klart! Apps punkt json är kopierad. Klistra in i AltLoad."
          );
          u.lang = "sv-SE";
          window.speechSynthesis.speak(u);
        }
      } catch {
        // VoiceOver live region announces state
      }
    }
  };

  return (
    <main className="min-h-dvh bg-black text-white px-5 py-8 flex flex-col gap-6 max-w-xl mx-auto justify-center">
      <h1 className="text-2xl font-bold">Ledsagare — AltLoad</h1>

      <p role="status" aria-live="assertive" className="text-lg font-semibold text-amber-300">
        {copied
          ? "Kopierad! Öppna AltLoad → Källa → klistra in och tryck Lägg till."
          : "Tryck på knappen nedan för att kopiera apps.json-länken till AltLoad."}
      </p>

      <button
        type="button"
        onClick={() => void handleCopy()}
        className="w-full min-h-32 px-6 py-6 rounded-2xl bg-emerald-400 text-black text-2xl font-extrabold text-left active:scale-[0.98]"
      >
        {copied ? "Kopierad! (apps.json)" : "Kopiera AltLoad apps.json"}
      </button>

      <a
        href="/api/ios/apps.json"
        download="apps.json"
        className="w-full min-h-20 px-6 py-4 rounded-2xl bg-zinc-800 border-2 border-zinc-600 text-white text-lg font-bold flex items-center"
      >
        Ladda ner apps.json som fil
      </a>
    </main>
  );
}

import { Check, Copy, Layers, RotateCcw } from "lucide-react";
import { useEffect, useState } from "react";

const DEFAULT_LATEST_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.6.ipa";

const ALTLOAD_SOURCE_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/apps.json";

const ROLLBACK_065_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.5.ipa";

const ROLLBACK_064_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.4.ipa";

const ROLLBACK_063_IPA_URL =
  "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.3.ipa";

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
  const [latestIpaUrl, setLatestIpaUrl] = useState<string>(DEFAULT_LATEST_IPA_URL);
  const [copiedSlot, setCopiedSlot] = useState<
    "latest" | "source" | "rollback065" | "rollback064" | "rollback063" | null
  >(null);
  const [confirmingRollback, setConfirmingRollback] = useState(false);
  const [iconFailed, setIconFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/ios/apps.json", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled) return;
        const topUrl = data?.apps?.[0]?.versions?.[0]?.downloadURL;
        if (typeof topUrl === "string" && topUrl.startsWith("https://") && topUrl.endsWith(".ipa")) {
          setLatestIpaUrl(topUrl);
        }
      })
      .catch(() => {
        // Keep DEFAULT_LATEST_IPA_URL
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleCopyLatestIpa = async () => {
    setConfirmingRollback(false);
    const ok = await copyTextReliably(latestIpaUrl);
    if (ok) {
      setCopiedSlot("latest");
      speakStatus("Klart! IPA-länken till Ellen är kopierad till urklipp.");
    }
  };

  const handleCopySourceUrl = async () => {
    setConfirmingRollback(false);
    const ok = await copyTextReliably(ALTLOAD_SOURCE_URL);
    if (ok) {
      setCopiedSlot("source");
      speakStatus("Klart! Source-länken är kopierad. Öppna Sources i AltLoad och klistra in.");
    }
  };

  const handleAskRollbackConfirmation = () => {
    setConfirmingRollback(true);
    speakStatus(
      "Säkerhetskontroll. Välj vilken låst sparad reservversion du vill kopiera: 0.6.5, 0.6.4 eller 0.6.3, eller välj Avbryt."
    );
  };

  const handleCancelRollback = () => {
    setConfirmingRollback(false);
    speakStatus("Återställning avbruten. Ingen reservlänk kopierades.");
  };

  const handleConfirmCopyRollbackIpa = async (version: "0.6.5" | "0.6.4" | "0.6.3") => {
    const url =
      version === "0.6.5"
        ? ROLLBACK_065_IPA_URL
        : version === "0.6.4"
          ? ROLLBACK_064_IPA_URL
          : ROLLBACK_063_IPA_URL;
    const ok = await copyTextReliably(url);
    setConfirmingRollback(false);
    if (ok) {
      setCopiedSlot(
        version === "0.6.5"
          ? "rollback065"
          : version === "0.6.4"
            ? "rollback064"
            : "rollback063"
      );
      speakStatus(
        `Bekräftat! Återställningslänken till sparade reservversionen ${version} är nu kopierad till urklipp.`
      );
    }
  };

  const statusText = confirmingRollback
    ? "Säkerhetskontroll: ingen länk har kopierats än. Välj sparad reservversion 0.6.5, 0.6.4 eller 0.6.3 nedan, eller välj Avbryt."
    : copiedSlot === "latest"
      ? "IPA-länken till Ellen ligger nu i ditt urklipp — öppna AltLoad och klistra in."
      : copiedSlot === "source"
        ? "Source-länken till Ellen ligger nu i ditt urklipp — klistra in den under Sources i AltLoad."
        : copiedSlot === "rollback065"
          ? "Återställningslänken till sparade reservversionen 0.6.5 ligger nu i ditt urklipp."
          : copiedSlot === "rollback064"
            ? "Återställningslänken till sparade reservversionen 0.6.4 ligger nu i ditt urklipp."
            : copiedSlot === "rollback063"
              ? "Återställningslänken till sparade reservversionen 0.6.3 ligger nu i ditt urklipp."
              : "Välj nedan för att kopiera direkt IPA-länk eller Source-länk till AltLoad.";

  return (
    <div className="min-h-dvh bg-[#07090D] text-[#F8FAFC] font-['Plus_Jakarta_Sans',sans-serif] flex flex-col relative overflow-hidden">
      {/* Subtle Scandinavian ambient emerald studio aura */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute top-[-12%] left-1/2 -translate-x-1/2 w-[640px] h-[420px] rounded-full bg-emerald-500/10 blur-[120px]"
      />

      {/* Clean 3-zone top navigation bar */}
      <header className="w-full border-b border-white/[0.06] relative z-10">
        <div className="max-w-5xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <span className="text-xl font-semibold tracking-tight text-white whitespace-nowrap shrink-0">
            Ellen
          </span>
          <nav
            aria-label="Snabblänkar"
            className="hidden sm:flex items-center gap-7 text-sm font-medium text-slate-400"
          >
            <a
              href="/webb"
              className="hover:text-white transition-colors whitespace-nowrap shrink-0"
            >
              Webbledsagare
            </a>
            <a
              href="/logg"
              className="hover:text-white transition-colors whitespace-nowrap shrink-0"
            >
              Fältloggar
            </a>
          </nav>
          <a
            href="/altload"
            className="px-4 py-2 text-xs font-semibold text-slate-200 bg-white/[0.06] hover:bg-white/[0.11] border border-white/10 rounded-full transition-colors whitespace-nowrap shrink-0"
          >
            AltLoad-källa
          </a>
        </div>
      </header>

      {/* Main studio canvas: responsive 2-column split on desktop, natural thumb-zone stack on mobile */}
      <main className="flex-1 w-full max-w-5xl mx-auto px-6 py-10 lg:py-16 flex flex-col lg:grid lg:grid-cols-12 lg:gap-14 lg:items-center justify-center relative z-10">
        {/* Brand showcase column */}
        <section className="lg:col-span-6 flex flex-col items-start text-left mb-8 lg:mb-0">
          <div className="w-24 h-24 sm:w-28 sm:h-28 rounded-[26px] overflow-hidden bg-[#0E131A] border border-white/15 shadow-[0_20px_50px_rgba(16,185,129,0.18)] mb-7 flex items-center justify-center shrink-0">
            {!iconFailed ? (
              <img
                src="/pwa-512x512.png"
                alt="Ellen skrivbordsikon i borstad obsidian och smaragdglas"
                referrerPolicy="no-referrer"
                onError={() => setIconFailed(true)}
                className="w-full h-full object-cover"
              />
            ) : (
              <div
                aria-hidden="true"
                className="w-16 h-16 rounded-full bg-gradient-to-b from-emerald-400 to-emerald-900 shadow-inner"
              />
            )}
          </div>

          <p className="text-sm font-medium tracking-wide text-emerald-400/90 mb-2">
            Din visuella ledsagare
          </p>

          <h1 className="text-3xl sm:text-5xl font-semibold tracking-tight text-white leading-[1.12] [text-wrap:balance]">
            Ellen — det vägledande ljuset i fickan.
          </h1>

          <p className="mt-4 text-base text-slate-300/85 leading-relaxed max-w-md">
            Naturlig röstledsagning, lokal hinderdetektering på enheten och direktsänd omvärldsförståelse — byggd för iPhone och helt styrd med din röst.
          </p>

          <div className="mt-6 flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span>iOS Native</span>
            <span aria-hidden="true">·</span>
            <span>Neural Engine i realtid</span>
            <span aria-hidden="true">·</span>
            <span>Röststyrd med VoiceOver</span>
          </div>
        </section>

        {/* Action studio card */}
        <section className="lg:col-span-6 w-full">
          <div className="rounded-3xl bg-[#0D1117]/90 border border-white/[0.08] p-6 sm:p-8 shadow-[0_24px_64px_rgba(0,0,0,0.55)] flex flex-col gap-4">
            <p
              role="status"
              aria-live="assertive"
              className="text-base sm:text-lg font-medium text-slate-200 leading-relaxed mb-1"
            >
              {statusText}
            </p>

            {/* Button 1: Direct IPA copy CTA */}
            <button
              type="button"
              onClick={() => void handleCopyLatestIpa()}
              className="w-full min-h-[68px] px-6 py-4 rounded-2xl bg-gradient-to-b from-[#25E07A] to-[#16B85F] hover:from-[#32E885] hover:to-[#1AC467] active:scale-[0.985] text-[#04120A] text-lg sm:text-xl font-semibold tracking-tight shadow-[0_12px_32px_rgba(29,213,110,0.25)] border-t border-white/40 flex items-center justify-center gap-3 transition cursor-pointer"
            >
              {copiedSlot === "latest" && !confirmingRollback ? (
                <>
                  <Check className="w-5 h-5 shrink-0 stroke-[2.5]" aria-hidden="true" />
                  <span>IPA-länk kopierad</span>
                </>
              ) : (
                <>
                  <Copy className="w-5 h-5 shrink-0 stroke-[2.2]" aria-hidden="true" />
                  <span>Kopiera IPA-länk till Ellen</span>
                </>
              )}
            </button>

            {/* Button 2: AltLoad Source copy CTA */}
            <button
              type="button"
              onClick={() => void handleCopySourceUrl()}
              className="w-full min-h-[64px] px-6 py-4 rounded-2xl bg-white/[0.09] hover:bg-white/[0.14] active:scale-[0.985] border border-emerald-400/35 text-white text-base sm:text-lg font-semibold tracking-tight flex items-center justify-center gap-3 transition cursor-pointer"
            >
              {copiedSlot === "source" && !confirmingRollback ? (
                <>
                  <Check className="w-5 h-5 shrink-0 text-emerald-400 stroke-[2.5]" aria-hidden="true" />
                  <span>Source-länk kopierad</span>
                </>
              ) : (
                <>
                  <Layers className="w-5 h-5 shrink-0 text-emerald-400 stroke-[2.2]" aria-hidden="true" />
                  <span>Kopiera Source-länk till AltLoad</span>
                </>
              )}
            </button>

            <div className="pt-3 mt-1 border-t border-white/[0.06]">
              {!confirmingRollback ? (
                <button
                  type="button"
                  onClick={handleAskRollbackConfirmation}
                  className="w-full min-h-[54px] px-5 py-3.5 rounded-2xl bg-white/[0.04] hover:bg-white/[0.08] active:scale-[0.99] border border-white/10 text-slate-300 text-sm sm:text-base font-medium flex items-center justify-center gap-2.5 transition cursor-pointer"
                >
                  <RotateCcw className="w-4 h-4 shrink-0 text-slate-400" aria-hidden="true" />
                  <span>
                    {copiedSlot === "rollback065"
                      ? "Reservlänk 0.6.5 kopierad"
                      : copiedSlot === "rollback064"
                        ? "Reservlänk 0.6.4 kopierad"
                        : copiedSlot === "rollback063"
                          ? "Reservlänk 0.6.3 kopierad"
                          : "Återställ sparad reservversion"}
                  </span>
                </button>
              ) : (
                <div
                  role="region"
                  aria-label="Bekräfta återställning till sparad reservversion"
                  className="flex flex-col gap-3 pt-1"
                >
                  <p className="text-sm sm:text-base font-medium text-slate-200">
                    Välj vilken låst sparad reservversion du vill kopiera till urklipp:
                  </p>

                  <button
                    type="button"
                    onClick={handleCancelRollback}
                    className="w-full min-h-[54px] px-5 py-3.5 rounded-2xl bg-white text-[#07090D] text-base font-semibold active:scale-[0.99] transition cursor-pointer"
                  >
                    Avbryt återställning
                  </button>

                  <button
                    type="button"
                    onClick={() => void handleConfirmCopyRollbackIpa("0.6.5")}
                    className="w-full min-h-[54px] px-5 py-3.5 rounded-2xl bg-white/[0.10] hover:bg-white/[0.15] border border-emerald-400/40 text-white text-base font-semibold active:scale-[0.99] transition cursor-pointer"
                  >
                    Kopiera sparad version 0.6.5 (Senaste guldversion)
                  </button>

                  <button
                    type="button"
                    onClick={() => void handleConfirmCopyRollbackIpa("0.6.4")}
                    className="w-full min-h-[54px] px-5 py-3.5 rounded-2xl bg-white/[0.07] hover:bg-white/[0.12] border border-emerald-400/25 text-white text-base font-medium active:scale-[0.99] transition cursor-pointer"
                  >
                    Kopiera sparad version 0.6.4
                  </button>

                  <button
                    type="button"
                    onClick={() => void handleConfirmCopyRollbackIpa("0.6.3")}
                    className="w-full min-h-[54px] px-5 py-3.5 rounded-2xl bg-white/[0.05] hover:bg-white/[0.10] border border-white/15 text-slate-200 text-base font-medium active:scale-[0.99] transition cursor-pointer"
                  >
                    Kopiera sparad version 0.6.3
                  </button>
                </div>
              )}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

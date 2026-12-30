import { Camera, Eye, Play, Square } from "lucide-react";
import { CopyHubPage } from "./components/CopyHubPage";
import { WalkLogExportPage } from "./components/WalkLogExportPage";
import { useStepOneGuide } from "./hooks/useStepOneGuide";

function getActiveRoute(): "copy" | "logg" | "webb" {
  if (typeof window === "undefined") return "copy";
  const p = window.location.pathname.replace(/\/+$/, "");
  if (p === "/logg" || p === "/log" || window.location.hash === "#logg") return "logg";
  if (p === "/webb" || window.location.hash === "#webb") return "webb";
  try {
    if (new URLSearchParams(window.location.search).get("logg") === "1") return "logg";
    if (new URLSearchParams(window.location.search).get("webb") === "1") return "webb";
  } catch {
    // ignore malformed query
  }
  return "copy";
}

export default function App() {
  const route = getActiveRoute();
  if (route === "logg") {
    return <WalkLogExportPage />;
  }
  if (route === "webb") {
    return <GuideScreen />;
  }

  return <CopyHubPage />;
}

function GuideScreen() {
  const {
    status,
    startupStage,
    startupProgress,
    startupProgressLabel,
    countdownNumber,
    justUnlocked,
    latestText,
    groundedSources,
    error,
    videoRef,
    start,
    stop,
    describeNow,
  } = useStepOneGuide();
  const isRunning = status !== "idle";
  const isStartupLocked = status === "connecting" || status === "calibrating";
  const isCountingDown = isStartupLocked && startupStage === "countdown";

  return (
    <div className="min-h-dvh bg-[#090B0E] text-[#F8FAFC] flex flex-col">
      {/* Total full-screen 0–100% lock: NOTHING is shown or interactive until all local models are 100% loaded & countdown reaches 0 */}
      {isStartupLocked && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={isCountingDown ? "Räknar ner innan start" : "Laddar ner modeller innan start"}
          className={`fixed inset-0 z-50 bg-[#090B0E] flex flex-col items-center justify-center px-6 text-center select-none ${
            isCountingDown
              ? "border-8 border-amber-400"
              : "border-8 border-red-500 animate-pulse"
          }`}
        >
          <div className="w-full max-w-md flex flex-col items-center">
            <div className="flex items-center gap-3 mb-5">
              <span className="relative flex h-5 w-5 shrink-0" aria-hidden="true">
                <span
                  className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-80 ${
                    isCountingDown ? "bg-amber-400" : "bg-red-500"
                  }`}
                />
                <span
                  className={`relative inline-flex rounded-full h-5 w-5 ${
                    isCountingDown ? "bg-amber-400" : "bg-red-500"
                  }`}
                />
              </span>
              <p
                className={`text-xl sm:text-2xl font-extrabold tracking-wide uppercase ${
                  isCountingDown ? "text-amber-300" : "text-red-400"
                }`}
              >
                {isCountingDown ? "100 % KLART — RÄKNAR NER" : "STÅ STILLA — BÖRJA INTE GÅ ÄN"}
              </p>
            </div>

            {isCountingDown && countdownNumber !== null && countdownNumber > 0 ? (
              <>
                <p className="text-9xl font-black tabular-nums text-amber-400 leading-none my-4">
                  {countdownNumber}
                </p>
                <p className="mt-4 text-lg sm:text-xl font-semibold text-[#F8FAFC] max-w-sm leading-relaxed">
                  Vänta tills räknaren når 0.
                </p>
              </>
            ) : (
              <>
                <p className="text-7xl sm:text-8xl font-black tabular-nums text-[#F8FAFC] leading-none my-3">
                  {startupProgress}%
                </p>
                <div className="w-full mt-6">
                  <progress
                    value={startupProgress}
                    max={100}
                    aria-label={`Nedladdning ${startupProgress} procent`}
                    className="w-full h-5 rounded-full overflow-hidden appearance-none [&::-webkit-progress-bar]:bg-white/15 [&::-webkit-progress-bar]:rounded-full [&::-webkit-progress-value]:bg-red-500 [&::-webkit-progress-value]:rounded-full [&::-webkit-progress-value]:transition-all [&::-webkit-progress-value]:duration-300 [&::-moz-progress-bar]:bg-red-500"
                  />
                </div>
                <p className="mt-5 text-lg sm:text-xl font-medium text-slate-200 max-w-sm leading-relaxed">
                  {startupProgressLabel || "Laddar ner allt innan promenaden kan starta..."}
                </p>
              </>
            )}
          </div>
        </div>
      )}

      <header className="w-full border-b border-white/10" aria-hidden={isStartupLocked}>
        <div className="max-w-6xl mx-auto px-5 h-14 flex items-center justify-between gap-8">
          <span className="text-lg font-semibold tracking-tight text-[#F8FAFC] whitespace-nowrap shrink-0">
            Ellen
          </span>
          <span className="text-xs font-medium text-slate-400 whitespace-nowrap shrink-0">
            Din visuella ledsagare
          </span>
        </div>
      </header>

      <main
        aria-hidden={isStartupLocked}
        className={`flex-1 w-full max-w-6xl mx-auto px-5 py-6 lg:py-10 flex flex-col lg:grid lg:grid-cols-12 lg:gap-10 lg:items-stretch ${
          isStartupLocked ? "pointer-events-none invisible" : ""
        }`}
      >
        {/* Camera viewfinder */}
        <section
          aria-label="Kamera"
          className={`relative w-full aspect-[4/3] lg:aspect-auto lg:min-h-[480px] lg:col-span-7 rounded-2xl overflow-hidden bg-[#11151C] flex items-center justify-center transition-colors duration-300 ${
            justUnlocked
              ? "border-4 border-emerald-400 shadow-[0_0_32px_rgba(52,211,153,0.4)]"
              : "border border-white/10"
          }`}
        >
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={`w-full h-full object-contain bg-black transition-opacity duration-300 ${
              isRunning && !isStartupLocked ? "opacity-100" : "opacity-0"
            }`}
          />

          {justUnlocked && !isStartupLocked && isRunning && (
            <div
              aria-hidden="true"
              className="absolute inset-x-4 bottom-4 rounded-2xl bg-emerald-950/95 border-2 border-emerald-400 px-5 py-4 text-center shadow-lg"
            >
              <p className="text-xl sm:text-2xl font-extrabold tracking-tight text-emerald-300">
                KLART — DU KAN BÖRJA GÅ
              </p>
            </div>
          )}

          {!isRunning && (
            <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center">
              <div className="w-16 h-16 rounded-2xl bg-white/5 border border-white/10 flex items-center justify-center mb-5">
                <Camera className="w-8 h-8 text-emerald-400" aria-hidden="true" />
              </div>
              <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-[#F8FAFC] max-w-md [text-wrap:balance]">
                Ellen — din visuella ledsagare
              </h1>
              <p className="mt-3 text-base text-slate-300 max-w-sm leading-relaxed">
                Tyst när du står stilla. Beskriver omgivningen lugnt med höger och vänster och svarar direkt på dina frågor.
              </p>
            </div>
          )}
        </section>

        {/* Guidance text & thumb-zone controls */}
        <section className="flex-1 lg:col-span-5 flex flex-col justify-between gap-6 pt-5 lg:pt-0">
          <div className="flex-1 flex flex-col justify-center">
            {error && (
              <div
                role="alert"
                className="mb-4 rounded-2xl bg-red-950/70 border border-red-500/40 px-5 py-4 text-base text-red-100 leading-relaxed"
              >
                {error}
              </div>
            )}

            <div
              className="rounded-2xl bg-[#11151C] border border-white/10 p-6 min-h-[140px] lg:min-h-[220px] flex flex-col justify-center"
            >
              {latestText ? (
                <p className="text-xl sm:text-2xl font-medium text-[#F8FAFC] leading-relaxed">
                  {latestText}
                </p>
              ) : (
                <p className="text-base sm:text-lg text-slate-400 leading-relaxed">
                  {status === "reconnecting"
                    ? "Återansluter..."
                    : status === "active"
                      ? "Redo. Ställ en fråga med rösten eller gå framåt."
                      : "Tryck på Starta ledsagning när du är redo."}
                </p>
              )}

              {groundedSources.length > 0 && (
                <div
                  aria-label="Källor och kartlänkar"
                  className="mt-4 pt-4 border-t border-white/10 flex flex-col gap-2"
                >
                  {groundedSources.map((src) => (
                    <div key={src.url} className="flex flex-col gap-0.5">
                      <a
                        href={src.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-base font-semibold text-amber-300 underline underline-offset-4 hover:text-amber-200"
                      >
                        {src.title}
                      </a>
                      {src.snippet && (
                        <p className="text-sm text-slate-300 leading-snug">{src.snippet}</p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-col gap-3 pb-2">
            {isRunning && !isStartupLocked && (
              <button
                type="button"
                onClick={describeNow}
                disabled={status !== "active"}
                className="w-full min-h-[56px] px-6 py-4 rounded-2xl bg-[#181E29] hover:bg-[#202837] active:scale-[0.99] disabled:opacity-50 border border-white/15 text-[#F8FAFC] text-lg font-semibold flex items-center justify-center gap-3 transition cursor-pointer whitespace-nowrap"
              >
                <Eye className="w-5 h-5 shrink-0 text-amber-400" aria-hidden="true" />
                <span>Beskriv rummet</span>
              </button>
            )}

            {!isRunning ? (
              <button
                type="button"
                onClick={() => void start()}
                className="w-full min-h-[64px] px-6 py-4 rounded-full bg-gradient-to-b from-[#25E07A] to-[#16B85F] hover:from-[#32E885] hover:to-[#1AC467] active:scale-[0.99] text-[#04120A] text-xl font-semibold flex items-center justify-center gap-3 transition cursor-pointer whitespace-nowrap"
              >
                <Play className="w-5 h-5 shrink-0 fill-current" aria-hidden="true" />
                <span>Starta ledsagare</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={stop}
                className="w-full min-h-[64px] px-6 py-4 rounded-2xl bg-red-600 hover:bg-red-500 active:scale-[0.99] text-white text-xl font-bold flex items-center justify-center gap-3 transition cursor-pointer whitespace-nowrap"
              >
                <Square className="w-5 h-5 shrink-0 fill-current" aria-hidden="true" />
                <span>Stoppa ledsagning</span>
              </button>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

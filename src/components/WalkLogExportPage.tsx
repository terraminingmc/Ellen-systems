import { useCallback, useEffect, useState } from "react";
import { ArrowLeft, Download, Share2, Trash2 } from "lucide-react";
import {
  deleteLocalWalkSession,
  exportLocalWalkSession,
  listLocalWalkSessions,
  type LocalWalkSessionMeta,
} from "../utils/localWalkLogStore";

function formatDuration(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  if (mins === 0) return `${rem} sek`;
  return `${mins} min ${rem} sek`;
}

function formatDateSv(iso: string): string {
  try {
    return new Date(iso).toLocaleString("sv-SE", {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function WalkLogExportPage() {
  const [sessions, setSessions] = useState<LocalWalkSessionMeta[]>([]);
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    const list = await listLocalWalkSessions();
    setSessions(list);
    setLoading(false);
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const buildFile = async (sessionId: string): Promise<File | null> => {
    const pkg = await exportLocalWalkSession(sessionId);
    if (!pkg) return null;
    const jsonText = JSON.stringify(pkg);
    return new File([jsonText], `${sessionId}.json`, { type: "application/json" });
  };

  const handleDownload = async (sessionId: string) => {
    setBusyId(sessionId);
    setFeedback(null);
    try {
      const file = await buildFile(sessionId);
      if (!file) {
        setFeedback("Kunde inte läsa promenaden från telefonens lagring.");
        return;
      }
      const url = URL.createObjectURL(file);
      const a = document.createElement("a");
      a.href = url;
      a.download = file.name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1).replace(".", ",");
      setFeedback(`Laddade ner ${file.name} (${sizeMb} MB).`);
    } catch {
      setFeedback("Nedladdningen misslyckades. Prova dela-knappen i stället.");
    } finally {
      setBusyId(null);
    }
  };

  const handleShare = async (sessionId: string) => {
    setBusyId(sessionId);
    setFeedback(null);
    try {
      const file = await buildFile(sessionId);
      if (!file) {
        setFeedback("Kunde inte läsa promenaden från telefonens lagring.");
        return;
      }
      const navShare = navigator as Navigator & {
        canShare?: (data: { files?: File[] }) => boolean;
      };
      if (typeof navShare.share === "function" && navShare.canShare?.({ files: [file] })) {
        await navShare.share({
          title: `Promenadlogg ${sessionId}`,
          files: [file],
        });
        setFeedback("Promenadpaketet delat.");
      } else {
        await handleDownload(sessionId);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setFeedback(null);
      } else {
        setFeedback("Kunde inte dela filen direkt. Prova Ladda ner i stället.");
      }
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (sessionId: string) => {
    setBusyId(sessionId);
    setFeedback(null);
    await deleteLocalWalkSession(sessionId);
    await refresh();
    setBusyId(null);
  };

  return (
    <div className="min-h-dvh bg-[#090B0E] text-[#F8FAFC] flex flex-col">
      <header className="w-full border-b border-white/10">
        <div className="max-w-3xl mx-auto px-5 h-14 flex items-center justify-between gap-4">
          <a
            href="/"
            className="inline-flex items-center gap-2 text-base font-semibold text-amber-400 hover:text-amber-300"
          >
            <ArrowLeft className="w-5 h-5" aria-hidden="true" />
            <span>Tillbaka till Ledsagare</span>
          </a>
          <span className="text-sm font-semibold text-slate-300">Sparade testpromenader</span>
        </div>
      </header>

      <main className="flex-1 w-full max-w-3xl mx-auto px-5 py-6 flex flex-col gap-5">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-[#F8FAFC]">
            Exportera promenadlogg
          </h1>
          <p className="mt-2 text-base text-slate-300 leading-relaxed">
            Promenader sparas lokalt i Safari på din telefon — även i källare utan täckning och i publicerat läge. Dela eller ladda ner filen efter promenaden så kan vi analysera allt tillsammans.
          </p>
        </div>

        {feedback && (
          <div
            role="status"
            className="rounded-2xl bg-[#11151C] border border-amber-400/40 px-4 py-3 text-sm text-amber-200"
          >
            {feedback}
          </div>
        )}

        {loading ? (
          <div className="rounded-2xl bg-[#11151C] border border-white/10 p-6 text-slate-300">
            Hämtar sparade promenader...
          </div>
        ) : sessions.length === 0 ? (
          <div className="rounded-2xl bg-[#11151C] border border-white/10 p-6 text-slate-300 leading-relaxed">
            Inga sparade promenader på den här telefonen ännu. Starta och avsluta en promenad först, så dyker den upp här direkt.
          </div>
        ) : (
          <ul className="flex flex-col gap-4">
            {sessions.map((s) => {
              const isBusy = busyId === s.sessionId;
              return (
                <li
                  key={s.sessionId}
                  className="rounded-2xl bg-[#11151C] border border-white/10 p-5 flex flex-col gap-4"
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="text-lg font-semibold text-[#F8FAFC]">
                      {formatDateSv(s.startedAt)}
                    </span>
                    <span className="text-sm text-slate-300">
                      {formatDuration(s.durationSec)}
                    </span>
                  </div>

                  <p className="text-sm text-slate-300 leading-relaxed">
                    {s.eventCount} händelser · {s.snapshotCount} bilder · {s.bookmarkCount} röstmarkeringar · {s.stopAlertCount} stopp · {s.cautionAlertCount} förvarningar · {s.nearMissCount} nära-öga
                  </p>

                  <div className="flex flex-wrap gap-3">
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleShare(s.sessionId)}
                      className="flex-1 min-w-[160px] min-h-[48px] px-4 py-3 rounded-xl bg-amber-400 hover:bg-amber-300 disabled:opacity-50 text-[#090B0E] font-bold text-base inline-flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <Share2 className="w-5 h-5 shrink-0" aria-hidden="true" />
                      <span>{isBusy ? "Packar..." : "Dela fil"}</span>
                    </button>

                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleDownload(s.sessionId)}
                      className="flex-1 min-w-[160px] min-h-[48px] px-4 py-3 rounded-xl bg-[#181E29] hover:bg-[#202837] disabled:opacity-50 border border-white/15 text-[#F8FAFC] font-semibold text-base inline-flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <Download className="w-5 h-5 shrink-0 text-amber-400" aria-hidden="true" />
                      <span>Ladda ner</span>
                    </button>

                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleDelete(s.sessionId)}
                      aria-label={`Ta bort promenad från ${formatDateSv(s.startedAt)}`}
                      className="min-h-[48px] px-4 py-3 rounded-xl bg-red-950/60 hover:bg-red-900/70 disabled:opacity-50 border border-red-500/30 text-red-200 font-semibold text-base inline-flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <Trash2 className="w-5 h-5 shrink-0" aria-hidden="true" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </main>
    </div>
  );
}

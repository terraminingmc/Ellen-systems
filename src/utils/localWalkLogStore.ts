export interface LocalWalkSessionMeta {
  sessionId: string;
  startedAt: string;
  startedAtMs: number;
  endedAt?: string;
  durationSec: number;
  appBuildId: string;
  userAgent: string;
  eventCount: number;
  snapshotCount: number;
  bookmarkCount: number;
  stopAlertCount: number;
  cautionAlertCount: number;
  nearMissCount: number;
}

export interface LocalWalkEventRecord {
  seq: number;
  at: string;
  elapsedSec: number;
  source: "client" | "server";
  event: string;
  snapshotId?: string;
  [key: string]: unknown;
}

export interface LocalWalkSnapshotRecord {
  key: string; // `${sessionId}:${snapshotId}`
  sessionId: string;
  snapshotId: string;
  tag: string;
  at: string;
  elapsedSec: number;
  dataUrl: string;
}

interface LocalWalkEventChunk {
  key: string; // `${sessionId}:${chunkIndex}`
  sessionId: string;
  chunkIndex: number;
  events: LocalWalkEventRecord[];
}

export interface ExportedWalkPackage {
  formatVersion: 2;
  exportedAt: string;
  origin: string;
  meta: LocalWalkSessionMeta;
  summary: {
    durationSec: number;
    eventCount: number;
    snapshotCount: number;
    bookmarkCount: number;
    stopAlertCount: number;
    cautionAlertCount: number;
    nearMissCount: number;
    bookmarks: LocalWalkEventRecord[];
    minuteCurve: LocalWalkEventRecord[];
  };
  events: LocalWalkEventRecord[];
  snapshots: Array<{
    snapshotId: string;
    tag: string;
    at: string;
    elapsedSec: number;
    dataUrl: string;
  }>;
}

const DB_NAME = "ledsagare_walk_logs_v1";
const DB_VERSION = 1;
const STORE_SESSIONS = "sessions";
const STORE_CHUNKS = "chunks";
const STORE_SNAPSHOTS = "snapshots";

const MAX_KEPT_SESSIONS = 6;
const MAX_LOCAL_EVENTS = 30000;
const MAX_LOCAL_SNAPSHOTS = 260;
const FLUSH_INTERVAL_MS = 2500;
const FLUSH_BATCH_SIZE = 35;

let dbPromise: Promise<IDBDatabase | null> | null = null;

function openWalkDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") {
    return Promise.resolve(null);
  }
  if (dbPromise) return dbPromise;

  dbPromise = new Promise<IDBDatabase | null>((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_SESSIONS)) {
          db.createObjectStore(STORE_SESSIONS, { keyPath: "sessionId" });
        }
        if (!db.objectStoreNames.contains(STORE_CHUNKS)) {
          const chunkStore = db.createObjectStore(STORE_CHUNKS, { keyPath: "key" });
          chunkStore.createIndex("by_session", "sessionId", { unique: false });
        }
        if (!db.objectStoreNames.contains(STORE_SNAPSHOTS)) {
          const snapStore = db.createObjectStore(STORE_SNAPSHOTS, { keyPath: "key" });
          snapStore.createIndex("by_session", "sessionId", { unique: false });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function idbRequest<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function waitForTx(tx: IDBTransaction): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}

export function captureCompactSnapshotDataUrl(
  source: HTMLVideoElement | HTMLCanvasElement | null,
  maxWidth = 320,
  quality = 0.56
): string | undefined {
  if (!source) return undefined;
  try {
    let srcW = 0;
    let srcH = 0;
    if (source instanceof HTMLVideoElement) {
      if (source.readyState < 2 || source.videoWidth === 0) return undefined;
      srcW = source.videoWidth;
      srcH = source.videoHeight;
    } else {
      srcW = source.width;
      srcH = source.height;
    }
    if (srcW <= 0 || srcH <= 0) return undefined;

    const scale = Math.min(1, maxWidth / srcW);
    const dstW = Math.max(96, Math.round(srcW * scale));
    const dstH = Math.max(72, Math.round(srcH * scale));
    const canvas = document.createElement("canvas");
    canvas.width = dstW;
    canvas.height = dstH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;
    ctx.drawImage(source, 0, 0, srcW, srcH, 0, 0, dstW, dstH);
    const dataUrl = canvas.toDataURL("image/jpeg", quality);
    return dataUrl.length > 200 ? dataUrl : undefined;
  } catch {
    return undefined;
  }
}

class LocalWalkRecorder {
  private meta: LocalWalkSessionMeta | null = null;
  private pendingEvents: LocalWalkEventRecord[] = [];
  private pendingSnapshots: LocalWalkSnapshotRecord[] = [];
  private chunkIndex = 0;
  private flushTimer: number | null = null;
  private flushing = false;
  private dirtyMeta = false;

  startSession(sessionId: string, appBuildId: string, userAgent: string): void {
    const prevFlush = this.flush();
    const now = Date.now();
    this.meta = {
      sessionId,
      startedAt: new Date(now).toISOString(),
      startedAtMs: now,
      durationSec: 0,
      appBuildId,
      userAgent: userAgent.slice(0, 180),
      eventCount: 0,
      snapshotCount: 0,
      bookmarkCount: 0,
      stopAlertCount: 0,
      cautionAlertCount: 0,
      nearMissCount: 0,
    };
    this.pendingEvents = [];
    this.pendingSnapshots = [];
    this.chunkIndex = 0;
    this.dirtyMeta = true;
    void prevFlush.finally(() => {
      this.scheduleFlush();
      void this.pruneOldSessions();
    });
  }

  recordEvent(
    sessionId: string | null,
    source: "client" | "server",
    event: string,
    data: Record<string, unknown> = {},
    snapshotDataUrl?: string
  ): string | undefined {
    if (!sessionId || !this.meta || this.meta.sessionId !== sessionId) return undefined;
    if (this.meta.eventCount >= MAX_LOCAL_EVENTS) return undefined;

    const now = Date.now();
    this.meta.eventCount += 1;
    this.meta.durationSec = Number(((now - this.meta.startedAtMs) / 1000).toFixed(1));
    this.dirtyMeta = true;

    if (event === "voice_bookmark") this.meta.bookmarkCount += 1;
    if (event.endsWith("_acute_stop")) this.meta.stopAlertCount += 1;
    if (event.endsWith("_caution")) this.meta.cautionAlertCount += 1;
    if (event === "near_miss") this.meta.nearMissCount += 1;

    let snapshotId: string | undefined;
    if (
      snapshotDataUrl &&
      snapshotDataUrl.length > 200 &&
      this.meta.snapshotCount < MAX_LOCAL_SNAPSHOTS
    ) {
      this.meta.snapshotCount += 1;
      const safeTag = event.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 24) || "frame";
      snapshotId = `snap-${String(this.meta.snapshotCount).padStart(3, "0")}-${safeTag}`;
      this.pendingSnapshots.push({
        key: `${sessionId}:${snapshotId}`,
        sessionId,
        snapshotId,
        tag: safeTag,
        at: new Date(now).toISOString(),
        elapsedSec: this.meta.durationSec,
        dataUrl: snapshotDataUrl,
      });
    }

    const record: LocalWalkEventRecord = {
      seq: this.meta.eventCount,
      at: new Date(now).toISOString(),
      elapsedSec: this.meta.durationSec,
      source,
      event: event.slice(0, 48),
      ...(snapshotId ? { snapshotId } : {}),
      ...data,
    };
    this.pendingEvents.push(record);

    if (
      this.pendingEvents.length >= FLUSH_BATCH_SIZE ||
      this.pendingSnapshots.length >= 4 ||
      event === "voice_bookmark" ||
      event === "walk_stopped"
    ) {
      void this.flush();
    } else {
      this.scheduleFlush();
    }

    return snapshotId;
  }

  finishSession(sessionId: string | null): void {
    if (!sessionId || !this.meta || this.meta.sessionId !== sessionId) return;
    const now = Date.now();
    this.meta.endedAt = new Date(now).toISOString();
    this.meta.durationSec = Number(((now - this.meta.startedAtMs) / 1000).toFixed(1));
    this.dirtyMeta = true;
    void this.flush();
  }

  private scheduleFlush(): void {
    if (this.flushTimer !== null || typeof window === "undefined") return;
    this.flushTimer = window.setTimeout(() => {
      this.flushTimer = null;
      void this.flush();
    }, FLUSH_INTERVAL_MS);
  }

  async flush(): Promise<void> {
    if (this.flushing || !this.meta) return;
    if (this.pendingEvents.length === 0 && this.pendingSnapshots.length === 0 && !this.dirtyMeta) {
      return;
    }

    // Lock and snapshot batches synchronously BEFORE awaiting openWalkDb so concurrent startSession/finishSession calls never clobber data
    this.flushing = true;
    this.dirtyMeta = false;
    const eventsBatch = this.pendingEvents.splice(0, this.pendingEvents.length);
    const snapshotsBatch = this.pendingSnapshots.splice(0, this.pendingSnapshots.length);
    const metaCopy: LocalWalkSessionMeta = { ...this.meta };
    const batchChunkIdx = eventsBatch.length > 0 ? ++this.chunkIndex : 0;

    try {
      const db = await openWalkDb();
      if (!db) {
        return;
      }

      const tx = db.transaction([STORE_SESSIONS, STORE_CHUNKS, STORE_SNAPSHOTS], "readwrite");
      tx.objectStore(STORE_SESSIONS).put(metaCopy);

      if (eventsBatch.length > 0) {
        const chunk: LocalWalkEventChunk = {
          key: `${metaCopy.sessionId}:${String(batchChunkIdx).padStart(5, "0")}`,
          sessionId: metaCopy.sessionId,
          chunkIndex: batchChunkIdx,
          events: eventsBatch,
        };
        tx.objectStore(STORE_CHUNKS).put(chunk);
      }

      if (snapshotsBatch.length > 0) {
        const snapStore = tx.objectStore(STORE_SNAPSHOTS);
        for (const snap of snapshotsBatch) {
          snapStore.put(snap);
        }
      }

      await waitForTx(tx);
    } catch {
      // Never disrupt live navigation if Safari storage quota is full
    } finally {
      this.flushing = false;
      if (
        this.meta &&
        (this.dirtyMeta || this.pendingEvents.length > 0 || this.pendingSnapshots.length > 0)
      ) {
        void this.flush();
      }
    }
  }

  private async pruneOldSessions(): Promise<void> {
    try {
      const sessions = await listLocalWalkSessions();
      if (sessions.length <= MAX_KEPT_SESSIONS) return;
      for (const old of sessions.slice(MAX_KEPT_SESSIONS)) {
        await deleteLocalWalkSession(old.sessionId);
      }
    } catch {
      // Non-fatal
    }
  }
}

export const localWalkRecorder = new LocalWalkRecorder();

export async function listLocalWalkSessions(): Promise<LocalWalkSessionMeta[]> {
  const db = await openWalkDb();
  if (!db) return [];
  try {
    const tx = db.transaction(STORE_SESSIONS, "readonly");
    const all = (await idbRequest(tx.objectStore(STORE_SESSIONS).getAll())) as LocalWalkSessionMeta[];
    return all.sort((a, b) => (b.startedAtMs || 0) - (a.startedAtMs || 0));
  } catch {
    return [];
  }
}

export async function deleteLocalWalkSession(sessionId: string): Promise<void> {
  const db = await openWalkDb();
  if (!db) return;
  try {
    const tx = db.transaction([STORE_SESSIONS, STORE_CHUNKS, STORE_SNAPSHOTS], "readwrite");
    tx.objectStore(STORE_SESSIONS).delete(sessionId);

    const chunkIndex = tx.objectStore(STORE_CHUNKS).index("by_session");
    const chunkKeys = await idbRequest(chunkIndex.getAllKeys(IDBKeyRange.only(sessionId)));
    for (const k of chunkKeys) {
      tx.objectStore(STORE_CHUNKS).delete(k);
    }

    const snapIndex = tx.objectStore(STORE_SNAPSHOTS).index("by_session");
    const snapKeys = await idbRequest(snapIndex.getAllKeys(IDBKeyRange.only(sessionId)));
    for (const k of snapKeys) {
      tx.objectStore(STORE_SNAPSHOTS).delete(k);
    }

    await waitForTx(tx);
  } catch {
    // Ignore cleanup errors
  }
}

export async function exportLocalWalkSession(sessionId: string): Promise<ExportedWalkPackage | null> {
  await localWalkRecorder.flush();
  const db = await openWalkDb();
  if (!db) return null;
  try {
    const tx = db.transaction([STORE_SESSIONS, STORE_CHUNKS, STORE_SNAPSHOTS], "readonly");
    const meta = (await idbRequest(
      tx.objectStore(STORE_SESSIONS).get(sessionId)
    )) as LocalWalkSessionMeta | undefined;
    if (!meta) return null;

    const chunkRows = (await idbRequest(
      tx.objectStore(STORE_CHUNKS).index("by_session").getAll(IDBKeyRange.only(sessionId))
    )) as LocalWalkEventChunk[];
    chunkRows.sort((a, b) => a.chunkIndex - b.chunkIndex);
    const events: LocalWalkEventRecord[] = [];
    for (const row of chunkRows) {
      events.push(...row.events);
    }
    events.sort((a, b) => a.seq - b.seq);

    const snapRows = (await idbRequest(
      tx.objectStore(STORE_SNAPSHOTS).index("by_session").getAll(IDBKeyRange.only(sessionId))
    )) as LocalWalkSnapshotRecord[];
    snapRows.sort((a, b) => a.snapshotId.localeCompare(b.snapshotId));

    const bookmarks = events.filter((e) => e.event === "voice_bookmark");
    const minuteCurve = events.filter((e) => e.event === "minute_summary");

    return {
      formatVersion: 2,
      exportedAt: new Date().toISOString(),
      origin: typeof window !== "undefined" ? window.location.origin : "",
      meta,
      summary: {
        durationSec: meta.durationSec,
        eventCount: events.length,
        snapshotCount: snapRows.length,
        bookmarkCount: bookmarks.length,
        stopAlertCount: meta.stopAlertCount,
        cautionAlertCount: meta.cautionAlertCount,
        nearMissCount: meta.nearMissCount,
        bookmarks,
        minuteCurve,
      },
      events,
      snapshots: snapRows.map((s) => ({
        snapshotId: s.snapshotId,
        tag: s.tag,
        at: s.at,
        elapsedSec: s.elapsedSec,
        dataUrl: s.dataUrl,
      })),
    };
  } catch {
    return null;
  }
}

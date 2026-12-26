import fs from "fs";
import path from "path";

const SESSIONS_ROOT = "/tmp/walk-sessions";
const MAX_KEPT_SESSIONS = 5;
const MAX_SNAPSHOTS_PER_SESSION = 260;
const MAX_EVENTS_PER_SESSION = 30000;

export interface WalkSessionMeta {
  sessionId: string;
  dir: string;
  eventsPath: string;
  startedAtMs: number;
  seq: number;
  snapshotCount: number;
  lastWalkAheadSnapAt: number;
}

class WalkSessionManager {
  private sessions = new Map<string, WalkSessionMeta>();
  private latestSessionId: string | null = null;

  constructor() {
    try {
      fs.mkdirSync(SESSIONS_ROOT, { recursive: true });
    } catch {
      // Ignore mkdir errors
    }
  }

  private pruneOldSessions() {
    try {
      const entries = fs
        .readdirSync(SESSIONS_ROOT, { withFileTypes: true })
        .filter((d) => d.isDirectory())
        .map((d) => {
          const full = path.join(SESSIONS_ROOT, d.name);
          const stat = fs.statSync(full);
          return { name: d.name, full, mtimeMs: stat.mtimeMs };
        })
        .sort((a, b) => b.mtimeMs - a.mtimeMs);

      for (const old of entries.slice(MAX_KEPT_SESSIONS)) {
        fs.rmSync(old.full, { recursive: true, force: true });
        this.sessions.delete(old.name);
      }
    } catch {
      // Ignore prune errors
    }
  }

  private sanitizeId(rawId?: string): string {
    const clean = (rawId || "").replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 48);
    if (clean.length >= 6) return clean;
    const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const rand = Math.random().toString(36).slice(2, 6);
    return `walk-${ts}-${rand}`;
  }

  ensureSession(rawId?: string): WalkSessionMeta {
    const id = rawId ? this.sanitizeId(rawId) : this.latestSessionId ?? this.sanitizeId();
    const existing = this.sessions.get(id);
    if (existing) {
      this.latestSessionId = id;
      return existing;
    }

    const dir = path.join(SESSIONS_ROOT, id);
    fs.mkdirSync(dir, { recursive: true });
    const meta: WalkSessionMeta = {
      sessionId: id,
      dir,
      eventsPath: path.join(dir, "events.jsonl"),
      startedAtMs: Date.now(),
      seq: 0,
      snapshotCount: 0,
      lastWalkAheadSnapAt: 0,
    };
    this.sessions.set(id, meta);
    this.latestSessionId = id;
    this.pruneOldSessions();
    return meta;
  }

  getLatestSession(): WalkSessionMeta | null {
    if (this.latestSessionId && this.sessions.has(this.latestSessionId)) {
      return this.sessions.get(this.latestSessionId) ?? null;
    }
    return null;
  }

  logEvent(
    sessionId: string | undefined,
    source: "server" | "client",
    event: string,
    data: Record<string, unknown> = {}
  ): void {
    try {
      const meta = this.ensureSession(sessionId);
      if (meta.seq >= MAX_EVENTS_PER_SESSION) return;
      meta.seq += 1;
      const now = Date.now();
      const rawClientAt = typeof data.clientAt === "number" && Number.isFinite(data.clientAt) ? data.clientAt : null;
      if (event === "walk_started" && rawClientAt !== null) {
        meta.startedAtMs = rawClientAt;
      }
      const clientElapsedSec =
        rawClientAt !== null
          ? Number(Math.max(0, (rawClientAt - meta.startedAtMs) / 1000).toFixed(2))
          : undefined;
      const record = {
        seq: meta.seq,
        at: new Date(now).toISOString(),
        elapsedSec: Number(((now - meta.startedAtMs) / 1000).toFixed(2)),
        ...(clientElapsedSec !== undefined ? { clientElapsedSec } : {}),
        source,
        event: String(event).slice(0, 48),
        ...data,
      };
      fs.appendFileSync(meta.eventsPath, JSON.stringify(record) + "\n", "utf8");
    } catch {
      // Never let logging throw or disrupt live guidance
    }
  }

  saveSnapshot(
    sessionId: string | undefined,
    tag: string,
    jpegBuffer: Buffer | null
  ): string | null {
    if (!jpegBuffer || jpegBuffer.length < 200) return null;
    try {
      const meta = this.ensureSession(sessionId);
      if (meta.snapshotCount >= MAX_SNAPSHOTS_PER_SESSION) return null;
      if (tag === "walk_ahead") {
        const now = Date.now();
        if (now - meta.lastWalkAheadSnapAt < 10_000) return null;
        meta.lastWalkAheadSnapAt = now;
      }
      meta.snapshotCount += 1;
      const safeTag = tag.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 24) || "frame";
      const fileName = `snap-${String(meta.snapshotCount).padStart(3, "0")}-${safeTag}.jpg`;
      fs.writeFileSync(path.join(meta.dir, fileName), jpegBuffer);
      return fileName;
    } catch {
      return null;
    }
  }

  getLatestSummary() {
    const meta = this.getLatestSession();
    if (!meta || !fs.existsSync(meta.eventsPath)) {
      return { active: false, sessionId: null, eventCount: 0, snapshots: [], eventsPath: null };
    }
    try {
      const files = fs
        .readdirSync(meta.dir)
        .filter((f) => f.endsWith(".jpg"))
        .sort();
      return {
        active: true,
        sessionId: meta.sessionId,
        dir: meta.dir,
        eventsPath: meta.eventsPath,
        eventCount: meta.seq,
        snapshots: files,
      };
    } catch {
      return { active: false, sessionId: meta.sessionId, eventCount: meta.seq, snapshots: [] };
    }
  }
}

export const walkSessionManager = new WalkSessionManager();

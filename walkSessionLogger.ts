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
    // Recover latest session from disk if server restarted
    try {
      const entries = fs
        .readdirSync(SESSIONS_ROOT, { withFileTypes: true })
        .filter((d) => d.isDirectory() && /^[A-Za-z0-9_-]{6,64}$/.test(d.name))
        .map((d) => {
          const full = path.resolve(SESSIONS_ROOT, d.name);
          const stat = fs.statSync(full);
          return { name: d.name, full, mtimeMs: stat.mtimeMs };
        })
        .sort((a, b) => b.mtimeMs - a.mtimeMs);
      for (const entry of entries) {
        const eventsPath = path.resolve(entry.full, "events.jsonl");
        if (fs.existsSync(eventsPath)) {
          const lines = fs.readFileSync(eventsPath, "utf8").split("\n").filter(Boolean);
          const snaps = fs.readdirSync(entry.full).filter((f) => f.endsWith(".jpg"));
          const meta: WalkSessionMeta = {
            sessionId: entry.name,
            dir: entry.full,
            eventsPath,
            startedAtMs: entry.mtimeMs,
            seq: lines.length,
            snapshotCount: snaps.length,
            lastWalkAheadSnapAt: 0,
          };
          this.sessions.set(entry.name, meta);
          this.latestSessionId = entry.name;
          return meta;
        }
      }
    } catch {
      // Ignore recovery errors
    }
    return null;
  }

  private resolveSessionDir(requestedSessionId?: string): { sessionId: string; dir: string; eventsPath: string } | null {
    const rootResolved = path.resolve(SESSIONS_ROOT);
    if (requestedSessionId) {
      if (!/^[A-Za-z0-9_-]{6,64}$/.test(requestedSessionId)) return null;
      const dir = path.resolve(rootResolved, requestedSessionId);
      if (!dir.startsWith(rootResolved + path.sep) || !fs.existsSync(dir)) return null;
      return { sessionId: requestedSessionId, dir, eventsPath: path.resolve(dir, "events.jsonl") };
    }
    const meta = this.getLatestSession();
    if (!meta) return null;
    const dir = path.resolve(meta.dir);
    if (!dir.startsWith(rootResolved + path.sep)) return null;
    return { sessionId: meta.sessionId, dir, eventsPath: path.resolve(dir, "events.jsonl") };
  }

  getSessionEvents(requestedSessionId?: string, limit = 250) {
    const resolved = this.resolveSessionDir(requestedSessionId);
    if (!resolved || !fs.existsSync(resolved.eventsPath)) {
      return { active: false, sessionId: null, totalEvents: 0, events: [], snapshots: [] };
    }
    const safeLimit = Math.max(1, Math.min(500, Math.floor(limit)));
    try {
      const lines = fs.readFileSync(resolved.eventsPath, "utf8").split("\n").filter(Boolean);
      const slice = lines.slice(-safeLimit);
      const events: Record<string, unknown>[] = [];
      for (const line of slice) {
        try {
          const parsed = JSON.parse(line);
          if (parsed && typeof parsed === "object") {
            events.push(parsed as Record<string, unknown>);
          }
        } catch {
          // Skip malformed JSONL line
        }
      }
      const snapshots = fs
        .readdirSync(resolved.dir)
        .filter((f) => /^[A-Za-z0-9._-]+\.jpg$/.test(f))
        .sort();
      return {
        active: true,
        sessionId: resolved.sessionId,
        totalEvents: lines.length,
        returnedEvents: events.length,
        snapshots,
        events,
      };
    } catch {
      return { active: false, sessionId: resolved.sessionId, totalEvents: 0, events: [], snapshots: [] };
    }
  }

  resolveSnapshotPath(filename: string, requestedSessionId?: string): string | null {
    if (!/^[A-Za-z0-9._-]+\.jpg$/.test(filename)) return null;
    const resolved = this.resolveSessionDir(requestedSessionId);
    if (!resolved) return null;
    const target = path.resolve(resolved.dir, filename);
    if (!target.startsWith(resolved.dir + path.sep)) return null;
    if (!fs.existsSync(target)) return null;
    return target;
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
    if (!jpegBuffer || jpegBuffer.length < 200 || jpegBuffer.length > 350_000) return null;
    // Enforce valid JPEG SOI magic bytes (0xFF 0xD8)
    if (jpegBuffer[0] !== 0xff || jpegBuffer[1] !== 0xd8) return null;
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
      const target = path.resolve(meta.dir, fileName);
      if (!target.startsWith(path.resolve(meta.dir) + path.sep)) return null;
      fs.writeFileSync(target, jpegBuffer);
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

// 2.2.0: the last compaction of each session on disk, so a gateway restart does not lose it.
// Without it the first turn after a restart sends the whole stored history (the compaction lived only in
// memory), which overflows the model's context. One JSON file per session: the summary, its boundary (an index
// into the session's standard messages) and a fingerprint of the messages before the boundary. A record is used
// only when the session's messages still produce the same fingerprint.
// The files hold summary text (quotes of the session), like the session transcript next to them: directory
// mode 700, files 600.
import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";

const VERSION = 1;

// JSON with object keys sorted, so key order does not change the fingerprint
function stableJson(v) {
  if (Array.isArray(v)) return `[${v.map(stableJson).join(",")}]`;
  if (v && typeof v === "object") {
    return `{${Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${stableJson(v[k])}`).join(",")}}`;
  }
  return JSON.stringify(v) ?? "null";
}

// What a message says, without host metadata (details, usage, timestamps) or thinking blocks, which can differ
// between the live view and the transcript read back after a restart.
function partKey(p) {
  if (typeof p === "string") return `t:${p}`;
  if (!p || typeof p !== "object") return `?:${String(p)}`;
  switch (p.type) {
    case "text":
      return `t:${p.text ?? ""}`;
    case "toolCall":
      return `c:${p.id ?? ""}:${p.name ?? ""}:${stableJson(p.arguments ?? null)}`;
    case "thinking":
      return "";
    default:
      return `o:${p.type ?? "?"}`;
  }
}

export function messagesFingerprint(messages, end = messages.length) {
  const h = crypto.createHash("sha256");
  for (let i = 0; i < end; i++) {
    const m = messages[i] ?? {};
    const parts = (Array.isArray(m.content) ? m.content.map(partKey) : [partKey(m.content ?? "")]).filter((k) => k !== "");
    h.update(`${m.role ?? "?"}\u0000${m.toolCallId ?? ""}\u0000${parts.join("\u0001")}\u0002`);
  }
  return h.digest("hex");
}

// Looser, for recognising a compacted session's history inside an internal run (memory flush, dreaming): the
// host may truncate tool results there, so tool-result text and tool-call arguments are left out; roles,
// tool-call ids and names, and user/assistant text stay.
export function looseFingerprint(messages, start = 0, end = messages.length) {
  const h = crypto.createHash("sha256");
  for (let i = start; i < end; i++) {
    const m = messages[i] ?? {};
    let parts = [];
    if (m.role !== "toolResult") {
      parts = (Array.isArray(m.content) ? m.content : [m.content ?? ""]).map((p) => {
        if (p && typeof p === "object" && p.type === "toolCall") return `c:${p.id ?? ""}:${p.name ?? ""}`;
        return partKey(p);
      }).filter((k) => k !== "");
    }
    h.update(`${m.role ?? "?"}\u0000${m.toolCallId ?? ""}\u0000${parts.join("\u0001")}\u0002`);
  }
  return h.digest("hex");
}

function fileFor(dir, sessionId) {
  return path.join(dir, `${crypto.createHash("sha256").update(String(sessionId)).digest("hex").slice(0, 40)}.json`);
}

export function createStateStore({ dir, maxFiles = 256, maxAgeDays = 30, now = () => Date.now() }) {
  let ready = null;
  const ensure = () => {
    ready ??= fs.mkdir(dir, { recursive: true, mode: 0o700 }).then(() => fs.chmod(dir, 0o700)).catch((e) => {
      ready = null;
      throw e;
    });
    return ready;
  };

  async function prune() {
    const names = (await fs.readdir(dir)).filter((n) => /^[0-9a-f]{40}\.json$/.test(n));
    const stats = [];
    for (const n of names) {
      try {
        stats.push([n, (await fs.stat(path.join(dir, n))).mtimeMs]);
      } catch {
        // gone meanwhile
      }
    }
    stats.sort((a, b) => b[1] - a[1]);
    const cutoff = now() - maxAgeDays * 86_400_000;
    for (const [i, [n, t]] of stats.entries()) {
      if (i >= maxFiles || t < cutoff) await fs.rm(path.join(dir, n), { force: true });
    }
  }

  return {
    dir,
    // -> {summary, boundary, fp, n, at} or null (missing, unreadable, other version)
    async get(sessionId) {
      let raw;
      try {
        raw = await fs.readFile(fileFor(dir, sessionId), "utf8");
      } catch {
        return null;
      }
      try {
        const r = JSON.parse(raw);
        if (r?.v !== VERSION || r.session !== String(sessionId) || typeof r.summary !== "string" || !r.summary
          || !Number.isInteger(r.boundary) || r.boundary <= 0 || typeof r.fp !== "string") return null;
        return r;
      } catch {
        return null;
      }
    },
    // messages: the standard messages the boundary indexes into
    async put(sessionId, { summary, boundary, messages }) {
      await ensure();
      const rec = { v: VERSION, session: String(sessionId), summary, boundary, n: messages.length,
        fp: messagesFingerprint(messages, boundary), at: now() };
      const file = fileFor(dir, sessionId);
      const tmp = `${file}.${crypto.randomBytes(6).toString("hex")}.tmp`;
      try {
        await fs.writeFile(tmp, JSON.stringify(rec), { mode: 0o600 });
        await fs.rename(tmp, file);
      } finally {
        await fs.rm(tmp, { force: true });
      }
      await prune().catch(() => {});
      return Buffer.byteLength(rec.summary);
    },
    async delete(sessionId) {
      await fs.rm(fileFor(dir, sessionId), { force: true });
    },
  };
}

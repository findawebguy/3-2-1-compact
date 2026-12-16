// 2.2.0: a session's last compaction survives a gateway restart (persistState).
import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { resolveConfig } from "../lib/config.js";
import { createLocalClient } from "../lib/local-client.js";
import { createCompact321Engine } from "../lib/engine.js";
import { createStateStore, messagesFingerprint } from "../lib/state-store.js";
import { Compactor } from "../lib/core/compactor.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const HEAD = [
  path.join(here, "..", "heads", "embeddinggemma-2", "head.onnx"),
  path.join(here, "..", "..", "heads", "full-v3.onnx"),
].find((p) => fs.existsSync(p));

class StubEmbedder {
  constructor() { this.device = "stub"; this.precision = "test"; }
  async embed(texts) {
    return texts.map((t) => {
      const v = new Float32Array(768);
      let x = crypto.createHash("sha1").update(t).digest().readUInt32LE(0) || 1;
      for (let i = 0; i < 768; i++) { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; x >>>= 0; v[i] = x / 2147483648 - 1; }
      return v;
    });
  }
}

function session(n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    out.push({ role: "user", content: [{ type: "text", text: `Step ${i}: check file src/mod${i}.js and fix the bug` }], timestamp: 1000 + 4 * i });
    out.push({ role: "assistant", content: [{ type: "toolCall", id: `call_${i}`, name: "read", arguments: { path: `src/mod${i}.js` } }], timestamp: 1001 + 4 * i });
    out.push({ role: "toolResult", toolCallId: `call_${i}`, toolName: "read", isError: false,
      content: [{ type: "text", text: `export const v${i} = ${i};\n`.repeat(40) }], timestamp: 1002 + 4 * i });
    out.push({ role: "assistant", content: [{ type: "text", text: `Fixed mod${i}.js: v${i} is now ${i + 1}.` }], timestamp: 1003 + 4 * i });
  }
  return out;
}

const tmpDir = () => fs.mkdtempSync(path.join(os.tmpdir(), "c321-state-"));
const until = async (f, ms = 3000) => {
  for (let t = 0; t < ms && !f(); t += 20) await new Promise((r) => setTimeout(r, 20));
  return f();
};

// one "gateway process": its own client (core state in memory) and engine, sharing the state folder
async function boot(dir, lines, extra = {}) {
  const cfg = resolveConfig({ head: HEAD, ...extra }, {});
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }), logger });
  client.start();
  await until(() => false, 0);
  for (let i = 0; i < 100 && !(await client.health()).ok; i++) await new Promise((r) => setTimeout(r, 20));
  return { cfg, client, logger, stateStore: cfg.persistState ? createStateStore({ dir }) : null };
}

test("fingerprint: same for host metadata and thinking changes, different for content changes", () => {
  const a = session(3);
  const b = structuredClone(a).map((m, i) => ({ ...m, timestamp: 9, details: { x: i }, usage: { input: 5 } }));
  b[1].content = [{ type: "thinking", thinking: "hmm", thinkingSignature: "sig" }, ...b[1].content];
  assert.equal(messagesFingerprint(a), messagesFingerprint(b));
  const c = structuredClone(a);
  c[2].content[0].text += "!";
  assert.notEqual(messagesFingerprint(a), messagesFingerprint(c));
  assert.equal(messagesFingerprint(a, 2), messagesFingerprint(c, 2)); // only the prefix counts
});

test("state store: round trip, file modes, version check, pruning", async () => {
  const dir = path.join(tmpDir(), "state");
  const st = createStateStore({ dir, maxFiles: 2 });
  const msgs = session(3);
  const bytes = await st.put("s1", { summary: "SUM", boundary: 4, messages: msgs });
  assert.equal(bytes, 3);
  const r = await st.get("s1");
  assert.equal(r.summary, "SUM");
  assert.equal(r.boundary, 4);
  assert.equal(r.n, 12);
  assert.equal(r.fp, messagesFingerprint(msgs, 4));
  assert.equal(fs.statSync(dir).mode & 0o777, 0o700);
  const files = fs.readdirSync(dir);
  assert.equal(files.length, 1);
  assert.equal(fs.statSync(path.join(dir, files[0])).mode & 0o777, 0o600);
  assert.ok(!files[0].includes("s1")); // file names do not carry session ids
  assert.equal(await st.get("other"), null);
  fs.writeFileSync(path.join(dir, files[0]), JSON.stringify({ ...r, v: 99 }));
  assert.equal(await st.get("s1"), null);
  for (const s of ["a", "b", "c"]) {
    await st.put(s, { summary: "x", boundary: 1, messages: msgs });
    await new Promise((res) => setTimeout(res, 15));
  }
  assert.equal(fs.readdirSync(dir).length, 2);
  assert.equal(await st.get("a"), null);
  assert.ok(await st.get("c"));
});

test("restart: the next assemble re-seeds from disk instead of sending the whole history", { skip: !HEAD && "no head file" }, async () => {
  const dir = tmpDir();
  const lines1 = [];
  const g1 = await boot(dir, lines1);
  const messages = session(12);
  const e1 = createCompact321Engine({ ...g1, readFullTranscript: async () => messages });
  const base = { sessionId: "sess-restart", sessionKey: "agent:main:main" };
  await e1.assemble({ ...base, messages });
  const comp = await e1.compact({ ...base, currentTokenCount: 30000, force: true });
  assert.equal(comp.compacted, true);
  assert.ok(await until(() => lines1.some((l) => l.includes("compaction stored session=sess-restart"))));
  const stored = lines1.find((l) => l.includes("compaction stored"));
  assert.match(stored, /^\[compact-321\] compaction stored session=sess-restart boundary=\d+\/48 bytes=\d+ ms=\d+$/);

  // "restart": a new process with empty memory, same state folder; the session gained a turn meanwhile
  const lines2 = [];
  const g2 = await boot(dir, lines2);
  const later = [...messages, { role: "user", content: [{ type: "text", text: "next step" }], timestamp: 5000 }];
  const e2 = createCompact321Engine({ ...g2, readFullTranscript: async () => later });
  const res = await e2.assemble({ ...base, messages: later, availableTools: new Set(["recall_turns"]) });
  assert.ok(lines2.some((l) => /stored compaction found session=sess-restart boundary=\d+\/49 age_s=\d+$/.test(l)), lines2.join("\n"));
  assert.ok(lines2.some((l) => /reseeded session=sess-restart \(cut \d+\)/.test(l)));
  const boundary = comp.result.details.boundary;
  assert.equal(res.messages.length, 1 + later.length - boundary);
  assert.equal(res.messages[0].content[0].text, comp.result.summary);
  assert.ok(res.estimatedTokens < g1.cfg.keepRecentTokens + 50000);
  for (const l of [...lines1, ...lines2]) assert.doesNotMatch(l, /mod\d|export const/); // no session text in logs
});

test("restart: a changed prefix or persistState=false leaves the session uncompacted", { skip: !HEAD && "no head file" }, async () => {
  const dir = tmpDir();
  const lines1 = [];
  const g1 = await boot(dir, lines1);
  const messages = session(12);
  const e1 = createCompact321Engine({ ...g1, readFullTranscript: async () => messages });
  const base = { sessionId: "sess-changed", sessionKey: "agent:main:main" };
  await e1.assemble({ ...base, messages });
  await e1.compact({ ...base, currentTokenCount: 30000, force: true });
  assert.ok(await until(() => lines1.some((l) => l.includes("compaction stored"))));

  const edited = structuredClone(messages);
  edited[2].content[0].text = "different";
  const lines2 = [];
  const g2 = await boot(dir, lines2);
  const e2 = createCompact321Engine({ ...g2, readFullTranscript: async () => edited });
  const res = await e2.assemble({ ...base, messages: edited });
  assert.equal(res.messages.length, edited.length);
  assert.ok(lines2.some((l) => /stored compaction not used session=sess-changed reason=prefix_changed boundary=\d+ messages=48$/.test(l)));
  assert.ok(!lines2.some((l) => l.includes("reseeded")));

  const lines3 = [];
  const g3 = await boot(dir, lines3, { persistState: false });
  assert.equal(g3.stateStore, null);
  const e3 = createCompact321Engine({ ...g3, readFullTranscript: async () => messages });
  const res3 = await e3.assemble({ ...base, messages });
  assert.equal(res3.messages.length, messages.length);
  assert.ok(!lines3.some((l) => l.includes("stored compaction")));
});

test("fingerprint: key order inside tool-call arguments does not matter", () => {
  const a = [{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "edit", arguments: { path: "a", oldText: "x", newText: "y" } }] }];
  const b = [{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "edit", arguments: { newText: "y", path: "a", oldText: "x" } }] }];
  assert.equal(messagesFingerprint(a), messagesFingerprint(b));
});

test("restart: a turn that arrives while the core is still loading waits for it and re-seeds", { skip: !HEAD && "no head file" }, async () => {
  const dir = tmpDir();
  const lines1 = [];
  const g1 = await boot(dir, lines1);
  const messages = session(12);
  const e1 = createCompact321Engine({ ...g1, readFullTranscript: async () => messages });
  const base = { sessionId: "sess-slow", sessionKey: "agent:main:main" };
  await e1.assemble({ ...base, messages });
  await e1.compact({ ...base, currentTokenCount: 30000, force: true });
  assert.ok(await until(() => lines1.some((l) => l.includes("compaction stored"))));

  const lines2 = [];
  const cfg = resolveConfig({ head: HEAD }, {});
  const logger = { info: (m) => lines2.push(m), warn: (m) => lines2.push(`WARN ${m}`) };
  const client = createLocalClient({
    cfg, logger,
    createCompactor: async (o) => { await new Promise((r) => setTimeout(r, 300)); return Compactor.create({ ...o, embedder: new StubEmbedder() }); },
  });
  client.start();
  const e2 = createCompact321Engine({ cfg, client, logger, stateStore: createStateStore({ dir }), readFullTranscript: async () => messages });
  const res = await e2.assemble({ ...base, messages });
  assert.ok(res.messages.length < messages.length, lines2.join("\n"));
  assert.ok(lines2.some((l) => /reseeded session=sess-slow/.test(l)));
});

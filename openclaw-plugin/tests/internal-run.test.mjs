// 2.3.0: internal runs (memory flush, dreaming) that carry a compacted session's history get its compacted view.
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
import { createStateStore, looseFingerprint } from "../lib/state-store.js";
import { Compactor } from "../lib/core/compactor.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const HEAD = [
  path.join(here, "..", "heads", "embeddinggemma-2", "head.onnx"),
  path.join(here, "..", "..", "heads", "full-v3.onnx"),
].find((p) => fs.existsSync(p));
const skip = !HEAD && "no head file";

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
const FLUSH = { role: "user", content: [{ type: "text", text: "Pre-compaction memory flush: store durable memories now." }] };
const MAIN = { sessionId: "sess-main", sessionKey: "agent:main:dashboard:abc" };
const FLUSH_RUN = { sessionId: "internal-session-effects-9f07", sessionKey: "agent:main:internal-session-effects:9f07-xyz" };

async function compactedEngine(extra = {}, lines = []) {
  const cfg = resolveConfig({ head: HEAD, ...extra }, {});
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, logger, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }) });
  client.start();
  for (let i = 0; i < 100 && !(await client.health()).ok; i++) await new Promise((r) => setTimeout(r, 20));
  const messages = session(12);
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => messages, ...(extra.engine ?? {}) });
  await engine.assemble({ ...MAIN, messages });
  const comp = await engine.compact({ ...MAIN, currentTokenCount: 30000, force: true });
  assert.equal(comp.compacted, true);
  return { engine, messages, comp, lines, cfg, client, logger };
}

test("loose fingerprint ignores tool-result text and tool-call arguments, not user text", () => {
  const a = session(3);
  const b = structuredClone(a);
  b[2].content[0].text = "[truncated]";
  b[1].content[0].arguments = { path: "elsewhere" };
  assert.equal(looseFingerprint(a), looseFingerprint(b));
  const c = structuredClone(a);
  c[4].content[0].text = "other";
  assert.notEqual(looseFingerprint(a), looseFingerprint(c));
  assert.equal(looseFingerprint(a, 1, 5), looseFingerprint([{ role: "user", content: "x" }, ...a], 2, 6));
});

test("memory-flush run gets the compacted view of the session it carries", { skip }, async () => {
  const { engine, messages, comp, lines } = await compactedEngine();
  const boundary = comp.result.details.boundary;
  const flushMsgs = [...messages, FLUSH];
  const res = await engine.assemble({ ...FLUSH_RUN, messages: flushMsgs });
  assert.equal(res.messages.length, 1 + flushMsgs.length - boundary);
  assert.equal(res.messages[0].content[0].text, comp.result.summary);
  assert.deepEqual(res.messages.at(-1), FLUSH);
  assert.equal(res.requestCompaction, undefined);
  assert.ok(res.estimatedTokens > 0);
  const line = lines.find((l) => l.includes("internal-run view"));
  assert.match(line, /^\[compact-321\] internal-run view session=internal-session-effects-9f07 sessionKey=agent:main:internal-session-effects:9f07-xyz parent=sess-main offset=0 boundary=\d+\/49 assembled=\d+ estimatedTokens=\d+ before=\d+$/);
  await engine.assemble({ ...FLUSH_RUN, messages: flushMsgs });
  assert.equal(lines.filter((l) => l.includes("internal-run view")).length, 1); // once per run
  for (const l of lines) assert.doesNotMatch(l, /mod\d|export const|memory flush/i);
});

test("internal run still matches with truncated tool results and a prepended message", { skip }, async () => {
  const { engine, messages, comp } = await compactedEngine();
  const boundary = comp.result.details.boundary;
  const trimmed = structuredClone(messages).map((m) => (m.role === "toolResult" ? { ...m, content: [{ type: "text", text: "[truncated]" }] } : m));
  const pre = { role: "user", content: [{ type: "text", text: "flush instructions" }] };
  const res = await engine.assemble({ ...FLUSH_RUN, messages: [pre, ...trimmed, FLUSH] });
  assert.deepEqual(res.messages[0], pre);
  assert.equal(res.messages[1].content[0].text, comp.result.summary);
  assert.equal(res.messages.length, 2 + (messages.length + 1 - boundary));
});

test("internal run passes through: other agent, changed history, or compactInternalRuns=false", { skip }, async () => {
  const { engine, messages, lines } = await compactedEngine();
  const other = await engine.assemble({ sessionId: "internal-session-effects-x", sessionKey: "agent:oracle:internal-session-effects:x", messages: [...messages, FLUSH] });
  assert.equal(other.messages.length, messages.length + 1);
  assert.ok(lines.some((l) => /internal-run passthrough session=internal-session-effects-x .* reason=no_compacted_parent candidates=0 messages=49$/.test(l)));
  const edited = structuredClone(messages);
  edited[0].content[0].text = "a different first request";
  const changed = await engine.assemble({ ...FLUSH_RUN, messages: [...edited, FLUSH] });
  assert.equal(changed.messages.length, edited.length + 1);
  assert.ok(lines.some((l) => /internal-run passthrough session=internal-session-effects-9f07 .* reason=no_match candidates=1 messages=49$/.test(l)));

  const off = await compactedEngine({ compactInternalRuns: false });
  const res = await off.engine.assemble({ ...FLUSH_RUN, messages: [...off.messages, FLUSH] });
  assert.equal(res.messages.length, off.messages.length + 1);
  assert.ok(!off.lines.some((l) => l.includes("internal-run")));
});

test("after a restart, the restored session is a parent for internal runs", { skip }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "c321-int-"));
  const lines1 = [];
  const first = await compactedEngine({ engine: { stateStore: createStateStore({ dir }) } }, lines1);
  for (let i = 0; i < 150 && !lines1.some((l) => l.includes("compaction stored")); i++) await new Promise((r) => setTimeout(r, 20));
  const lines2 = [];
  const cfg = resolveConfig({ head: HEAD }, {});
  const logger = { info: (m) => lines2.push(m), warn: (m) => lines2.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, logger, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }) });
  client.start();
  const engine = createCompact321Engine({ cfg, client, logger, stateStore: createStateStore({ dir }), readFullTranscript: async () => first.messages });
  await engine.assemble({ ...MAIN, messages: first.messages });
  assert.ok(lines2.some((l) => l.includes("reseeded session=sess-main")));
  const res = await engine.assemble({ ...FLUSH_RUN, messages: [...first.messages, FLUSH] });
  assert.ok(res.messages.length < first.messages.length);
  assert.ok(lines2.some((l) => l.includes("internal-run view") && l.includes("parent=sess-main")));
});

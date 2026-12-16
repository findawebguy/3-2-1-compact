// In-process mode (plugin 2.0): config defaults, the local client's loading behaviour, and a full engine
// lifecycle on the real head with a deterministic stand-in embedder (no model download, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { resolveConfig } from "../lib/config.js";
import { createLocalClient } from "../lib/local-client.js";
import { createCompact321Engine } from "../lib/engine.js";
import { Compactor } from "../lib/core/compactor.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const HEAD = [
  path.join(here, "..", "heads", "embeddinggemma-2", "head.onnx"),
  path.join(here, "..", "..", "heads", "full-v3.onnx"),
].find((p) => fs.existsSync(p));

// 768-d vectors from sha1 of the text: stable, distinct per text, no model needed.
class StubEmbedder {
  constructor() { this.device = "stub"; this.precision = "test"; this.calls = 0; }
  async embed(texts, prefix = null) {
    this.calls += 1;
    return texts.map((t) => {
      const v = new Float32Array(768);
      let x = crypto.createHash("sha1").update(`${prefix ?? ""}${t}`).digest().readUInt32LE(0) || 1;
      for (let i = 0; i < 768; i++) {
        x ^= x << 13; x ^= x >>> 17; x ^= x << 5; x >>>= 0;
        v[i] = x / 2147483648 - 1;
      }
      return v;
    });
  }
}

function session(n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    out.push({ role: "user", content: [{ type: "text", text: `Step ${i}: check file src/mod${i}.js and fix the bug` }], timestamp: 1000 + 4 * i });
    out.push({
      role: "assistant",
      content: [{ type: "toolCall", id: `call_${i}`, name: "read", arguments: { path: `src/mod${i}.js` } }],
      timestamp: 1001 + 4 * i,
    });
    out.push({
      role: "toolResult", toolCallId: `call_${i}`, toolName: "read", isError: false,
      content: [{ type: "text", text: `export const v${i} = ${i};\n`.repeat(40) }], timestamp: 1002 + 4 * i,
    });
    out.push({ role: "assistant", content: [{ type: "text", text: `Fixed mod${i}.js: v${i} is now ${i + 1}.` }], timestamp: 1003 + 4 * i });
  }
  return out;
}

test("config: in-process is the default; sidecarUrl opts into the 1.x sidecar mode", () => {
  const d = resolveConfig({}, {});
  assert.equal(d.sidecarUrl, "");
  assert.equal(d.embedder, "auto");
  assert.equal(d.embedModel, "");
  assert.equal(d.embedServers, null);
  assert.equal(d.head, "");
  assert.equal(d.threads, 4);
  assert.equal(d.maxSessions, 64);
  const c = resolveConfig({
    sidecarUrl: "http://127.0.0.1:10090/", embedder: " http://127.0.0.1:8001 ", embedModel: "embeddinggemma-2",
    embedServers: ["http://127.0.0.1:8001/", "", 3], head: "/x/head.onnx", threads: 0, maxSessions: 8,
  }, {});
  assert.equal(c.sidecarUrl, "http://127.0.0.1:10090");
  assert.equal(c.embedder, "http://127.0.0.1:8001");
  assert.equal(c.embedModel, "embeddinggemma-2");
  assert.deepEqual(c.embedServers, ["http://127.0.0.1:8001"]);
  assert.equal(c.head, "/x/head.onnx");
  assert.equal(c.threads, 0);
  assert.equal(c.maxSessions, 8);
});

test("local client: passes config to the Compactor; assemble/seed fail fast while loading; load errors surface", async () => {
  const cfg = resolveConfig({ embedder: "onnx:cpu", embedModel: "m", head: "/h.onnx", threads: 2, maxSessions: 5, embedServers: ["http://a"] }, {});
  let opts = null;
  let release;
  const gate = new Promise((r) => { release = r; });
  const fake = { embedder: { device: "cpu", precision: "fp32" }, spec: { name: "t" }, sessions: new Map(), assemble: async () => ({ ok: 1 }) };
  const client = createLocalClient({ cfg, createCompactor: async (o) => { opts = o; await gate; return fake; } });
  client.start();
  assert.equal(opts.embedder, "onnx:cpu");
  assert.equal(opts.model, "m");
  assert.equal(opts.head, "/h.onnx");
  assert.equal(opts.threads, 2);
  assert.equal(opts.maxSessions, 5);
  assert.deepEqual(opts.servers, ["http://a"]);
  await assert.rejects(() => client.assemble({ session: "s", messages: [] }), /still loading/);
  assert.equal((await client.health()).ok, false);
  await assert.rejects(() => client.recall({ session: "s", query: "x" }, { timeoutMs: 20 }), /timed out/);
  release();
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(await client.assemble({ session: "s", messages: [] }), { ok: 1 });
  assert.equal((await client.health()).ok, true);

  const warns = [];
  const broken = createLocalClient({
    cfg, logger: { warn: (m) => warns.push(m) }, createCompactor: async () => { throw new Error("no head"); },
  });
  await assert.rejects(() => broken.compact({ session: "s", messages: [] }, { timeoutMs: 1000 }), /no head/);
  await assert.rejects(() => broken.seed({ session: "s", messages: [] }), /unavailable \(no head; next try in 30 s\)/);
  assert.match(warns[0], /load failed \(attempt 1, next try in 30 s\): no head/);
});

test("in-process lifecycle on the real head: assemble -> compact -> assemble -> recall", { skip: !HEAD && "no head file" }, async () => {
  const cfg = resolveConfig({ head: HEAD }, {});
  const emb = new StubEmbedder();
  const lines = [];
  const client = createLocalClient({
    cfg, createCompactor: (o) => Compactor.create({ ...o, embedder: emb }),
    logger: { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) },
  });
  client.start();
  const messages = session(12);
  let persisted = [...messages];
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => persisted });
  const base = { sessionId: "sess-local", sessionKey: "agent:main:main" };
  for (let i = 0; i < 50 && !(await client.health()).ok; i++) await new Promise((r) => setTimeout(r, 20));
  assert.equal((await client.health()).ok, true);

  const pre = await engine.assemble({ ...base, messages, availableTools: new Set(["recall_turns"]) });
  assert.equal(pre.messages.length, messages.length);

  const comp = await engine.compact({ ...base, currentTokenCount: 30000, force: true });
  const stats = lines.find((l) => l.includes("compact-stats"));
  assert.match(stats, /^\[compact-321\] compact-stats session=sess-local sessionKey=agent:main:main ms=\d+ n_messages=48 turns=\d+ compacted_turns=\d+ kept=\d+ /);
  assert.match(stats, / before_tokens=\d+ summary_tokens=\d+ tail_tokens=\d+ /);
  assert.match(stats, / layers=full:\d+,shortened:\d+,one_line:\d+,id_only:\d+,aged_out:\d+ focus_turns=[\d,-]+$/);
  assert.doesNotMatch(stats, /mod\d|export const/); // no session text
  assert.equal(comp.ok, true);
  assert.equal(comp.compacted, true);
  assert.match(comp.result.summary, /3-2-1-compact/);
  assert.ok(comp.result.tokensAfter < 30000);

  const post = await engine.assemble({ ...base, messages, availableTools: new Set(["recall_turns"]) });
  assert.ok(post.messages.length < messages.length);
  assert.match(post.messages[0].content[0].text, /3-2-1-compact/);
  assert.match(post.systemPromptAddition, /recall_turns/);
  // no tool result in the kept tail has lost its call
  const calls = new Set(post.messages.flatMap((m) => (Array.isArray(m.content) ? m.content : []))
    .filter((b) => b.type === "toolCall").map((b) => b.id));
  for (const m of post.messages.filter((x) => x.role === "toolResult")) assert.ok(calls.has(m.toolCallId), m.toolCallId);

  // early text re-stamped, same turns: the compaction is kept ("tolerated"), one line per new event
  const restamped = messages.map((m, i) => (i === 0 ? { ...m, content: [{ type: "text", text: "Step 0 (edited)" }] } : m));
  const tol = await client.assemble({ session: "sess-local", messages: restamped });
  assert.ok(tol.summary);
  await client.assemble({ session: "sess-local", messages: restamped });
  const tl = lines.filter((l) => l.includes("assemble-tolerated"));
  assert.equal(tl.length, 1);
  assert.match(tl[0], /^\[compact-321\] assemble-tolerated session=sess-local count=1 changed_turns=1$/);
  // an early tool call disappears: the stored compaction no longer fits and is dropped, with one line
  const altered = [restamped[0], { role: "assistant", content: [{ type: "text", text: "no tool" }], timestamp: 1001 },
    ...restamped.slice(3)];
  const mis = await client.assemble({ session: "sess-local", messages: altered });
  assert.equal(mis.compacted, false);
  await client.assemble({ session: "sess-local", messages: altered });
  const mm = lines.filter((l) => l.includes("assemble-mismatch"));
  assert.equal(mm.length, 1);
  assert.match(mm[0], /^WARN \[compact-321\] assemble-mismatch session=sess-local cut=\d+ first_diff_turn=1 assemble_turns=\d+ assemble_messages=47 \(stored compaction dropped\)$/);
  assert.ok(lines.every((l) => !/export const|Step 0|no tool/.test(l))); // no session text in any line

  const r = await client.recall({ session: "sess-local", ids: ["T1"], messages }, { timeoutMs: 5000 });
  assert.match(JSON.stringify(r), /T1 assistant.*src\/mod0\.js/);
  assert.ok(emb.calls > 0);
  assert.equal(client.stats().length > 0 || Array.isArray(client.stats()), true);
});

test("sidecar mode does not load the native modules (lib/core is imported lazily)", async () => {
  const src = fs.readFileSync(path.join(here, "..", "lib", "local-client.js"), "utf8");
  assert.doesNotMatch(src, /^import .*core\//m);
  const idx = fs.readFileSync(path.join(here, "..", "index.js"), "utf8");
  assert.doesNotMatch(idx, /^import .*(core\/|onnxruntime|tokenizers)/m);
  const { KEEP_RECENT_TOKENS } = await import("../lib/core/compactor.js");
  assert.equal(KEEP_RECENT_TOKENS, 8000);
});

test("float16 rounding fallback (Node < 24) equals Math.f16round", { skip: typeof Math.f16round !== "function" && "no Math.f16round to compare with" }, async () => {
  const { f16roundPoly } = await import("../lib/core/embedder.js");
  const edge = [0, -0, 1, -1, 65504, 65519.99, 65520, -65520, 2 ** -14, 2 ** -24, 2 ** -25, 3 * 2 ** -26, 2 ** -26,
    1 + 2 ** -11, 1 + 3 * 2 ** -11, 0.1, 1e-8, 5.960464477539063e-8, 6.103515625e-5 - 2 ** -26, Infinity, -Infinity, NaN];
  for (const x of edge) assert.ok(Object.is(f16roundPoly(x), Math.f16round(x)), `x=${x}`);
  const buf = new Float32Array(1);
  for (let i = 0; i < 200000; i++) {
    const x = (Math.random() * 2 - 1) * 2 ** (Math.floor(Math.random() * 44) - 28);
    buf[0] = x;
    assert.ok(Object.is(f16roundPoly(x), Math.f16round(x)), `x=${x}`);
    assert.ok(Object.is(f16roundPoly(buf[0]), Math.f16round(buf[0])), `f32 x=${buf[0]}`);
  }
});

test("local client: a failed load is retried after 30 s, then 60 s, ... (not on every call); success resets", async () => {
  let t = 1_000_000;
  let calls = 0;
  let fail = true;
  const warns = [];
  const fake = { embedder: { device: "x", precision: "y" }, spec: { name: "t" }, sessions: new Map(), assemble: () => ({ ok: 1 }) };
  const client = createLocalClient({
    cfg: resolveConfig({}, {}), now: () => t, logger: { warn: (m) => warns.push(m) },
    createCompactor: async () => { calls += 1; if (fail) throw new Error("embedder down"); return fake; },
  });
  await assert.rejects(() => client.compact({ session: "s", messages: [] }, { timeoutMs: 1000 }), /embedder down/);
  assert.equal(calls, 1);
  for (let i = 0; i < 5; i++) {
    await assert.rejects(() => client.assemble({ session: "s", messages: [] }), /unavailable \(embedder down; next try in 30 s\)/);
  }
  await assert.rejects(() => client.recall({ session: "s", query: "x" }, { timeoutMs: 1000 }), /next try in 30 s/);
  assert.equal(calls, 1);
  assert.equal((await client.health()).failures, 1);
  t += 30_000;
  await assert.rejects(() => client.compact({ session: "s", messages: [] }, { timeoutMs: 1000 }), /embedder down/);
  assert.equal(calls, 2);
  t += 59_000;
  await assert.rejects(() => client.assemble({ session: "s", messages: [] }), /next try in 1 s/);
  assert.equal(calls, 2);
  for (let i = 0; i < 4; i++) { t += 400_000; await client.embedTurn({ session: "s", messages: [] }, { timeoutMs: 1000 }).catch(() => {}); }
  assert.equal(calls, 6);
  assert.match(warns.at(-1), /attempt 6, next try in 300 s/);
  t += 300_000;
  fail = false;
  assert.deepEqual(await client.assemble({ session: "s", messages: [] }).catch((e) => e.message), "assemble: 3-2-1-compact is still loading (last error: embedder down)");
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(await client.assemble({ session: "s", messages: [] }), { ok: 1 });
  assert.equal((await client.health()).ok, true);
  assert.equal(calls, 7);
  assert.equal(warns.length, 6);
});

test("compactStatsLine: counts only, tolerates missing stats", async () => {
  const { compactStatsLine } = await import("../lib/engine.js");
  assert.equal(compactStatsLine("s1", undefined, 5, 10, null), "compact-stats session=s1 ms=5 n_messages=10");
  assert.equal(
    compactStatsLine("s1", "agent:main:main", 7, 20, { turns: 10, compacted_turns: 6, kept: 4, layer_mid: 1, layer_index: 1,
      layer_ids: 0, summary_tokens: 300, focus: [2, 5], reason: "free text never logged" }),
    "compact-stats session=s1 sessionKey=agent:main:main ms=7 n_messages=20 turns=10 compacted_turns=6 kept=4 " +
      "summary_tokens=300 layers=full:2,shortened:1,one_line:1,id_only:2,aged_out:0 focus_turns=2,5",
  );
});

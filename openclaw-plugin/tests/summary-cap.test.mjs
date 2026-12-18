// 2.1.0: summaryMaxTokens (cap on the summary part of a compaction) and the logged prompt overhead.
import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { resolveConfig } from "../lib/config.js";
import { createLocalClient } from "../lib/local-client.js";
import { createSidecarClient } from "../lib/client.js";
import { createCompact321Engine, compactStatsLine } from "../lib/engine.js";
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
    out.push({ role: "user", content: [{ type: "text", text: `Step ${i}: check src/mod${i}.js and fix the failing test ${i}` }] });
    out.push({ role: "assistant", content: [{ type: "text", text: `Finding: mod${i} has an off-by-one in loop ${i}. ` + "detail ".repeat(60) },
      { type: "toolCall", id: `c${i}`, name: "edit", arguments: { path: `src/mod${i}.js`, oldText: `i < n${i}`, newText: `i <= n${i}` } }] });
    out.push({ role: "toolResult", toolCallId: `c${i}`, toolName: "edit", isError: false,
      content: [{ type: "text", text: `edited src/mod${i}.js\n` + `line ${i}\n`.repeat(30) }] });
    out.push({ role: "assistant", content: [{ type: "text", text: `Verified: test ${i} passes now. ` + "ok ".repeat(40) }] });
  }
  return out;
}

test("config: summaryMaxTokens defaults to 0 (no cap) and takes non-negative integers only", () => {
  assert.equal(resolveConfig({}, {}).summaryMaxTokens, 0);
  assert.equal(resolveConfig({ summaryMaxTokens: 16000 }, {}).summaryMaxTokens, 16000);
  assert.equal(resolveConfig({ summaryMaxTokens: -5 }, {}).summaryMaxTokens, 0);
  assert.equal(resolveConfig({ summaryMaxTokens: "16000" }, {}).summaryMaxTokens, 0);
  assert.equal(resolveConfig({ summaryMaxTokens: 1.5 }, {}).summaryMaxTokens, 0);
});

test("core: the cap bounds the summary; omitted turns stay listed for recall", { skip: !HEAD && "no head file" }, async () => {
  const c = await Compactor.create({ embedder: new StubEmbedder(), head: HEAD });
  const msgs = session(80);
  const free = await c.compact("s", msgs, null, { keepRecentTokens: 500, force: true });
  const cap = Math.floor(free.stats.summary_tokens / 3);
  const capped = await c.compact("s", msgs, null, { keepRecentTokens: 500, force: true, summaryBudgetTokens: cap });
  assert.ok(capped.stats.summary_tokens <= cap * 1.05, `${capped.stats.summary_tokens} > ${cap}`);
  assert.ok(capped.stats.summary_tokens < free.stats.summary_tokens);
  assert.ok(capped.stats.budget_dropped > 0);
  assert.equal(capped.boundary, free.boundary); // the cap changes the summary only, not the kept tail
  assert.match(capped.summary, /## Omitted \(\d+ turns; fetch any with recall_turns ids=\[n\]\)/);
  assert.ok(capped.estimated_tokens < free.estimated_tokens);
});

test("local client passes the cap to the core only when it is set", async () => {
  const seen = [];
  const fake = { embedder: { device: "x", precision: "y" }, spec: { name: "t" }, sessions: new Map(),
    compact: async (s, m, t, o) => { seen.push(o); return { boundary: 1, summary: "x", stats: {} }; } };
  const client = createLocalClient({ cfg: resolveConfig({}, {}), createCompactor: async () => fake });
  client.start();
  await client.compact({ session: "a", messages: [], keep_recent_tokens: 8000, focus: 3 }, { timeoutMs: 2000 });
  await client.compact({ session: "a", messages: [], keep_recent_tokens: 8000, focus: 3, summary_budget_tokens: 16000 }, { timeoutMs: 2000 });
  assert.equal(seen[0].summaryBudgetTokens, null);
  assert.equal(seen[1].summaryBudgetTokens, 16000);
});

test("sidecar client sends summary_budget_tokens only when set", async () => {
  const bodies = [];
  const fetchImpl = async (url, init) => {
    bodies.push(JSON.parse(init.body));
    return new Response(JSON.stringify({ boundary: 1, summary: "x" }), { status: 200, headers: { "Content-Type": "application/json" } });
  };
  const sc = createSidecarClient({ baseUrl: "http://127.0.0.1:1", fetchImpl });
  await sc.compact({ session: "a", messages: [], keep_recent_tokens: 8000 });
  await sc.compact({ session: "a", messages: [], keep_recent_tokens: 8000, summary_budget_tokens: 12000 });
  assert.equal("summary_budget_tokens" in bodies[0], false);
  assert.equal(bodies[1].summary_budget_tokens, 12000);
});

test("compact-stats: sizing_overhead and prompt_after_est_sizing next to the last reading", () => {
  const line = compactStatsLine("s", "k", 5, 10, {}, { overhead: 23111, sizingOverhead: 16258, tokensAfter: 5799 });
  assert.match(line, / prompt_overhead=23111 prompt_after_est=28910 sizing_overhead=16258 prompt_after_est_sizing=22057$/);
});

test("compact-stats: summary_cap, prompt_overhead and prompt_after_est only when known", () => {
  const st = { turns: 10, compacted_turns: 6, kept: 3, summary_tokens: 900 };
  const plain = compactStatsLine("s", "k", 5, 40, st);
  assert.doesNotMatch(plain, /summary_cap|prompt_overhead|prompt_after_est/);
  const full = compactStatsLine("s", "k", 5, 40, st, { summaryCap: 16000, overhead: 22146, tokensAfter: 45772 });
  assert.match(full, / summary_cap=16000 prompt_overhead=22146 prompt_after_est=67918$/);
  assert.doesNotMatch(compactStatsLine("s", "k", 5, 40, st, { summaryCap: 0 }), /summary_cap/);
});

test("engine: cap reaches the compaction; overhead is measured from provider usage and logged", { skip: !HEAD && "no head file" }, async () => {
  const cfg = resolveConfig({ head: HEAD, summaryMaxTokens: 300 }, {});
  const lines = [];
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }), logger });
  client.start();
  for (let i = 0; i < 50 && !(await client.health()).ok; i++) await new Promise((r) => setTimeout(r, 20));
  const messages = session(30);
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => messages });
  const base = { sessionId: "cap-1", sessionKey: "agent:main:main" };
  const first = await engine.assemble({ ...base, messages });
  assert.ok(first.estimatedTokens > 0);
  // the host reports what the provider counted for that request: the plugin's messages plus 7000 of its own
  const budget = { contextWindowTokens: 1_000_000, reserveTokens: 0, promptTokens: first.estimatedTokens + 7000, source: "provider_context_usage" };
  const second = await engine.assemble({ ...base, messages, budget });
  assert.equal(second.requestCompaction, undefined);
  const comp = await engine.compact({ ...base, currentTokenCount: 30000, force: true });
  assert.equal(comp.compacted, true);
  const stats = lines.find((l) => l.includes("compact-stats"));
  const sum = Number(/ summary_tokens=(\d+)/.exec(stats)[1]);
  assert.ok(sum <= 300 * 1.05 + 150, `summary_tokens=${sum}`); // 500-char floor in the core
  assert.match(stats, / summary_cap=300 prompt_overhead=7000 prompt_after_est=\d+$/);
  const after = Number(/prompt_after_est=(\d+)/.exec(stats)[1]);
  const tokensAfter = Number(/tokensAfter=(\d+)/.exec(lines.find((l) => l.includes("POST /compact 200")))[1]);
  assert.equal(after, tokensAfter + 7000);
});

test("engine: an estimate-sourced budget does not set the overhead", { skip: !HEAD && "no head file" }, async () => {
  const cfg = resolveConfig({ head: HEAD }, {});
  const lines = [];
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }), logger });
  client.start();
  for (let i = 0; i < 50 && !(await client.health()).ok; i++) await new Promise((r) => setTimeout(r, 20));
  const messages = session(30);
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => messages });
  const base = { sessionId: "cap-2", sessionKey: "agent:main:main" };
  const first = await engine.assemble({ ...base, messages });
  await engine.assemble({ ...base, messages, budget: { contextWindowTokens: 1_000_000, reserveTokens: 0, promptTokens: first.estimatedTokens + 7000, source: "estimate" } });
  await engine.compact({ ...base, currentTokenCount: 30000, force: true });
  const stats = lines.find((l) => l.includes("compact-stats"));
  assert.doesNotMatch(stats, /prompt_overhead|summary_cap/);
});

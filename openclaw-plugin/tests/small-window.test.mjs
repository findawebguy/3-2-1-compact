// 2.4.0: small context windows. The kept tail and the summary are sized to the room the fixed prompt overhead
// (system prompt, tools) leaves, a compaction that cannot get under the limit is not repeated on every call, and
// per-agent overrides apply.
import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { resolveConfig, settingsFor } from "../lib/config.js";
import { createLocalClient } from "../lib/local-client.js";
import { createCompact321Engine } from "../lib/engine.js";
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

// one turn = 4 messages; the tool result is about 1,500 tokens
function turn(i) {
  return [
    { role: "user", content: [{ type: "text", text: `Step ${i}: read docs/page${i}.md and draft section ${i}` }] },
    { role: "assistant", content: [{ type: "text", text: `Reading page ${i}.` },
      { type: "toolCall", id: `r${i}`, name: "read", arguments: { path: `docs/page${i}.md` } }] },
    { role: "toolResult", toolCallId: `r${i}`, toolName: "read", isError: false,
      content: [{ type: "text", text: `# Page ${i}\n` + `Paragraph ${i} about the product, its pricing and its audience. `.repeat(85) }] },
    { role: "assistant", content: [{ type: "text", text: `Draft of section ${i}: ` + "words ".repeat(60) }] },
  ];
}

async function setup(pluginConfig) {
  const cfg = resolveConfig({ head: HEAD, autoSizeSmallWindows: true, ...pluginConfig }, {});
  const lines = [];
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }), logger });
  client.start();
  for (let i = 0; i < 50 && !(await client.health()).ok; i++) await new Promise((r) => setTimeout(r, 20));
  let transcript = [];
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => transcript });
  return { engine, lines, setTranscript: (m) => { transcript = m; } };
}

// Drive the engine like the host: each model call reports the provider's count for the previous request
// (overhead + the plugin's last view); a requested compaction runs before the next call.
async function drive({ engine, setTranscript }, { window, reserve, overhead, turns, sessionId }) {
  const base = { sessionId, sessionKey: "agent:content-creator:main" };
  const limit = Math.floor((window - reserve) * 0.9);
  let messages = [];
  let lastEst = null;
  const calls = [];
  for (let i = 0; i < turns; i++) {
    messages = [...messages, ...turn(i)];
    setTranscript(messages);
    const budget = lastEst === null ? undefined : {
      contextWindowTokens: window, reserveTokens: reserve, promptTokens: overhead + lastEst, source: "provider_context_usage",
    };
    const view = await engine.assemble({ ...base, messages, ...(budget ? { budget } : {}) });
    lastEst = view.estimatedTokens;
    const call = { i, prompt: budget?.promptTokens ?? null, requested: Boolean(view.requestCompaction), after: null };
    if (view.requestCompaction) {
      const res = await engine.compact({ ...base, reason: "budget", currentTokenCount: budget.promptTokens });
      assert.equal(res.ok, true);
      if (res.compacted) {
        const again = await engine.assemble({ ...base, messages });
        lastEst = again.estimatedTokens;
        call.after = overhead + again.estimatedTokens;
      }
    }
    calls.push(call);
  }
  return { calls, limit };
}

test("config: agentOverrides are validated and settingsFor applies them per agent", () => {
  const cfg = resolveConfig({
    keepRecentTokens: 8000,
    agentOverrides: {
      "content-creator": { keepRecentTokens: 1500, requestCompactionAt: 0.8, summaryMaxTokens: 2000 },
      bad: { keepRecentTokens: -1, requestCompactionAt: 2, summaryMaxTokens: "x" },
      "": { keepRecentTokens: 10 },
    },
  }, {});
  assert.deepEqual(Object.keys(cfg.agentOverrides), ["content-creator"]);
  assert.deepEqual(settingsFor(cfg, "content-creator"), { keepRecentTokens: 1500, requestCompactionAt: 0.8, summaryMaxTokens: 2000 });
  assert.deepEqual(settingsFor(cfg, "main"), { keepRecentTokens: 8000, requestCompactionAt: 0.9, summaryMaxTokens: 0 });
  assert.deepEqual(resolveConfig({}, {}).agentOverrides, {});
});

for (const reserve of [8192, 4096]) {
  test(`32k window, reserve ${reserve}, 19,261 overhead: one compaction per growth cycle, prompt back under the limit`,
    { skip: !HEAD && "no head file" }, async () => {
      const env = await setup({ agents: ["content-creator"] });
      const { calls, limit } = await drive(env, { window: 32768, reserve, overhead: 19261, turns: 20, sessionId: `sw-${reserve}` });
      const comps = calls.filter((c) => c.after !== null);
      assert.ok(comps.length >= 2, `expected repeated growth cycles, got ${comps.length} compactions`);
      for (const c of comps) assert.ok(c.after <= limit, `call ${c.i}: prompt after compaction ${c.after} > limit ${limit}`);
      for (let k = 1; k < calls.length; k++) {
        assert.ok(!(calls[k].requested && calls[k - 1].after !== null), `compaction requested again right after call ${k - 1}`);
      }
      assert.ok(env.lines.some((l) => /\broom session=sw-\d+ agent=content-creator .* keep=\d+ summary_cap=\d+$/.test(l)));
      assert.ok(!env.lines.some((l) => l.includes("overhead leaves no room")));
    });
}

test("tiny room (about 1k tokens): still under the limit after each compaction, never twice in a row",
  { skip: !HEAD && "no head file" }, async () => {
    const env = await setup({ agents: ["content-creator"] });
    // window 24,576, reserve 2,048: limit 20,275; the 19,261 overhead leaves 1,014 tokens, less than one turn
    const { calls, limit } = await drive(env, { window: 24576, reserve: 2048, overhead: 19261, turns: 12, sessionId: "sw-tiny" });
    const comps = calls.filter((c) => c.after !== null);
    for (const c of comps) assert.ok(c.after <= limit, `call ${c.i}: ${c.after} > ${limit}`);
    for (let k = 1; k < calls.length; k++) assert.ok(!(calls[k].requested && calls[k - 1].after !== null));
    assert.equal(env.lines.filter((l) => /^WARN .*overhead takes most of the window/.test(l)).length, 1);
    assert.ok(!env.lines.some((l) => /overhead leaves no room/.test(l)));
  });

test("overhead above the limit: one warning, then no request until the prompt has grown", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ agents: ["content-creator"] });
  // window 22,528, reserve 2,048: limit 18,432 is below the 19,261 overhead, so no compaction can get under it
  const { calls } = await drive(env, { window: 22528, reserve: 2048, overhead: 19261, turns: 12, sessionId: "sw-full" });
  const requested = calls.filter((c) => c.requested).length;
  assert.ok(requested <= Math.ceil(calls.length / 2), `requested on ${requested} of ${calls.length} calls`);
  for (let k = 1; k < calls.length; k++) assert.ok(!(calls[k].requested && calls[k - 1].after !== null));
  assert.equal(env.lines.filter((l) => /^WARN .*overhead leaves no room/.test(l)).length, 1);
});

test("large rooms keep the configured sizes (main-style window)", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ agents: ["content-creator"] });
  await drive(env, { window: 163840, reserve: 20000, overhead: 19261, turns: 6, sessionId: "sw-big" });
  assert.ok(!env.lines.some((l) => /\broom session=/.test(l)));
});

// The overhead reading pairs the provider count of the last request with the plugin's last estimate. Mid-turn the
// provider count includes that turn's tool results while the estimate is still the turn-start one, so single
// readings run high (e.g. 80-87k against a true ~22k). Sizing must use the robust value.
async function feedReadings(env, { window, reserve, sessionId, readings, sessionKey = "agent:main:main" }) {
  const base = { sessionId, sessionKey };
  const messages = [];
  for (let i = 0; i < 6; i++) messages.push(...turn(i));
  env.setTranscript(messages);
  const first = await env.engine.assemble({ ...base, messages });
  const E = first.estimatedTokens;
  // the same turn-start view is assembled again for each budget event; the provider counts carry the readings
  for (const r of readings) {
    await env.engine.assemble({ ...base, messages, budget: {
      contextWindowTokens: window, reserveTokens: reserve, promptTokens: E + r, source: "provider_context_usage" } });
  }
  return { base, messages, E };
}

test("stale turn-start estimate: inflated mid-turn readings do not size a main-window compaction",
  { skip: !HEAD && "no head file" }, async () => {
    const env = await setup({});
    // turn start reads the true 22k; the rest of the turn adds tool results to the provider count only
    const { base } = await feedReadings(env, { window: 163840, reserve: 20000, sessionId: "stale-1",
      readings: [22000, 41000, 63000, 80135, 84942, 87079] });
    const res = await env.engine.compact({ ...base, reason: "budget", currentTokenCount: 129463, force: true });
    assert.equal(res.compacted, true);
    assert.ok(!env.lines.some((l) => /\broom session=/.test(l)), "a main-sized window must keep the configured sizes");
    assert.ok(!env.lines.some((l) => /overhead leaves no room|overhead takes most/.test(l)));
    const stats = env.lines.find((l) => l.includes("compact-stats"));
    assert.doesNotMatch(stats, /summary_cap=/);
  });

test("large window with scattered overhead readings (7k-87k, limit 129,456): never scaled, no warnings",
  { skip: !HEAD && "no head file" }, async () => {
    const env = await setup({});
    const readings = [46859, 84381, 84693, 65066, 83100, 83509, 74021, 7290, 13401, 87079, 81246, 84295, 84942, 63594, 80135, 10456, 24485];
    const { base } = await feedReadings(env, { window: 163840, reserve: 20000, sessionId: "large-1", readings });
    await env.engine.compact({ ...base, reason: "budget", currentTokenCount: 133181, force: true });
    assert.ok(!env.lines.some((l) => /\broom session=|overhead leaves no room|overhead takes most|overhead reading not used/.test(l)));
  });

test("small window, one inflated reading among turn-start ones: sizing uses the lowest", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ agents: ["content-creator"] });
  const { base } = await feedReadings(env, { window: 32768, reserve: 8192, sessionId: "stale-small",
    sessionKey: "agent:content-creator:main", readings: [19261, 23900, 19300, 26100] });
  await env.engine.compact({ ...base, reason: "budget", currentTokenCount: 30000, force: true });
  const room = env.lines.find((l) => /\broom session=stale-small/.test(l));
  assert.ok(room, "expected a room line");
  assert.match(room, / overhead=19261 history_room=2857 /);
});

test("long single turn: an early accurate reading is kept after many inflated ones", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ agents: ["subagent-worker"] });
  // one long tool loop: first reading ~5.8k, then 20+ mid-turn readings of 14-33k; window 65,536, reserve 16,384
  const readings = [5786, 31223];
  for (let i = 0; i < 24; i++) readings.push(14320 + ((i * 7919) % 19000));
  const { base } = await feedReadings(env, { window: 65536, reserve: 16384, sessionId: "long-turn",
    sessionKey: "agent:subagent-worker:subagent:x", readings });
  await env.engine.compact({ ...base, reason: "budget", currentTokenCount: 44733, force: true });
  const room = env.lines.find((l) => /\broom session=long-turn/.test(l));
  assert.ok(room, "expected a room line");
  assert.match(room, / overhead=5786 /);
});

test("passthrough view: no overhead reading against its rough estimate", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ agents: ["content-creator"] });
  const base = { sessionId: "pass-1", sessionKey: "agent:content-creator:main" };
  const budget = (promptTokens) => ({ contextWindowTokens: 32768, reserveTokens: 8192, promptTokens, source: "provider_context_usage" });
  const messages = [];
  for (let i = 0; i < 12; i++) messages.push(...turn(i));
  env.setTranscript(messages);
  await env.engine.compact({ ...base, reason: "budget", currentTokenCount: 30000, force: true });
  // turn start: the compacted view, with the core estimate
  const v = await env.engine.assemble({ ...base, messages });
  assert.ok(v.estimatedTokens > 0 && v.messages.length < messages.length, "expected a compacted view");
  // next model call: the host sends the view back (passthrough); its provider count pairs with the turn-start estimate
  const more = [...v.messages, ...turn(12)];
  const p = await env.engine.assemble({ ...base, messages: more, budget: budget(v.estimatedTokens + 16500) });
  assert.ok(env.lines.some((l) => /assemble passthrough \(already compacted view\) session=pass-1/.test(l)));
  // the following call: a count paired with the passthrough's rough estimate would read low (12,881)
  await env.engine.assemble({ ...base, messages: [...more, ...turn(13)], budget: budget(p.estimatedTokens + 12881) });
  env.setTranscript([...messages, ...turn(12), ...turn(13)]);
  await env.engine.compact({ ...base, reason: "budget", currentTokenCount: 30000, force: true });
  const room = env.lines.filter((l) => /\broom session=pass-1/.test(l)).pop();
  assert.ok(room, "expected a room line");
  assert.match(room, / overhead=16500 /);
});

test("overflow compaction (not requested by the plugin) is sized and logs the sizing overhead", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ agents: ["content-creator"] });
  const { base, messages } = await feedReadings(env, { window: 32768, reserve: 8192, sessionId: "ovf-1",
    sessionKey: "agent:content-creator:main", readings: [18933, 16190] });
  const longer = [...messages];
  for (let i = 6; i < 12; i++) longer.push(...turn(i));
  env.setTranscript(longer);
  await env.engine.assemble({ ...base, messages: longer });
  const res = await env.engine.compact({ ...base, reason: "overflow", currentTokenCount: 34283, force: true });
  assert.equal(res.compacted, true);
  assert.ok(env.lines.some((l) => /\broom session=ovf-1 .* overhead=16190 history_room=5928 keep=1778 summary_cap=1186$/.test(l)));
  const stats = env.lines.filter((l) => l.includes("compact-stats session=ovf-1")).pop();
  assert.match(stats, / sizing_overhead=16190 prompt_after_est_sizing=\d+$/);
});

test("default: no automatic sizing on a small window; overrides and the host budget log still apply", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ autoSizeSmallWindows: false, agents: ["content-creator"],
    agentOverrides: { "content-creator": { keepRecentTokens: 2000, summaryMaxTokens: 1200 } } });
  const base = { sessionId: "off-1", sessionKey: "agent:content-creator:main" };
  const messages = [];
  for (let i = 0; i < 12; i++) messages.push(...turn(i));
  env.setTranscript(messages);
  const first = await env.engine.assemble({ ...base, messages });
  const budget = { contextWindowTokens: 32768, reserveTokens: 8192, promptTokens: first.estimatedTokens + 21220, source: "provider_context_usage" };
  const second = await env.engine.assemble({ ...base, messages, budget, tokenBudget: 4321 });
  assert.equal(second.requestCompaction, true);
  assert.ok(env.lines.some((l) => /requesting compaction session=off-1 .* host_history_budget=4321$/.test(l)));
  const res = await env.engine.compact({ ...base, reason: "budget", currentTokenCount: budget.promptTokens, force: true });
  assert.equal(res.compacted, true);
  assert.ok(!env.lines.some((l) => /\broom session=|overhead takes most|overhead leaves no room/.test(l)), "no sizing lines or warns");
  const stats = env.lines.filter((l) => l.includes("compact-stats session=off-1")).pop();
  assert.match(stats, / summary_cap=1200 /);
  assert.match(stats, / host_history_budget=4321$/);
  assert.doesNotMatch(stats, /sizing_overhead/);
});

test("a host overflow compaction: the stale pre-compaction count is not a new request", { skip: !HEAD && "no head file" }, async () => {
  const env = await setup({ autoSizeSmallWindows: false, agents: ["content-creator"] });
  const base = { sessionId: "ovf-2", sessionKey: "agent:content-creator:main" };
  const budget = (promptTokens) => ({ contextWindowTokens: 32768, reserveTokens: 8192, promptTokens, source: "provider_context_usage" });
  const messages = [];
  for (let i = 0; i < 12; i++) messages.push(...turn(i));
  env.setTranscript(messages);
  await env.engine.assemble({ ...base, messages });
  const over = await env.engine.assemble({ ...base, messages, budget: budget(35647) });
  assert.equal(over.requestCompaction, true);
  // the host does not act on the request (no tool boundary); the next request overflows and the host compacts
  const res = await env.engine.compact({ ...base, reason: "overflow", currentTokenCount: 35647, force: true });
  assert.equal(res.compacted, true);
  const stale = await env.engine.assemble({ ...base, messages, budget: budget(35647) });
  assert.equal(stale.requestCompaction, undefined, "the same count right after the compaction must not request again");
  const fresh = await env.engine.assemble({ ...base, messages, budget: budget(20532) });
  assert.equal(fresh.requestCompaction, undefined);
  const grown = await env.engine.assemble({ ...base, messages, budget: budget(22500) });
  assert.equal(grown.requestCompaction, true);
});

// One compacted session on a small window, then the host's counts after the compaction.
async function afterCompaction(sessionId, before) {
  const env = await setup({ autoSizeSmallWindows: false, agents: ["small-agent"] });
  const base = { sessionId, sessionKey: "agent:small-agent:main" };
  const messages = [];
  for (let i = 0; i < 12; i++) messages.push(...turn(i));
  env.setTranscript(messages);
  await env.engine.assemble({ ...base, messages });
  const ask = async (promptTokens) => (await env.engine.assemble({ ...base, messages,
    budget: { contextWindowTokens: 32768, reserveTokens: 8192, promptTokens, source: "provider_context_usage" } })).requestCompaction;
  assert.equal(await ask(before), true);
  const res = await env.engine.compact({ ...base, reason: "budget", currentTokenCount: before, force: true });
  assert.equal(res.compacted, true);
  return { env, ask };
}

test("a prompt that stays above its pre-compaction size is asked about again after it has grown", { skip: !HEAD && "no head file" }, async () => {
  const { env, ask } = await afterCompaction("above-1", 22203);
  assert.equal(await ask(22514), undefined, "first count after the compaction");
  assert.equal(await ask(23000), undefined, "grown by less than the step");
  assert.ok(env.lines.some((l) => /overhead leaves no room session=above-1 /.test(l)));
  assert.equal(await ask(23742), true, "grown by the step (1,228) past 22,514");
});

test("a stale first count does not hold up later requests", { skip: !HEAD && "no head file" }, async () => {
  const { env, ask } = await afterCompaction("stale-first", 28160);
  assert.equal(await ask(31500), undefined, "still the old size plus new tool results");
  assert.ok(!env.lines.some((l) => l.includes("overhead leaves no room")), "no warning from a count that may be stale");
  assert.equal(await ask(26423), undefined, "the real size: the wait follows it down");
  assert.equal(await ask(27600), undefined);
  assert.equal(await ask(27651), true, "grown by the step past 26,423");
});

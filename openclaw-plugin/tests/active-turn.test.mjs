// 2.5.0: the running turn is handed to assemble() after the history (info.activeTurnProjection).
import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { isDeepStrictEqual } from "node:util";
import { fileURLToPath } from "node:url";
import { resolveConfig, servesAgentDir } from "../lib/config.js";
import { createLocalClient } from "../lib/local-client.js";
import { createCompact321Engine } from "../lib/engine.js";
import { createRecallToolFactory } from "../lib/recall-tool.js";
import { Compactor } from "../lib/core/compactor.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const HEAD = [
  path.join(here, "..", "heads", "embeddinggemma-2", "head.onnx"),
  path.join(here, "..", "..", "heads", "full-v3.onnx"),
].find((p) => fs.existsSync(p));
const opts = { skip: !HEAD && "no head file" };
const TOOLS = new Set(["recall_turns", "read"]);
const WINDOW = 163840, RESERVE = 20000, LIMIT = 129456, OVERHEAD = 22000;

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

const chars = (m) => (typeof m.content === "string" ? m.content.length : m.content.reduce((n, b) =>
  n + (b.type === "text" ? b.text.length : b.type === "image" ? 1500 * 1.25 : JSON.stringify(b).length), 0));
// dense numbers: 1.25 characters per token for the model, 3.6 for the host's rough rule
const real = (ms) => OVERHEAD + Math.ceil(ms.reduce((n, m) => n + chars(m), 0) / 1.25);
const rough = (ms) => Math.ceil(ms.reduce((n, m) => n + chars(m), 0) / 3.6);
const numbers = (seed, n = 17500) => {
  let out = "", x = seed * 7919 + 13;
  while (out.length < n) { x = (x * 48271) % 2147483647; out += `${x % 100000}\n`; }
  return out.slice(0, n);
};

let clock = 1_700_000_000_000;
let ids = 0;
const user = (text) => ({ role: "user", content: [{ type: "text", text }], timestamp: ++clock, idempotencyKey: `u${++ids}` });
const say = (text) => ({ role: "assistant", content: [{ type: "text", text }], timestamp: ++clock });
const call = (n, id = `call_${++ids}`) => ({ role: "assistant", timestamp: ++clock,
  content: [{ type: "toolCall", id, name: "read", arguments: { path: `numbers-${n}.txt` } }] });
const result = (c, content) => ({ role: "toolResult", toolCallId: c.content[0].id, toolName: "read", isError: false, timestamp: ++clock,
  details: { path: "x" }, content: typeof content === "string" ? [{ type: "text", text: content }] : content });

async function boot(extra = {}) {
  const lines = [];
  const cfg = resolveConfig({ head: HEAD, agents: ["main"], compactInFlight: true, persistState: false, ...extra }, {});
  const logger = { info: (m) => lines.push(m), warn: (m) => lines.push(`WARN ${m}`) };
  const client = createLocalClient({ cfg, createCompactor: (o) => Compactor.create({ ...o, embedder: new StubEmbedder() }), logger });
  client.start();
  await client.waitReady(5000);
  return { cfg, client, lines, logger };
}

// The parts of OpenClaw 2026.12.25's loop that matter here, including its check of the returned turn.
class Host {
  constructor(engine, sessionId, history = []) {
    Object.assign(this, { engine, history, base: { sessionId, sessionKey: "agent:main:t" }, requests: [], compactions: 0, turn: [] });
  }
  get raw() { return [...this.history, ...this.turn]; }
  async begin() {
    const r = await this.engine.assemble({ ...this.base, messages: this.history.slice(), prompt: "p", availableTools: TOOLS });
    this.view = r.messages;
    this.anchor = null;
  }
  async start(text) { this.turn = []; await this.begin(); this.turn = [user(text)]; }
  async request() {
    const last = this.turn.findLastIndex((m) => m.role === "assistant");
    const usage = last >= 0 ? this.turn[last].usageTokens : undefined;
    const budget = { contextWindowTokens: WINDOW, reserveTokens: RESERVE, compactionDeclined: false, ...(usage
      ? { source: "provider_context_usage", measuredTokens: usage, promptTokens: usage + rough(this.turn.slice(last + 1)) }
      : { source: "transcript_estimate", promptTokens: OVERHEAD + rough([...this.view, ...this.turn]) }) };
    const r = await this.engine.assemble({ ...this.base, messages: [...this.view, ...structuredClone(this.turn)], prompt: "p", availableTools: TOOLS, budget });
    const got = r.messages.slice(r.messages.length - this.turn.length);
    got.forEach((m, i) => {
      const { content: a, details: _a, ...restA } = m;
      const { content: b, details: _b, ...restB } = this.turn[i];
      assert.ok(isDeepStrictEqual(restA, restB), "message changed beyond its content");
      if (m.role === "toolResult") assert.ok(Array.isArray(a)); else assert.ok(isDeepStrictEqual(a, b));
    });
    if (r.requestCompaction) {
      this.compactions += 1;
      await this.engine.compact({ ...this.base, agentId: "main", force: true, reason: "budget" });
      await this.begin();
      return this.request();
    }
    const tokens = real(r.messages);
    assert.ok(tokens <= WINDOW, `prompt is too long: ${tokens} > ${WINDOW}`);
    this.requests.push({ tokens, messages: structuredClone(r.messages) });
    return r;
  }
  // the model answers with a tool call, the tool returns `content`
  async step(content, n = ++ids) {
    await this.request();
    const c = call(n);
    c.usageTokens = this.requests.at(-1).tokens + 40;
    this.turn.push(c);
    if (content !== null) this.turn.push(result(c, content));
  }
  async finish() {
    await this.request();
    this.turn.push(say("done"));
    await this.engine.commitTurn({ ...this.base, advancementKey: `k${++ids}`, messages: structuredClone(this.turn) });
    this.history = this.raw;
    this.turn = [];
  }
}

const samePrefix = (a, b) => a.every((m, i) => isDeepStrictEqual(m, b[i]));
const shortened = (ms) => ms.filter((m) => m.role === "toolResult" && m.content.some((b) => b.text?.includes("Shortened by 3-2-1-compact")));

test("declares activeTurnProjection; agents that are not served are told apart by their folder", async () => {
  const { cfg, client, logger } = await boot();
  assert.equal(createCompact321Engine({ cfg, client, logger }).info.activeTurnProjection, "tool-results");
  assert.equal(servesAgentDir(cfg, "/x/.openclaw/agents/main/agent"), true);
  assert.equal(servesAgentDir(cfg, "/x/.openclaw/agents/media-ops/agent"), false);
  assert.equal(servesAgentDir(cfg, undefined), true);
  assert.equal(servesAgentDir({ agents: null }, "/x/agents/other/agent"), true);
});

test("first turn of a new chat: shrinks at the limit, goes on, and passes the limit a second time", opts, async () => {
  const { cfg, client, lines, logger } = await boot();
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => host.raw });
  const host = new Host(engine, "first");
  await host.start("read the number files one by one");
  for (let i = 0; i < 20; i++) await host.step(numbers(i));
  await host.finish();
  const sizes = host.requests.map((r) => r.tokens);
  const drops = sizes.filter((t, i) => i && t < sizes[i - 1]);
  assert.ok(drops.length >= 2, sizes.join(" "));
  assert.ok(Math.max(...sizes) < LIMIT + 1000, sizes.join(" "));
  assert.ok(Math.max(...drops) < 0.75 * LIMIT, sizes.join(" "));
  assert.equal(host.compactions, 0); // no notes run, no restart
  assert.equal(lines.filter((l) => l.includes("active-turn shortened")).length, drops.length);
  assert.ok(!lines.some((l) => /WARN|rolled_back/.test(l)), lines.join("\n"));
  for (const l of lines) assert.doesNotMatch(l, /numbers-|\d{5}\\n/);
  // the newest results stay complete
  assert.equal(shortened(host.requests.at(-1).messages.slice(-3)).length, 0);
});

test("stable bytes: between two rounds every request only appends; a round never touches a short result again", opts, async () => {
  const { cfg, client, logger } = await boot();
  const host = new Host(createCompact321Engine({ cfg, client, logger }), "stable");
  await host.start("go");
  for (let i = 0; i < 20; i++) await host.step(numbers(i));
  let rounds = 0;
  for (let i = 1; i < host.requests.length; i++) {
    const a = host.requests[i - 1].messages, b = host.requests[i].messages;
    if (samePrefix(a, b)) continue;
    rounds += 1;
    for (const m of shortened(a)) assert.deepEqual(b.find((x) => x.toolCallId === m.toolCallId), m);
    // oldest first: no complete result before a short one
    const res = b.filter((m) => m.role === "toolResult");
    const n = shortened(b).length;
    assert.equal(shortened(res.slice(0, n)).length, n);
  }
  assert.ok(rounds >= 2 && rounds <= 4, `rounds=${rounds}`);
});

test("next turn: the shortened results stay short, so the prompt stays a pure extension", opts, async () => {
  const { cfg, client, logger } = await boot();
  const host = new Host(createCompact321Engine({ cfg, client, logger }), "next");
  await host.start("go");
  for (let i = 0; i < 10; i++) await host.step(numbers(i));
  await host.finish();
  const before = host.requests.at(-1).messages;
  assert.ok(shortened(before).length > 0);
  await host.start("thanks");
  await host.request();
  assert.ok(samePrefix(before, host.requests.at(-1).messages));
});

test("long turn after older history: the history is compacted first, its cut stays outside the turn", opts, async () => {
  const { cfg, client, lines, logger } = await boot();
  const history = [];
  for (let i = 0; i < 40; i++) {
    const c = call(`h${i}`);
    history.push(user(`Step ${i}: look at part ${i}`), c, result(c, numbers(100 + i, 2500)), say(`Part ${i} is fine.`));
  }
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => host.raw });
  const host = new Host(engine, "older", history);
  await host.start("now read the number files");
  for (let i = 0; i < 20; i++) await host.step(numbers(i));
  await host.finish();
  assert.equal(host.compactions, 1);
  const c = lines.find((l) => /POST \/compact 200 .*compacted=true/.test(l));
  const [, cut, of] = /boundary=(\d+)\/(\d+)/.exec(c);
  assert.equal(Number(of), history.length); // history only, nothing in flight
  assert.ok(Number(cut) <= history.length);
  assert.ok(lines.some((l) => l.includes("active-turn shortened")));
  assert.ok(!lines.some((l) => /assemble-mismatch|rolled_back/.test(l)), lines.join("\n"));
  // the compaction still holds on the next turn
  await host.start("and now?");
  await host.request();
  assert.match(host.requests.at(-1).messages[0].content[0].text, /^\[Session compacted by 3-2-1-compact/);
});

test("recall_turns returns the full text of a result shortened in the running turn", opts, async () => {
  const { cfg, client, logger } = await boot();
  const engine = createCompact321Engine({ cfg, client, logger });
  const host = new Host(engine, "recall", [user("hello"), say("hi")]);
  await host.start("go");
  for (let i = 0; i < 9; i++) await host.step(numbers(i));
  const hit = shortened(host.requests.at(-1).messages)[0];
  assert.ok(hit);
  const id = Number(/recall_turns ids=\[(\d+)\]/.exec(hit.content[0].text)[1]);
  await new Promise((r) => setTimeout(r, 100));
  const tool = createRecallToolFactory({ cfg, client, logger, getSessionMessages: async (s) => engine.getCachedMessages(s) })({ sessionId: "recall" });
  const full = host.turn.find((m) => m.toolCallId === hit.toolCallId).content[0].text;
  const got = (await tool.execute("x", { ids: [id] })).content[0].text;
  assert.ok(got.includes(full.slice(8000, 8400)), got.slice(0, 200));
  // also after a compaction of the history, which shows the core the history alone
  await engine.compact({ ...host.base, force: true, reason: "budget" });
  await host.begin();
  await host.request();
  await new Promise((r) => setTimeout(r, 100));
  assert.ok((await tool.execute("x", { ids: [id] })).content[0].text.includes(full.slice(8000, 8400)));
});

test("pictures in tool results: counted at a fixed size, replaced by a note, the newest one kept", opts, async () => {
  const { cfg, client, logger } = await boot();
  const host = new Host(createCompact321Engine({ cfg, client, logger }), "pics");
  const pic = (i) => [{ type: "text", text: `screen ${i}` }, { type: "image", mimeType: "image/png", data: "A".repeat(400_000) }];
  await host.start("watch");
  for (let i = 0; i < 12; i++) await host.step(pic(i));
  // 4.8 MB of base64 is not a reason to shorten
  assert.equal(shortened(host.requests.at(-1).messages).length, 0);
  for (let i = 12; i < 75; i++) await host.step(pic(i));
  await host.request();
  const last = host.requests.at(-1).messages;
  const short = shortened(last);
  assert.ok(short.length > 0);
  assert.match(short[0].content[0].text, /1 picture left out here.*Pictures cannot be recalled/);
  assert.ok(short.every((m) => m.content.length === 1 && m.content[0].type === "text"));
  assert.equal(last.at(-1).content[1].type, "image");
});

test("a tool call without a result, and a message sent into the running turn", opts, async () => {
  const { cfg, client, lines, logger } = await boot();
  const host = new Host(createCompact321Engine({ cfg, client, logger }), "gap");
  await host.start("go");
  await host.step(null);
  for (let i = 0; i < 5; i++) await host.step(numbers(i));
  host.turn.push(user("a question in between"));
  for (let i = 5; i < 10; i++) await host.step(numbers(i));
  await host.request();
  assert.ok(lines.some((l) => l.includes("active-turn shortened")));
  // results from before the message in between belong to the running turn too
  assert.equal(shortened(host.requests.at(-1).messages)[0].toolCallId, host.turn.find((m) => m.role === "toolResult").toolCallId);
});

test("refused request: compact() shortens on the retry although the host's own estimate is low", opts, async () => {
  const { cfg, client, logger } = await boot({ requestCompactionAt: 0 });
  const engine = createCompact321Engine({ cfg, client, logger });
  const host = new Host(engine, "refused");
  await host.start("go");
  for (let i = 0; i < 8; i++) await host.step(numbers(i, 15000));
  const res = await engine.compact({ ...host.base, force: true, reason: "overflow", currentTokenCount: 170000 });
  assert.equal(res.compacted, true);
  await host.begin();
  for (const m of host.turn) delete m.usageTokens;
  await host.request();
  assert.ok(host.requests.at(-1).tokens < 0.75 * LIMIT, String(host.requests.at(-1).tokens));
});

test("nothing to shorten: compact() says so instead of reporting success", opts, async () => {
  const { cfg, client, logger } = await boot();
  const engine = createCompact321Engine({ cfg, client, logger, readFullTranscript: async () => host.raw });
  const host = new Host(engine, "none");
  await host.start("go");
  await host.step("ok");
  await host.request();
  const res = await engine.compact({ ...host.base, force: true, reason: "overflow", currentTokenCount: 170000 });
  assert.equal(res.compacted, false);
});

test("a chat below the limit gets every message back unchanged, and the notes run gets short results too", opts, async () => {
  const { cfg, client, lines, logger } = await boot();
  const engine = createCompact321Engine({ cfg, client, logger });
  const small = new Host(engine, "small", [user("hello"), say("hi")]);
  await small.start("go");
  for (let i = 0; i < 4; i++) await small.step(numbers(i));
  const r = await small.request();
  assert.deepEqual(r.messages, small.raw);
  assert.equal(r.requestCompaction, undefined);
  assert.ok(!lines.some((l) => l.includes("active-turn")));

  const big = new Host(engine, "big");
  await big.start("go");
  for (let i = 0; i < 9; i++) await big.step(numbers(i));
  const n = shortened(big.requests.at(-1).messages).length;
  const flush = { sessionId: "internal-session-effects-1", sessionKey: "agent:main:internal-session-effects:1", prompt: "notes" };
  const f = await engine.assemble({ ...flush, messages: structuredClone(big.raw) });
  assert.ok(n > 0);
  assert.equal(shortened(f.messages).length, n);
});

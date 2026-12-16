import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { resolveConfig, extractAgentId, isInternalSystemSession } from "../lib/config.js";
import { createSidecarClient } from "../lib/client.js";
import { createCompact321Engine, normalizeFreshMessagesForAssemble } from "../lib/engine.js";
import { createRecallToolFactory } from "../lib/recall-tool.js";
import {
  isExcludedTranscriptArtifact,
  projectActiveContextMessages,
  readActiveTranscriptWith,
  readVisibleTranscriptWith,
} from "../lib/transcript.js";

const DUMMY_TOKEN = "test-bearer-token-do-not-use";

function makeSyntheticSession() {
  return [
    { role: "user", content: [{ type: "text", text: "Check the build status and fix foo.js" }], timestamp: 1000 },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "Need to inspect foo.js first." },
        { type: "toolCall", id: "call_1", name: "read", arguments: { path: "src/foo.js" } },
      ],
      timestamp: 1001,
    },
    {
      role: "toolResult",
      toolCallId: "call_1",
      toolName: "read",
      content: [{ type: "text", text: "export const x = 1;" }],
      isError: false,
      timestamp: 1002,
    },
    {
      role: "assistant",
      content: [{ type: "text", text: "Read src/foo.js; updating value to 2." }],
      timestamp: 1003,
    },
    { role: "user", content: [{ type: "text", text: "Now run the tests." }], timestamp: 1004 },
    {
      role: "assistant",
      content: [{ type: "toolCall", id: "call_2", name: "exec", arguments: { command: "npm test" } }],
      timestamp: 1005,
    },
    {
      role: "toolResult",
      toolCallId: "call_2",
      toolName: "exec",
      content: [{ type: "text", text: "PASS 4/4 tests" }],
      isError: false,
      timestamp: 1006,
    },
  ];
}

function createMockSidecar() {
  const state = {
    requests: [],
    compactions: new Map(),
    failNext: null,
    seedRejectNext: false,
    embedCount: 0,
  };

  const server = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const body = raw ? JSON.parse(raw) : null;
      state.requests.push({
        method: req.method,
        url: req.url,
        auth: req.headers.authorization ?? null,
        body,
      });

      const send = (code, obj) => {
        res.writeHead(code, { "Content-Type": "application/json" });
        res.end(JSON.stringify(obj));
      };

      if (req.method === "GET" && req.url === "/health") {
        return send(200, { status: "ok" });
      }

      if (req.headers.authorization !== `Bearer ${DUMMY_TOKEN}`) {
        return send(401, { error: "unauthorized" });
      }

      if (state.failNext) {
        const mode = state.failNext;
        state.failNext = null;
        if (mode === "500") return send(500, { error: "simulated sidecar error" });
        if (mode === "hang") return;
      }

      if (req.method === "POST" && req.url === "/embed-turn") {
        state.embedCount += 1;
        return send(200, { turns: body.messages.length, newly_embedded: 1 });
      }

      if (req.method === "POST" && req.url === "/compact") {
        if (body.messages.length < 4 && !body.force) {
          return send(200, { boundary: 0, summary: null, estimated_tokens: 50, stats: {} });
        }
        const boundary = Math.min(4, Math.max(1, body.messages.length - 1));
        const summary = "[3-2-1-compact summary: T0-T1 inspected src/foo.js and planned edit]";
        const prefixJson = JSON.stringify(body.messages.slice(0, boundary));
        state.compactions.set(body.session, { boundary, summary, estimated_tokens: 120, prefixJson });
        return send(200, {
          boundary,
          summary,
          estimated_tokens: 120,
          stats: { dropped_turns: 2, kept_turns: 1 },
        });
      }

      if (req.method === "POST" && req.url === "/assemble") {
        const stored = state.compactions.get(body.session);
        if (
          !stored ||
          !Array.isArray(body.messages) ||
          body.messages.length < stored.boundary ||
          JSON.stringify(body.messages.slice(0, stored.boundary)) !== stored.prefixJson
        ) {
          if (stored) {
            state.compactions.delete(body.session);
          }
          return send(200, { compacted: false, estimated_tokens: 400 });
        }
        return send(200, {
          compacted: true,
          boundary: stored.boundary,
          summary: stored.summary,
          estimated_tokens: stored.estimated_tokens,
        });
      }

      if (req.method === "POST" && req.url === "/seed") {
        if (state.seedRejectNext) {
          state.seedRejectNext = false;
          return send(200, { seeded: false, cut: null });
        }
        const prefixJson = JSON.stringify(body.messages.slice(0, body.boundary));
        state.compactions.set(body.session, {
          boundary: body.boundary,
          summary: body.summary,
          estimated_tokens: 120,
          prefixJson,
        });
        return send(200, { seeded: true, cut: 2 });
      }

      if (req.method === "POST" && req.url === "/recall") {
        if (body.session === "sess-cold" && !Array.isArray(body.messages)) {
          return send(200, { turns: [] });
        }
        if (Array.isArray(body.ids)) {
          return send(200, {
            turns: body.ids.map((id) => ({
              id,
              score: 1.0,
              label: "edit",
              text: `Verbatim content for turn ${id}`,
            })),
          });
        }
        if (body.query === "huge") {
          return send(200, {
            turns: [{ id: 1, score: 0.99, label: "finding", text: "A".repeat(20000) }],
          });
        }
        return send(200, {
          turns: [
            { id: 1, score: 0.912, label: "finding", text: "Read src/foo.js -> export const x = 1;" },
          ],
        });
      }

      return send(404, { error: "not found" });
    });
  });

  return { server, state };
}

let mock;
let baseUrl;

before(async () => {
  mock = createMockSidecar();
  await new Promise((resolve) => mock.server.listen(0, "127.0.0.1", resolve));
  const addr = mock.server.address();
  baseUrl = `http://127.0.0.1:${addr.port}`;
});

after(async () => {
  await new Promise((resolve) => mock.server.close(resolve));
});

test("config resolves env token and agent extraction", () => {
  const cfg = resolveConfig(
    { sidecarUrl: "http://127.0.0.1:10090/", agents: ["test-agent"] },
    { COMPACT_321_TOKEN: DUMMY_TOKEN },
  );
  assert.equal(cfg.sidecarUrl, "http://127.0.0.1:10090");
  assert.equal(cfg.token, DUMMY_TOKEN);
  assert.equal(cfg.agents.has("test-agent"), true);
  assert.equal(extractAgentId("agent:main:dashboard:123"), "main");
  assert.equal(extractAgentId("agent:main:main", "explicit"), "explicit");
});

test("client GET /health needs no token; POST endpoints enforce Bearer auth", async () => {
  const noAuthClient = createSidecarClient({ baseUrl, token: "" });
  const health = await noAuthClient.health();
  assert.equal(health.status, "ok");

  await assert.rejects(
    () => noAuthClient.assemble({ session: "s1", messages: [] }),
    /401.*unauthorized/,
  );
});

test("engine declares OpenClaw 2026.12.3 transcriptSemantics and commitTurn contract", () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const engine = createCompact321Engine({ cfg, client });

  assert.equal(engine.info.ownsCompaction, true);
  assert.equal(engine.info.transcriptSemantics?.currentTurnFence, "before-current-turn-entry-v1");
  assert.equal(engine.info.transcriptSemantics?.turnAdvancementIdempotency, "atomic-idempotent-v1");
  assert.equal(typeof engine.commitTurn, "function");
});

test("full lifecycle: assemble -> compact -> assemble -> commitTurn (idempotent) & afterTurn (no-op)", async () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const messages = makeSyntheticSession();
  const newReply = { role: "assistant", content: [{ type: "text", text: "All tests pass." }], timestamp: 1007 };
  let persisted = [...messages];
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => persisted,
  });

  // 1. Before compaction: assemble returns full messages unchanged, no systemPromptAddition
  const pre = await engine.assemble({
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    messages,
    availableTools: new Set(["recall_turns"]),
  });
  assert.equal(pre.messages.length, messages.length);
  assert.equal(pre.systemPromptAddition, undefined);

  // 2. Compact via sidecar (with force: true forwarded)
  const comp = await engine.compact({
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    currentTokenCount: 12000,
    force: true,
  });
  assert.equal(comp.ok, true);
  assert.equal(comp.compacted, true);
  assert.equal(comp.result.tokensBefore, 12000);
  assert.equal(comp.result.tokensAfter, 120);
  assert.match(comp.result.summary, /3-2-1-compact summary/);
  const lastCompact = mock.state.requests.filter((r) => r.url === "/compact").pop();
  assert.equal(lastCompact.body.force, true);

  // 3. Assemble after compaction: summary prepended, boundary preserved (toolCall + toolResult paired!)
  const post = await engine.assemble({
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    messages,
    availableTools: new Set(["recall_turns"]),
  });
  assert.equal(post.messages.length, 1 + (messages.length - 4));
  assert.equal(post.messages[0].role, "user");
  assert.match(post.messages[0].content[0].text, /3-2-1-compact summary/);
  assert.equal(post.messages[2].content[0].id, "call_2");
  assert.equal(post.messages[3].toolCallId, "call_2");
  assert.match(post.systemPromptAddition, /recall_turns/);

  // Without recall_turns in availableTools, systemPromptAddition is omitted
  const postNoTool = await engine.assemble({
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    messages,
    availableTools: new Set(["read"]),
  });
  assert.equal(postNoTool.systemPromptAddition, undefined);

  // 4. afterTurn must be a no-op (never sends post-assembly messages to /embed-turn)
  const reqCountBeforeAfterTurn = mock.state.requests.length;
  await engine.afterTurn({
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    messages: [...post.messages, newReply],
    prePromptMessageCount: post.messages.length,
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(mock.state.requests.length, reqCountBeforeAfterTurn);

  // 5. commitTurn embeds from real transcript & is idempotent on advancementKey
  persisted = [...messages, newReply];
  const embedsBefore = mock.state.embedCount;
  const c1 = await engine.commitTurn({
    advancementKey: "adv-key-1",
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    messages: [newReply],
  });
  assert.equal(c1.status, "committed");
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(mock.state.embedCount, embedsBefore + 1);
  const lastEmbed = mock.state.requests.filter((r) => r.url === "/embed-turn").pop();
  assert.equal(lastEmbed.body.messages.length, messages.length + 1);
  assert.equal(lastEmbed.body.messages[0].content[0].text, "Check the build status and fix foo.js");
  assert.equal(lastEmbed.body.messages.at(-1).content[0].text, "All tests pass.");

  const c2 = await engine.commitTurn({
    advancementKey: "adv-key-1",
    sessionId: "sess-1",
    sessionKey: "agent:main:main",
    messages: [newReply],
  });
  assert.equal(c2.status, "duplicate");
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(mock.state.embedCount, embedsBefore + 1);
});

test("readVisibleTranscriptWith pages entries/cursor, handles reset, and expands maxBytes", async () => {
  const m1 = { role: "user", content: [{ type: "text", text: "m1" }] };
  const m2 = { role: "assistant", content: [{ type: "text", text: "m2" }] };
  const m3 = { role: "user", content: [{ type: "text", text: "m3" }] };

  const calls = [];
  const mockReadDelta = async (args) => {
    calls.push(args);
    if (calls.length === 1) {
      return { kind: "reset", cursor: "cur-reset", reason: "generation_mismatch" };
    }
    if (calls.length === 2) {
      return { kind: "page", cursor: "cur-1", entries: [{ entryId: "e1", message: m1 }], hasMore: true };
    }
    if (calls.length === 3) {
      return { kind: "page", cursor: "cur-1", entries: [], hasMore: true, requiredBytes: 3 * 1024 * 1024 };
    }
    return {
      kind: "page",
      cursor: "cur-2",
      entries: [{ entryId: "e2", message: m2 }, { entryId: "e3", message: m3 }],
      hasMore: false,
    };
  };

  const result = await readVisibleTranscriptWith(mockReadDelta, {
    sessionId: "sess-delta",
    sessionKey: "agent:main:main",
    agentId: "main",
  });
  assert.deepEqual(result, [m1, m2, m3]);
  assert.equal(calls[1].cursor, "cur-reset");
  assert.ok(calls[3].maxBytes > 3 * 1024 * 1024);
});

test("compact handles too-little-history (boundary: 0, summary: null)", async () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const engine = createCompact321Engine({ cfg, client });
  const shortMsgs = makeSyntheticSession().slice(0, 2);

  await engine.assemble({ sessionId: "sess-short", sessionKey: "agent:main:main", messages: shortMsgs });
  const comp = await engine.compact({ sessionId: "sess-short", sessionKey: "agent:main:main" });
  assert.equal(comp.ok, true);
  assert.equal(comp.compacted, false);
});

test("sidecar failure: assemble passes through unchanged; compact falls back to runtime compaction", async () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, fallbackToRuntimeCompaction: true });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  let delegated = false;
  const engine = createCompact321Engine({
    cfg,
    client,
    delegateCompaction: async () => {
      delegated = true;
      return { ok: true, compacted: true, result: { summary: "builtin fallback", tokensBefore: 500, tokensAfter: 200 } };
    },
  });
  const messages = makeSyntheticSession();

  mock.state.failNext = "500";
  const assembled = await engine.assemble({ sessionId: "sess-fail", sessionKey: "agent:main:main", messages });
  assert.equal(assembled.messages.length, messages.length);

  mock.state.failNext = "500";
  const comp = await engine.compact({ sessionId: "sess-fail", sessionKey: "agent:main:main" });
  assert.equal(delegated, true);
  assert.equal(comp.ok, true);
  assert.equal(comp.result.summary, "builtin fallback");
});

test("per-agent allowlist: unlisted agents pass through assemble and delegate compact", async () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, agents: ["test-agent"] });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  let delegatedFor = null;
  const engine = createCompact321Engine({
    cfg,
    client,
    delegateCompaction: async (p) => {
      delegatedFor = p.sessionKey;
      return { ok: true, compacted: false };
    },
  });
  const messages = makeSyntheticSession();
  const reqCountBefore = mock.state.requests.length;

  const res = await engine.assemble({ sessionId: "sess-other", sessionKey: "agent:main:main", messages });
  assert.equal(res.messages.length, messages.length);
  assert.equal(mock.state.requests.length, reqCountBefore);

  await engine.compact({ sessionId: "sess-other", sessionKey: "agent:main:main" });
  assert.equal(delegatedFor, "agent:main:main");
});

test("recall_turns tool supports query, ids, cold re-ingest retry, validation, and 12,000-char cap", async () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, maxRecallChars: 12000 });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const tool = createRecallToolFactory({ cfg, client })({ sessionId: "sess-1" });

  const empty = await tool.execute("tc1", {});
  assert.match(empty.content[0].text, /Error: provide either/);

  const byQuery = await tool.execute("tc2", { query: "foo.js", k: 3 });
  assert.match(byQuery.content[0].text, /\[T1 \| finding score=0\.912\]/);
  assert.match(byQuery.content[0].text, /src\/foo\.js/);

  const byIds = await tool.execute("tc3", { ids: [7, 12] });
  assert.match(byIds.content[0].text, /\[T7 \| edit/);
  assert.match(byIds.content[0].text, /\[T12 \| edit/);

  const huge = await tool.execute("tc4", { query: "huge" });
  assert.ok(huge.content[0].text.length <= 12000);
  assert.match(huge.content[0].text, /truncated at 12000 chars/);

  // Cold sidecar returns [] on first /recall -> tool retries with messages
  const coldTool = createRecallToolFactory({
    cfg,
    client,
    getSessionMessages: async () => makeSyntheticSession(),
  })({ sessionId: "sess-cold" });
  const coldRes = await coldTool.execute("tc5", { query: "foo.js" });
  assert.match(coldRes.content[0].text, /\[T1 \| finding/);
  const lastRecall = mock.state.requests.filter((r) => r.url === "/recall").pop();
  assert.ok(Array.isArray(lastRecall.body.messages));
});

test("assemble filters custom/excluded entries for sidecar prefix match and maps boundary via indexMap", async () => {
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({ agents: ["main"] });
  const standard = makeSyntheticSession();
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => standard,
  });

  const comp = await engine.compact({
    sessionId: "sess-custom-interleaved",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp.compacted, true);

  const customBeforeBoundary = {
    role: "custom",
    customType: "openclaw.runtime-context",
    content: [{ type: "text", text: "runtime context injected in buildSessionContext" }],
  };
  const excludedUser = {
    role: "user",
    excludeFromContext: true,
    content: [{ type: "text", text: "excluded prompt" }],
  };
  const customInTail = {
    role: "custom",
    customType: "openclaw.system-update",
    content: [{ type: "text", text: "trailing runtime update" }],
  };

  // Standard indices: 0..3 compacted (boundary=4), 4..6 kept verbatim.
  // Interleave custom/excluded entries both before boundary (at 1, 4) and in tail (after 4, trailing).
  const assembleInput = [
    standard[0],
    customBeforeBoundary,
    standard[1],
    standard[2],
    excludedUser,
    standard[3],
    customBeforeBoundary,
    standard[4], // indexMap[4] -> origBoundary
    standard[5],
    customInTail,
    standard[6],
    customInTail,
  ];

  const post = await engine.assemble({
    sessionId: "sess-custom-interleaved",
    sessionKey: "agent:main:main",
    messages: assembleInput,
    availableTools: new Set(["recall_turns"]),
  });

  const lastAssemble = mock.state.requests.filter((r) => r.url === "/assemble").pop();
  assert.equal(lastAssemble.body.messages.length, standard.length);
  assert.equal(post.messages.length, 1 + 5); // summary + [standard[4], standard[5], customInTail, standard[6], customInTail]
  assert.equal(post.messages[0].role, "user");
  assert.match(post.messages[0].content[0].text, /3-2-1-compact summary/);
  assert.equal(post.messages[1].content[0].text, "Now run the tests.");
  assert.equal(post.messages[3].customType, "openclaw.system-update");
  assert.equal(post.messages[5].customType, "openclaw.system-update");
});

test("assemble skips POST /assemble on already-assembled mid-turn views and preserves sidecar compaction", async () => {
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({ agents: ["main"] });
  const standard = makeSyntheticSession();
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => standard,
  });

  const comp = await engine.compact({
    sessionId: "sess-midturn-guard",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp.compacted, true);

  const post1 = await engine.assemble({
    sessionId: "sess-midturn-guard",
    sessionKey: "agent:main:main",
    messages: standard,
    availableTools: new Set(["recall_turns"]),
  });
  assert.match(post1.messages[0].content[0].text, /3-2-1-compact summary/);

  const assembleCallsAfterFirst = mock.state.requests.filter((r) => r.url === "/assemble").length;

  // Simulate installContextEngineLoopHook mid-turn pass with post1.messages, then with appended tool call + result
  const midTurn1 = await engine.assemble({
    sessionId: "sess-midturn-guard",
    sessionKey: "agent:main:main",
    messages: post1.messages,
  });
  assert.deepEqual(midTurn1.messages, post1.messages);

  const midTurnWithTools = [
    ...post1.messages,
    { role: "assistant", content: [{ type: "toolCall", id: "c9", name: "recall_turns", arguments: { ids: [0] } }] },
    { role: "toolResult", toolCallId: "c9", toolName: "recall_turns", content: [{ type: "text", text: "turn 0" }] },
  ];
  const midTurn2 = await engine.assemble({
    sessionId: "sess-midturn-guard",
    sessionKey: "agent:main:main",
    messages: midTurnWithTools,
  });
  assert.deepEqual(midTurn2.messages, midTurnWithTools);
  assert.equal(
    mock.state.requests.filter((r) => r.url === "/assemble").length,
    assembleCallsAfterFirst,
  );

  // Next user turn passes the real full transcript + new messages -> sidecar still has compaction state!
  const extraUser = { role: "user", content: [{ type: "text", text: "Follow-up question." }] };
  const extraAssistant = { role: "assistant", content: [{ type: "text", text: "Follow-up answer." }] };
  const nextTurn = await engine.assemble({
    sessionId: "sess-midturn-guard",
    sessionKey: "agent:main:main",
    messages: [...standard, extraUser, extraAssistant],
    availableTools: new Set(["recall_turns"]),
  });
  assert.equal(
    mock.state.requests.filter((r) => r.url === "/assemble").length,
    assembleCallsAfterFirst + 1,
  );
  assert.match(nextTurn.messages[0].content[0].text, /3-2-1-compact summary/);
  assert.equal(nextTurn.messages.at(-2).content[0].text, "Follow-up question.");
  assert.equal(nextTurn.messages.at(-1).content[0].text, "Follow-up answer.");
});

test("projectActiveContextMessages & readActiveTranscriptWith match buildSessionContext across prior built-in compaction and reset", async () => {
  const preMsg = { role: "user", content: [{ type: "text", text: "Ancient pre-compaction message" }] };
  const kept1 = { role: "user", content: [{ type: "text", text: "First kept user message" }] };
  const kept2 = { role: "assistant", content: [{ type: "text", text: "First kept assistant reply" }] };
  const post1 = { role: "user", content: [{ type: "text", text: "Post-compaction user message" }] };
  const post2 = { role: "assistant", content: [{ type: "text", text: "Post-compaction assistant reply" }] };

  const events = [
    { id: "e0", parentId: null, type: "session" },
    { id: "e1", parentId: "e0", type: "message", message: preMsg },
    { id: "e2", parentId: "e1", type: "message", message: kept1 },
    { id: "e3", parentId: "e2", type: "message", message: kept2 },
    { id: "e4", parentId: "e3", type: "custom_message", customType: "openclaw.runtime-context", content: "ctx" },
    {
      id: "e5",
      parentId: "e4",
      type: "compaction",
      firstKeptEntryId: "e2",
      summary: "Earlier built-in OpenClaw summary",
      tokensBefore: 50000,
      timestamp: 2000,
    },
    { id: "e6", parentId: "e5", type: "message", message: post1 },
    { id: "e7", parentId: "e6", type: "message", message: post2 },
  ];

  const projected = await readActiveTranscriptWith(async () => events, {
    sessionId: "sess-prior-compaction",
    sessionKey: "agent:main:main",
  });
  assert.equal(projected.length, 5);
  assert.equal(projected[0].role, "compactionSummary");
  assert.equal(projected[0].summary, "Earlier built-in OpenClaw summary");
  assert.deepEqual(projected.slice(1), [kept1, kept2, post1, post2]);

  // Verify compact() and assemble() align on the exact same [compactionSummary, kept1..post2] prefix
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({ agents: ["main"] });
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: (p) => readActiveTranscriptWith(async () => events, p),
  });

  const comp = await engine.compact({
    sessionId: "sess-prior-compaction",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp.compacted, true);

  // OpenClaw buildSessionContext passes compactionSummary + kept/post messages + interleaved custom
  const assembleInput = [
    projected[0],
    kept1,
    { role: "custom", customType: "openclaw.runtime-context", content: "ignored" },
    kept2,
    post1,
    post2,
  ];
  const post = await engine.assemble({
    sessionId: "sess-prior-compaction",
    sessionKey: "agent:main:main",
    messages: assembleInput,
  });
  assert.match(post.messages[0].content[0].text, /3-2-1-compact summary/);
  const lastAssemble = mock.state.requests.filter((r) => r.url === "/assemble").pop();
  assert.equal(lastAssemble.body.messages[0].role, "compactionSummary");
  assert.equal(lastAssemble.body.messages.length, 5);

  // Reset boundary drops everything prior to reset
  const afterReset = projectActiveContextMessages([
    ...events,
    { id: "e8", parentId: "e7", type: "reset" },
    { id: "e9", parentId: "e8", type: "message", message: { role: "user", content: [{ type: "text", text: "Fresh after reset" }] } },
  ]);
  assert.equal(afterReset.length, 1);
  assert.equal(afterReset[0].content[0].text, "Fresh after reset");
});

test("assemble fires background POST /embed-turn on non-passthrough calls and skips on passthrough", async () => {
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({ agents: ["main"] });
  const standard = makeSyntheticSession();
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => standard,
  });

  const embedsBefore = mock.state.embedCount;
  await engine.assemble({
    sessionId: "sess-assemble-embed",
    sessionKey: "agent:main:main",
    messages: standard,
  });
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(mock.state.embedCount, embedsBefore + 1);

  // Repeating with identical length does not spam /embed-turn
  await engine.assemble({
    sessionId: "sess-assemble-embed",
    sessionKey: "agent:main:main",
    messages: standard,
  });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(mock.state.embedCount, embedsBefore + 1);

  // New turn grows length -> triggers background /embed-turn from assemble()
  await engine.assemble({
    sessionId: "sess-assemble-embed",
    sessionKey: "agent:main:main",
    messages: [...standard, { role: "user", content: [{ type: "text", text: "Next tool step" }] }],
  });
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(mock.state.embedCount, embedsBefore + 2);
});

test("skips internal-session-effects and dreaming-narrative sessions with zero sidecar calls", async () => {
  assert.equal(isInternalSystemSession("agent:main:internal-session-effects:abc-123", "internal-session-effects-abc"), true);
  assert.equal(isInternalSystemSession("agent:main:dreaming-narrative-light-1", "sess-x"), true);
  assert.equal(isInternalSystemSession("agent:main:dashboard:123", "sess-dashboard-123"), false);

  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({ agents: ["main"] });
  let delegated = 0;
  const engine = createCompact321Engine({
    cfg,
    client,
    delegateCompaction: async () => {
      delegated += 1;
      return { ok: true, compacted: false, reason: "delegated" };
    },
  });

  const reqsBefore = mock.state.requests.length;
  const msgs = makeSyntheticSession();
  const res1 = await engine.assemble({
    sessionId: "internal-session-effects-bb6ba0f0",
    sessionKey: "agent:main:internal-session-effects:bb6ba0f0",
    messages: msgs,
  });
  assert.deepEqual(res1.messages, msgs);

  const res2 = await engine.assemble({
    sessionId: "sess-dream",
    sessionKey: "agent:main:dreaming-narrative-rem-42",
    messages: msgs,
  });
  assert.deepEqual(res2.messages, msgs);

  await engine.commitTurn({
    advancementKey: "adv-internal-1",
    sessionId: "internal-session-effects-bb6ba0f0",
    sessionKey: "agent:main:internal-session-effects:bb6ba0f0",
    messages: msgs,
  });
  await engine.compact({
    sessionId: "internal-session-effects-bb6ba0f0",
    sessionKey: "agent:main:internal-session-effects:bb6ba0f0",
  });
  await new Promise((r) => setTimeout(r, 30));

  assert.equal(delegated, 1);
  assert.equal(mock.state.requests.length, reqsBefore);
});

test("compact prefers assemble() sanitized view and commitTurn drops delivery-mirror / empty error|aborted artifacts", async () => {
  const deliveryMirror = {
    role: "assistant",
    provider: "openclaw",
    model: "delivery-mirror",
    stopReason: "stop",
    content: [{ type: "text", text: "mirrored reply" }],
  };
  const emptyAborted = {
    role: "assistant",
    model: "qwen",
    stopReason: "aborted",
    content: [],
  };
  const emptyError = {
    role: "assistant",
    model: "qwen",
    stopReason: "error",
    content: [{ type: "text", text: "   " }],
  };
  assert.equal(isExcludedTranscriptArtifact(deliveryMirror), true);
  assert.equal(isExcludedTranscriptArtifact(emptyAborted), true);
  assert.equal(isExcludedTranscriptArtifact(emptyError), true);

  // Cold-start projectActiveContextMessages also drops artifacts
  const coldProjected = projectActiveContextMessages([
    { id: "c1", parentId: null, type: "message", message: { role: "user", content: [{ type: "text", text: "hi" }] } },
    { id: "c2", parentId: "c1", type: "message", message: deliveryMirror },
    { id: "c3", parentId: "c2", type: "message", message: emptyAborted },
    { id: "c4", parentId: "c3", type: "message", message: emptyError },
    { id: "c5", parentId: "c4", type: "message", message: { role: "assistant", content: [{ type: "text", text: "real reply" }] } },
  ]);
  assert.equal(coldProjected.length, 2);

  // 1. Overflow compaction parity: assemble() passes OpenClaw's post-pipeline view
  //    (annotated inter_session user message, no delivery-mirror/aborted rows) while
  //    raw SQLite readFullTranscript still has the un-annotated message + artifacts.
  const base = makeSyntheticSession();
  const annotatedUser = {
    role: "user",
    content: [{ type: "text", text: "[Inter-session message - sourceSession=sub1]\n" + base[0].content[0].text }],
  };
  const assembleView = [annotatedUser, ...base.slice(1)];
  const rawTranscriptView = [...base.slice(0, 3), deliveryMirror, emptyAborted, ...base.slice(3)];

  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({ agents: ["main"] });
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => rawTranscriptView,
  });

  await engine.assemble({
    sessionId: "sess-parity-overflow",
    sessionKey: "agent:main:main",
    messages: assembleView,
  });

  // Compact must prefer assemble()'s cached view (7 msgs, annotatedUser), NOT rawTranscriptView (9 msgs)
  const comp1 = await engine.compact({
    sessionId: "sess-parity-overflow",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp1.compacted, true);
  const lastCompact1 = mock.state.requests.filter((r) => r.url === "/compact").pop();
  assert.equal(lastCompact1.body.messages.length, assembleView.length);
  assert.match(lastCompact1.body.messages[0].content[0].text, /^\[Inter-session message/);

  // Next assemble() matches on the first try (compacted: true)
  const post1 = await engine.assemble({
    sessionId: "sess-parity-overflow",
    sessionKey: "agent:main:main",
    messages: assembleView,
  });
  assert.match(post1.messages[0].content[0].text, /3-2-1-compact summary/);

  // 2. commitTurn() appends a finished turn that includes delivery-mirror + empty aborted + real reply:
  //    artifacts must be dropped before appending so manual /compact + next assemble() keep identical turn count.
  const newUser = { role: "user", content: [{ type: "text", text: "Deploy the fix." }] };
  const newAssistant = { role: "assistant", content: [{ type: "text", text: "Deployed cleanly." }] };
  await engine.commitTurn({
    advancementKey: "adv-parity-1",
    sessionId: "sess-parity-overflow",
    sessionKey: "agent:main:main",
    messages: [newUser, deliveryMirror, emptyAborted, emptyError, newAssistant],
  });

  const comp2 = await engine.compact({
    sessionId: "sess-parity-overflow",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp2.compacted, true);
  const lastCompact2 = mock.state.requests.filter((r) => r.url === "/compact").pop();
  assert.equal(lastCompact2.body.messages.length, assembleView.length + 2);
  assert.equal(lastCompact2.body.messages.some((m) => m.model === "delivery-mirror"), false);
  assert.equal(lastCompact2.body.messages.some((m) => m.stopReason === "aborted" || m.stopReason === "error"), false);

  // Next assemble() passes only the real messages (without artifacts) -> compacted: true!
  const post2 = await engine.assemble({
    sessionId: "sess-parity-overflow",
    sessionKey: "agent:main:main",
    messages: [...assembleView, newUser, newAssistant],
  });
  assert.match(post2.messages[0].content[0].text, /3-2-1-compact summary/);
});

test("client.seed enforces Bearer auth", async () => {
  const noAuthClient = createSidecarClient({ baseUrl, token: "" });
  await assert.rejects(
    () => noAuthClient.seed({ session: "s1", messages: [], summary: "sum", boundary: 1 }),
    /401.*unauthorized/,
  );
});

test("assemble reseeds sidecar via POST /seed after sidecar restart and retries /assemble", async () => {
  const logs = [];
  const logger = {
    info: (m) => logs.push(m),
    warn: (m) => logs.push(m),
  };
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, agents: ["main"] });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const standard = makeSyntheticSession();
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => standard,
    logger,
  });

  // 1. Initial assemble + compact stores summary and boundary=4
  await engine.assemble({
    sessionId: "sess-reseed",
    sessionKey: "agent:main:main",
    messages: standard,
  });
  const comp = await engine.compact({
    sessionId: "sess-reseed",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp.compacted, true);
  assert.equal(comp.result.details.boundary, 4);

  // 2. Simulate sidecar restart (in-memory compactions lost)
  mock.state.compactions.delete("sess-reseed");

  // Interleave custom/excluded entries to confirm /seed receives post-pipeline standardMessages
  const customNoise = { role: "custom", customType: "openclaw.runtime-context", content: "ignored" };
  const assembleInput = [standard[0], customNoise, ...standard.slice(1)];

  const reqStart = mock.state.requests.length;
  const res = await engine.assemble({
    sessionId: "sess-reseed",
    sessionKey: "agent:main:main",
    messages: assembleInput,
    availableTools: new Set(["recall_turns"]),
  });

  const seq = mock.state.requests.slice(reqStart).filter((r) => r.url === "/assemble" || r.url === "/seed");
  assert.deepEqual(seq.map((r) => r.url), ["/assemble", "/seed", "/assemble"]);
  assert.equal(seq[1].auth, `Bearer ${DUMMY_TOKEN}`);
  assert.equal(seq[1].body.session, "sess-reseed");
  assert.equal(seq[1].body.boundary, 4);
  assert.equal(seq[1].body.summary, comp.result.summary);
  assert.deepEqual(seq[1].body.messages, standard);

  assert.equal(res.messages.length, 1 + (standard.length - 4));
  assert.equal(res.messages[0].content[0].text, comp.result.summary);
  assert.match(res.systemPromptAddition, /recall_turns/);

  // Exact log line without summary or message content
  assert.equal(logs.includes("[compact-321] reseeded session=sess-reseed (cut 2)"), true);
  const reseedLogs = logs.filter((l) => l.includes("reseeded"));
  assert.equal(reseedLogs.length, 1);
  assert.equal(reseedLogs[0].includes("src/foo.js"), false);
  assert.equal(reseedLogs[0].includes("3-2-1-compact summary"), false);
});

test("assemble drops stored summary and boundary when POST /seed returns {seeded: false}", async () => {
  const logs = [];
  const logger = {
    info: (m) => logs.push(m),
    warn: (m) => logs.push(m),
  };
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, agents: ["main"] });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const standard = makeSyntheticSession();
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => standard,
    logger,
  });

  await engine.assemble({
    sessionId: "sess-reseed-drop",
    sessionKey: "agent:main:main",
    messages: standard,
  });
  const comp = await engine.compact({
    sessionId: "sess-reseed-drop",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp.compacted, true);

  // Sidecar restarted and rejects /seed (history shifted)
  mock.state.compactions.delete("sess-reseed-drop");
  mock.state.seedRejectNext = true;

  const reqStart1 = mock.state.requests.length;
  const res1 = await engine.assemble({
    sessionId: "sess-reseed-drop",
    sessionKey: "agent:main:main",
    messages: standard,
  });
  const seq1 = mock.state.requests.slice(reqStart1).filter((r) => r.url === "/assemble" || r.url === "/seed");
  assert.deepEqual(seq1.map((r) => r.url), ["/assemble", "/seed"]);
  assert.equal(res1.messages.length, standard.length);
  assert.equal(logs.some((l) => l.includes("reseeded")), false);

  // Subsequent assemble must NOT retry /seed because summary + boundary were dropped
  const reqStart2 = mock.state.requests.length;
  const res2 = await engine.assemble({
    sessionId: "sess-reseed-drop",
    sessionKey: "agent:main:main",
    messages: standard,
  });
  const seq2 = mock.state.requests.slice(reqStart2).filter((r) => r.url === "/assemble" || r.url === "/seed");
  assert.deepEqual(seq2.map((r) => r.url), ["/assemble"]);
  assert.equal(res2.messages.length, standard.length);
});

test("compactInFlight=false (default): compact payload is identical to cached-only", async () => {
  const logs = [];
  const logger = { info: (m) => logs.push(m), warn: (m) => logs.push(m) };
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, agents: ["main"] });
  assert.equal(cfg.compactInFlight, false);

  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cached = makeSyntheticSession();
  const extraTurn = [
    { role: "user", content: [{ type: "text", text: "In-flight prompt" }], timestamp: 2000 },
    { role: "assistant", content: [{ type: "text", text: "In-flight reply" }], timestamp: 2001 },
  ];
  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => [...cached, ...extraTurn],
    logger,
  });

  await engine.assemble({ sessionId: "sess-if-off", sessionKey: "agent:main:main", messages: cached });
  const reqStart = mock.state.requests.length;
  const comp = await engine.compact({ sessionId: "sess-if-off", sessionKey: "agent:main:main", force: true });
  assert.equal(comp.compacted, true);

  const compactReq = mock.state.requests.slice(reqStart).find((r) => r.url === "/compact");
  assert.ok(compactReq);
  assert.deepEqual(compactReq.body.messages, cached);
  assert.equal(logs.some((l) => l.includes("[compact-321] inflight ")), false);
  // Step-1 probe logging still runs
  assert.equal(logs.some((l) => l.includes("[compact-321] probe compact ")), true);
});

test("compactInFlight normalisation: projects inter-session user content and drops details/__openclaw/extra keys", () => {
  const cached = [
    { role: "user", content: "hi", timestamp: 1000 },
    {
      role: "toolResult",
      toolCallId: "call_1",
      toolName: "exec",
      content: [{ type: "text", text: "ok" }],
      isError: false,
      timestamp: 1002,
    },
  ];
  const projectedPrefix =
    "[Inter-session message] sourceSession=agent:oracle:subagent:11111111-1111-1111-1111-111111111111 " +
    "sourceChannel=internal sourceTool=subagent_settle isUser=false\n" +
    "This content was routed by OpenClaw from another session or internal tool.\n";
  const rawBody = "[Subagent Context] settle payload";
  const fresh = [
    {
      role: "user",
      display: true,
      content: rawBody,
      timestamp: 2000,
      __openclaw: {
        senderIsOwner: false,
        modelPromptProjection: { version: 1, text: projectedPrefix + rawBody },
      },
    },
    {
      role: "toolResult",
      toolCallId: "call_2",
      toolName: "exec",
      content: [{ type: "text", text: "done" }],
      isError: false,
      details: { exitCode: 0, aggregated: "done" },
      extraInternalKey: "drop-me",
      timestamp: 2001,
    },
  ];

  const normalized = normalizeFreshMessagesForAssemble(fresh, cached);
  assert.deepEqual(normalized[0], {
    role: "user",
    content: projectedPrefix + rawBody,
    timestamp: 2000,
  });
  assert.equal("details" in normalized[1], false);
  assert.equal("__openclaw" in normalized[0], false);
  assert.equal("display" in normalized[0], false);
  assert.equal("extraInternalKey" in normalized[1], false);
  assert.deepEqual(normalized[1], {
    role: "toolResult",
    toolCallId: "call_2",
    toolName: "exec",
    content: [{ type: "text", text: "done" }],
    isError: false,
    timestamp: 2001,
  });
});

test("compactInFlight=true: prefix mismatch logs skip and sends cached only", async () => {
  const logs = [];
  const logger = { info: (m) => logs.push(m), warn: (m) => logs.push(m) };
  const cfg = resolveConfig({
    sidecarUrl: baseUrl,
    token: DUMMY_TOKEN,
    agents: ["main"],
    compactInFlight: true,
  });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cached = makeSyntheticSession();
  const divergedFresh = cached.map((m, i) =>
    i === 3 ? { ...m, content: [{ type: "text", text: "DIVERGED CONTENT" }] } : m,
  );
  divergedFresh.push({ role: "user", content: [{ type: "text", text: "new turn" }], timestamp: 2000 });

  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => divergedFresh,
    logger,
  });

  await engine.assemble({ sessionId: "sess-if-prefix", sessionKey: "agent:main:main", messages: cached });
  const reqStart = mock.state.requests.length;
  const comp = await engine.compact({ sessionId: "sess-if-prefix", sessionKey: "agent:main:main", force: true });
  assert.equal(comp.compacted, true);

  const compactReq = mock.state.requests.slice(reqStart).find((r) => r.url === "/compact");
  assert.deepEqual(compactReq.body.messages, cached);
  assert.equal(logs.some((l) => l.includes("inflight skipped reason=prefix idx=3")), true);
  assert.equal(logs.some((l) => l.includes("[compact-321] inflight used=0 ")), true);
});

test("compactInFlight=true: readFullTranscript timeout and error fall back to cached only", async () => {
  const cached = makeSyntheticSession();
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cfg = resolveConfig({
    sidecarUrl: baseUrl,
    token: DUMMY_TOKEN,
    agents: ["main"],
    compactInFlight: true,
  });

  // 1) Timeout
  const timeoutLogs = [];
  let timeoutCallCount = 0;
  const engineTimeout = createCompact321Engine({
    cfg,
    client,
    inFlightReadTimeoutMs: 40,
    readFullTranscript: () => {
      timeoutCallCount += 1;
      // First call (in-flight read) exceeds 40 ms timeout; second call (step-1 probe) resolves fast
      return timeoutCallCount === 1
        ? new Promise((resolve) => setTimeout(() => resolve(cached), 120))
        : Promise.resolve(cached);
    },
    logger: { info: (m) => timeoutLogs.push(m), warn: (m) => timeoutLogs.push(m) },
  });
  await engineTimeout.assemble({
    sessionId: "sess-if-timeout",
    sessionKey: "agent:main:main",
    messages: cached,
  });
  const reqStart1 = mock.state.requests.length;
  const comp1 = await engineTimeout.compact({
    sessionId: "sess-if-timeout",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp1.compacted, true);
  const compactReq1 = mock.state.requests.slice(reqStart1).find((r) => r.url === "/compact");
  assert.deepEqual(compactReq1.body.messages, cached);
  assert.equal(timeoutLogs.some((l) => l.includes("inflight skipped reason=timeout")), true);

  // 2) Error
  const errLogs = [];
  const engineErr = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => {
      throw new Error("sqlite busy");
    },
    logger: { info: (m) => errLogs.push(m), warn: (m) => errLogs.push(m) },
  });
  await engineErr.assemble({
    sessionId: "sess-if-err",
    sessionKey: "agent:main:main",
    messages: cached,
  });
  const reqStart2 = mock.state.requests.length;
  const comp2 = await engineErr.compact({
    sessionId: "sess-if-err",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp2.compacted, true);
  const compactReq2 = mock.state.requests.slice(reqStart2).find((r) => r.url === "/compact");
  assert.deepEqual(compactReq2.body.messages, cached);
  assert.equal(errLogs.some((l) => l.includes("inflight skipped reason=read_error")), true);
});

test("compactInFlight=true: trims trailing unmatched tool call and leaves assemble/commitTurn cache untouched", async () => {
  const logs = [];
  const logger = { info: (m) => logs.push(m), warn: (m) => logs.push(m) };
  const cfg = resolveConfig({
    sidecarUrl: baseUrl,
    token: DUMMY_TOKEN,
    agents: ["main"],
    compactInFlight: true,
  });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const cached = makeSyntheticSession(); // 7 messages
  const completedInflight = [
    { role: "user", content: [{ type: "text", text: "Continue step 2" }], timestamp: 2000 },
    {
      role: "assistant",
      content: [{ type: "toolCall", id: "call_3", name: "read", arguments: { path: "a.js" } }],
      timestamp: 2001,
    },
    {
      role: "toolResult",
      toolCallId: "call_3",
      toolName: "read",
      content: [{ type: "text", text: "const a = 1;" }],
      isError: false,
      details: { exitCode: 0 },
      timestamp: 2002,
    },
  ];
  const trailingPartialBatch = [
    {
      role: "assistant",
      content: [
        { type: "toolCall", id: "call_4", name: "read", arguments: { path: "b.js" } },
        { type: "toolCall", id: "call_5", name: "read", arguments: { path: "c.js" } },
      ],
      timestamp: 2003,
    },
    {
      role: "toolResult",
      toolCallId: "call_4",
      toolName: "read",
      content: [{ type: "text", text: "const b = 2;" }],
      isError: false,
      timestamp: 2004,
    },
  ];
  const fresh = [
    ...cached.map((m) => (m.role === "toolResult" ? { ...m, details: { exitCode: 0 } } : m)),
    ...completedInflight,
    ...trailingPartialBatch,
  ];

  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => fresh,
    logger,
  });

  await engine.assemble({ sessionId: "sess-if-trim", sessionKey: "agent:main:main", messages: cached });
  const reqStart = mock.state.requests.length;
  const comp = await engine.compact({ sessionId: "sess-if-trim", sessionKey: "agent:main:main", force: true });
  assert.equal(comp.compacted, true);

  const compactReq = mock.state.requests.slice(reqStart).find((r) => r.url === "/compact");
  // 7 cached + 3 completed inflight = 10 (trailing partial batch of 2 trimmed)
  assert.equal(compactReq.body.messages.length, cached.length + 3);
  assert.equal("details" in compactReq.body.messages[9], false);
  // Cache used by commitTurn/assemble was NOT modified to include inflight
  assert.equal(engine.getCachedMessages("sess-if-trim").length, cached.length);
  assert.equal(
    logs.some((l) => l.includes(`[compact-321] inflight used=3 `) && l.includes(`cached=${cached.length} `)),
    true,
  );
});

test("compactInFlight=true: boundary inside in-flight part maps to right transcript entry on assemble", async () => {
  const logs = [];
  const logger = { info: (m) => logs.push(m), warn: (m) => logs.push(m) };
  const cfg = resolveConfig({
    sidecarUrl: baseUrl,
    token: DUMMY_TOKEN,
    agents: ["main"],
    compactInFlight: true,
  });

  const cached = makeSyntheticSession(); // 7 messages (0..6)
  const inflight = [
    { role: "user", content: [{ type: "text", text: "Turn 3" }], timestamp: 2000 }, // idx 7
    { role: "assistant", content: [{ type: "text", text: "Reply 3" }], timestamp: 2001 }, // idx 8
    { role: "user", content: [{ type: "text", text: "Turn 4" }], timestamp: 2002 }, // idx 9
    { role: "assistant", content: [{ type: "text", text: "Reply 4" }], timestamp: 2003 }, // idx 10
  ];
  const combined = [...cached, ...inflight];
  const boundaryInInflight = 9; // inside inflight (>= cached.length = 7), first kept = "Turn 4"

  let compactPayload = null;
  const customClient = {
    async compact(payload) {
      compactPayload = payload;
      return {
        boundary: boundaryInInflight,
        summary: "[Session compacted by 3-2-1-compact. Summary up to Turn 3]",
        estimated_tokens: 90,
        stats: { dropped_turns: 4, kept_turns: 1 },
      };
    },
    async assemble({ messages }) {
      assert.equal(messages.length, combined.length);
      return {
        compacted: true,
        boundary: boundaryInInflight,
        summary: "[Session compacted by 3-2-1-compact. Summary up to Turn 3]",
        estimated_tokens: 90,
      };
    },
    async embedTurn() {
      return { turns: combined.length, newly_embedded: 0 };
    },
  };

  const engine = createCompact321Engine({
    cfg,
    client: customClient,
    readFullTranscript: async () => combined,
    logger,
  });

  await engine.assemble({ sessionId: "sess-if-bound", sessionKey: "agent:main:main", messages: cached });
  const comp = await engine.compact({
    sessionId: "sess-if-bound",
    sessionKey: "agent:main:main",
    force: true,
  });
  assert.equal(comp.compacted, true);
  assert.equal(compactPayload.messages.length, combined.length);
  assert.equal(comp.result.details.boundary, boundaryInInflight);
  assert.equal(
    logs.some(
      (l) =>
        l.includes("[compact-321] inflight used=4 ") &&
        l.includes(`cached=${cached.length} boundary=${boundaryInInflight} in_inflight=true `),
    ),
    true,
  );

  // Next assemble includes a custom non-standard entry before Turn 4; indexMap must map boundary=9 to Turn 4
  const customEntry = { role: "custom", type: "custom", text: "non-standard" };
  const assembleFull = [...cached, customEntry, ...inflight];
  const assembled = await engine.assemble({
    sessionId: "sess-if-bound",
    sessionKey: "agent:main:main",
    messages: assembleFull,
  });
  // Expected: [summary, Turn 4, Reply 4]
  assert.equal(assembled.messages.length, 3);
  assert.equal(assembled.messages[1].content[0].text, "Turn 4");
  assert.equal(assembled.messages[2].content[0].text, "Reply 4");
});

test("compactInFlight=true: historical assistant blocks with thinkingSignature/textSignature on one side pass prefix check (f88cb8d8 case)", async () => {
  const logs = [];
  const logger = { info: (m) => logs.push(m), warn: (m) => logs.push(m) };
  const cfg = resolveConfig({
    sidecarUrl: baseUrl,
    token: DUMMY_TOKEN,
    agents: ["main"],
    compactInFlight: true,
  });
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });

  // Assemble-cached messages (built-in compactionSummary with numeric timestamp,
  // historical assistant with signatures stripped by OpenClaw's pre-assemble sanitizer,
  // toolResult with details stripped)
  const cached = [
    {
      role: "compactionSummary",
      summary: "Prior built-in summary",
      tokensBefore: 101092,
      timestamp: 1793298461736,
    },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "Inspecting workspace state." },
        { type: "text", text: "Checking file now." },
        { type: "toolCall", id: "call_1", name: "read", arguments: { path: "src/foo.js" } },
      ],
      timestamp: 1793295219317,
    },
    {
      role: "toolResult",
      toolCallId: "call_1",
      toolName: "read",
      content: [{ type: "text", text: "export const x = 1;" }],
      isError: false,
      timestamp: 1793295298260,
    },
    {
      role: "assistant",
      content: [{ type: "text", text: "Done checking." }],
      timestamp: 1793295300000,
    },
  ];

  // Raw readFullTranscript messages (ISO timestamp on compactionSummary,
  // thinkingSignature + textSignature present on assistant blocks, details on toolResult,
  // plus new in-flight user + assistant turn with signatures)
  const fresh = [
    {
      role: "compactionSummary",
      summary: "Prior built-in summary",
      tokensBefore: 101092,
      timestamp: "2026-10-29T18:27:41.736Z",
    },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "Inspecting workspace state.", thinkingSignature: "sig_think_1" },
        { type: "text", text: "Checking file now.", textSignature: "sig_text_1" },
        { type: "toolCall", id: "call_1", name: "read", arguments: { path: "src/foo.js" } },
      ],
      __openclaw: { internal: true },
      timestamp: 1793295219317,
    },
    {
      role: "toolResult",
      toolCallId: "call_1",
      toolName: "read",
      content: [{ type: "text", text: "export const x = 1;" }],
      isError: false,
      details: { exitCode: 0 },
      timestamp: 1793295298260,
    },
    {
      role: "assistant",
      content: [{ type: "text", text: "Done checking.", textSignature: "sig_text_2" }],
      timestamp: 1793295300000,
    },
    {
      role: "user",
      content: [{ type: "text", text: "New in-flight message" }],
      timestamp: 1793295400000,
    },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "Working on new turn", thinkingSignature: "sig_think_3" },
        { type: "text", text: "In-flight answer", textSignature: "sig_text_3" },
      ],
      timestamp: 1793295401000,
    },
  ];

  const engine = createCompact321Engine({
    cfg,
    client,
    readFullTranscript: async () => fresh,
    logger,
  });

  await engine.assemble({ sessionId: "sess-if-sig", sessionKey: "agent:main:main", messages: cached });
  const reqStart = mock.state.requests.length;
  const comp = await engine.compact({ sessionId: "sess-if-sig", sessionKey: "agent:main:main", force: true });
  assert.equal(comp.compacted, true);

  // Prefix check must pass (no "inflight skipped reason=prefix")
  assert.equal(logs.some((l) => l.includes("inflight skipped reason=prefix")), false);
  assert.equal(logs.some((l) => l.includes("[compact-321] inflight used=2 ")), true);

  const compactReq = mock.state.requests.slice(reqStart).find((r) => r.url === "/compact");
  assert.equal(compactReq.body.messages.length, cached.length + 2);
  // In-flight assistant message also has thinkingSignature and textSignature stripped
  const inflightAsst = compactReq.body.messages[5];
  assert.equal("thinkingSignature" in inflightAsst.content[0], false);
  assert.equal("textSignature" in inflightAsst.content[1], false);
});

test("requestCompaction: set at requestCompactionAt share of (window - reserve), not after declined, not repeated until the prompt shrinks", async () => {
  const cfg = resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN });
  assert.equal(cfg.requestCompactionAt, 0.9);
  assert.equal(cfg.maxRecallChars, 40000);
  const client = createSidecarClient({ baseUrl, token: DUMMY_TOKEN });
  const engine = createCompact321Engine({ cfg, client });
  const msgs = makeSyntheticSession();
  const sk = "agent:main:main";
  const budget = (promptTokens, extra = {}) => ({
    contextWindowTokens: 131072, reserveTokens: 20000, promptTokens,
    source: "transcript_estimate", compactionDeclined: false, ...extra,
  });
  // limit = floor((131072 - 20000) * 0.9) = 99964
  const below = await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(99963) });
  assert.equal(below.requestCompaction, undefined);
  const at = await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(99964) });
  assert.equal(at.requestCompaction, true);
  assert.ok(Array.isArray(at.messages));
  // no budget (pre-turn assembly or older host): unchanged
  const none = await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs });
  assert.equal(none.requestCompaction, undefined);
  // declined by the host: no request
  const declined = await engine.assemble({
    sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(105000, { compactionDeclined: true }),
  });
  assert.equal(declined.requestCompaction, undefined);
  // after a budget compaction, the stale pre-compaction size does not re-request ...
  await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(104000) });
  await engine.compact({ sessionId: "rc-1", sessionKey: sk, force: true, reason: "budget" });
  const stale = await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(104000) });
  assert.equal(stale.requestCompaction, undefined);
  // ... a smaller prompt clears the guard, and growing past the limit again requests again
  const small = await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(30000) });
  assert.equal(small.requestCompaction, undefined);
  const again = await engine.assemble({ sessionId: "rc-1", sessionKey: sk, messages: msgs, budget: budget(100500) });
  assert.equal(again.requestCompaction, true);
  // off (0) and unmanaged agents: never
  const off = createCompact321Engine({ cfg: resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, requestCompactionAt: 0 }), client });
  const offRes = await off.assemble({ sessionId: "rc-2", sessionKey: sk, messages: msgs, budget: budget(130000) });
  assert.equal(offRes.requestCompaction, undefined);
  const listed = createCompact321Engine({ cfg: resolveConfig({ sidecarUrl: baseUrl, token: DUMMY_TOKEN, agents: ["main"] }), client });
  const unmanaged = await listed.assemble({ sessionId: "rc-3", sessionKey: "agent:oracle:main", messages: msgs, budget: budget(130000) });
  assert.equal(unmanaged.requestCompaction, undefined);
});

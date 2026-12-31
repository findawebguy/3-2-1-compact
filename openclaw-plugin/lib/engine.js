import { messagesFingerprint, looseFingerprint } from "./state-store.js";
import { extractAgentId, isInternalSystemSession, settingsFor } from "./config.js";
import { isExcludedTranscriptArtifact } from "./transcript.js";
import { createActiveTurns, estimateView } from "./active-turn.js";

const MAX_CACHED_SESSIONS = 64;
const MAX_COMMITTED_KEYS = 512;
const INFLIGHT_READ_TIMEOUT_MS = 5000;
const RESTORE_WAIT_MS = 10000;
const STANDARD_ROLES = new Set(["user", "assistant", "toolResult", "compactionSummary"]);
const ALWAYS_DROPPED_INFLIGHT_KEYS = new Set(["details", "__openclaw"]);
const ASSISTANT_STRIPPED_BLOCK_KEYS = new Set(["thinkingSignature", "textSignature"]);
const CORE_MESSAGE_KEYS = new Set(["role", "content", "toolCallId", "toolName", "isError", "timestamp"]);
const COMPACT_SUMMARY_PREFIX = "[Session compacted by 3-2-1-compact.";

function firstMessageText(msg) {
  if (!msg || typeof msg !== "object") return "";
  if (typeof msg.content === "string") return msg.content;
  if (Array.isArray(msg.content)) {
    for (const block of msg.content) {
      if (block && block.type === "text" && typeof block.text === "string") {
        return block.text;
      }
    }
  }
  return "";
}

function isAlreadyAssembled(standardMessages, cached) {
  if (!Array.isArray(standardMessages) || standardMessages.length === 0) return false;
  const first = standardMessages[0];
  if (first?.role !== "user") return false;
  const text = firstMessageText(first);
  if (!text) return false;
  if (
    typeof cached?.lastSummaryText === "string" &&
    cached.lastSummaryText.length > 0 &&
    text === cached.lastSummaryText
  ) {
    return true;
  }
  return text.startsWith(COMPACT_SUMMARY_PREFIX);
}

function extractStandardMessages(messages) {
  const standardMessages = [];
  const indexMap = [];
  if (!Array.isArray(messages)) {
    return { standardMessages, indexMap };
  }
  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i];
    if (
      msg &&
      typeof msg === "object" &&
      STANDARD_ROLES.has(msg.role) &&
      msg.excludeFromContext !== true &&
      !isExcludedTranscriptArtifact(msg)
    ) {
      standardMessages.push(msg);
      indexMap.push(i);
    }
  }
  return { standardMessages, indexMap };
}

const RECALL_SYSTEM_PROMPT_ADDITION =
  "Earlier turns in this session were compacted into the opening summary. " +
  "Use the recall_turns tool to fetch any omitted turn verbatim by topic query or by its T<n> turn ID.";

export function estimateTokensRough(messages) {
  if (!Array.isArray(messages) || messages.length === 0) return 0;
  let chars = 0;
  for (const m of messages) {
    try {
      chars += JSON.stringify(m).length;
    } catch {
      // ignore unserializable message
    }
  }
  return Math.ceil(chars / 3.6);
}

function safeJsonStringify(value) {
  try {
    return JSON.stringify(value);
  } catch {
    return null;
  }
}

function diffKeyPaths(a, b, prefix = "", out = [], maxPaths = 20) {
  if (out.length >= maxPaths || a === b) return out;
  if (
    a === null ||
    b === null ||
    typeof a !== "object" ||
    typeof b !== "object" ||
    Array.isArray(a) !== Array.isArray(b)
  ) {
    out.push(prefix || "<root>");
    return out;
  }
  if (Array.isArray(a)) {
    if (a.length !== b.length) {
      out.push(prefix ? `${prefix}.length` : "length");
    }
    const len = Math.min(a.length, b.length);
    for (let i = 0; i < len && out.length < maxPaths; i += 1) {
      diffKeyPaths(a[i], b[i], `${prefix}[${i}]`, out, maxPaths);
    }
    return out;
  }
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of [...keys].sort()) {
    if (out.length >= maxPaths) break;
    const p = prefix ? `${prefix}.${k}` : k;
    if (!(k in a) || !(k in b)) {
      out.push(p);
    } else {
      diffKeyPaths(a[k], b[k], p, out, maxPaths);
    }
  }
  return out;
}

function diffTopAndContentKeys(a, b) {
  const keys = new Set([
    ...(a && typeof a === "object" ? Object.keys(a) : []),
    ...(b && typeof b === "object" ? Object.keys(b) : []),
  ]);
  const topKeys = [];
  for (const k of [...keys].sort()) {
    if (safeJsonStringify(a?.[k]) !== safeJsonStringify(b?.[k])) {
      topKeys.push(k);
    }
  }
  const contentKeys = [];
  if (topKeys.includes("content")) {
    const ca = a?.content;
    const cb = b?.content;
    if (Array.isArray(ca) && Array.isArray(cb)) {
      const partKeys = new Set();
      if (ca.length !== cb.length) partKeys.add("length");
      const len = Math.min(ca.length, cb.length);
      for (let i = 0; i < len; i += 1) {
        const pa = ca[i];
        const pb = cb[i];
        if (safeJsonStringify(pa) === safeJsonStringify(pb)) continue;
        if (!pa || !pb || typeof pa !== "object" || typeof pb !== "object") {
          partKeys.add("<type>");
          continue;
        }
        const pk = new Set([...Object.keys(pa), ...Object.keys(pb)]);
        for (const k of pk) {
          if (safeJsonStringify(pa[k]) !== safeJsonStringify(pb[k])) {
            partKeys.add(k);
          }
        }
      }
      contentKeys.push(...[...partKeys].sort());
    } else {
      contentKeys.push("<non-array>");
    }
  }
  return { topKeys, contentKeys };
}

function trimTrailingUnmatchedToolCalls(messages) {
  if (!Array.isArray(messages) || messages.length === 0) return [];
  let end = messages.length;
  while (end > 0) {
    let idx = end - 1;
    const seenResultIds = new Set();
    let resultCount = 0;
    while (idx >= 0 && messages[idx]?.role === "toolResult") {
      resultCount += 1;
      const tcId = messages[idx]?.toolCallId;
      if (typeof tcId === "string" && tcId.length > 0) {
        seenResultIds.add(tcId);
      }
      idx -= 1;
    }
    const msg = idx >= 0 ? messages[idx] : null;
    if (msg?.role === "assistant" && Array.isArray(msg.content)) {
      const toolCallIds = [];
      for (const b of msg.content) {
        if (b && b.type === "toolCall") {
          const id = b.id ?? b.toolCallId;
          toolCallIds.push(typeof id === "string" ? id : "");
        }
      }
      if (toolCallIds.length > 0) {
        const hasMissing =
          resultCount < toolCallIds.length ||
          toolCallIds.some((id) => (id ? !seenResultIds.has(id) : false));
        if (hasMissing) {
          end = idx;
          continue;
        }
      }
    }
    break;
  }
  return messages.slice(0, end);
}

function summarizeRoles(messages) {
  if (!Array.isArray(messages) || messages.length === 0) return "none";
  const counts = new Map();
  for (const m of messages) {
    const r = m?.role ?? "unknown";
    counts.set(r, (counts.get(r) ?? 0) + 1);
  }
  return [...counts.entries()].map(([r, n]) => `${r}:${n}`).join(",");
}

async function readWithTimeout(fn, timeoutMs) {
  let timer = null;
  try {
    return await Promise.race([
      Promise.resolve().then(fn),
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          const err = new Error(`readFullTranscript timed out after ${timeoutMs}ms`);
          err.code = "INFLIGHT_READ_TIMEOUT";
          reject(err);
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

function buildCachedKeySets(cachedMessages) {
  const byRole = new Map();
  const allKeys = new Set(CORE_MESSAGE_KEYS);
  for (const m of cachedMessages) {
    if (!m || typeof m !== "object") continue;
    let roleKeys = byRole.get(m.role);
    if (!roleKeys) {
      roleKeys = new Set();
      byRole.set(m.role, roleKeys);
    }
    for (const k of Object.keys(m)) {
      if (!ALWAYS_DROPPED_INFLIGHT_KEYS.has(k)) {
        roleKeys.add(k);
        allKeys.add(k);
      }
    }
  }
  return { byRole, allKeys };
}

function projectContentForAssemble(msg) {
  const projectedText = msg?.__openclaw?.modelPromptProjection?.text;
  if (msg?.role !== "user" || typeof projectedText !== "string") {
    return msg?.content;
  }
  if (Array.isArray(msg.content)) {
    let replaced = false;
    const mapped = msg.content.map((block) => {
      if (!replaced && block && typeof block === "object" && block.type === "text") {
        replaced = true;
        return { ...block, text: projectedText };
      }
      return block;
    });
    return replaced ? mapped : [{ type: "text", text: projectedText }, ...mapped];
  }
  return projectedText;
}

function stripAssistantBlockSignatures(role, content) {
  if (role !== "assistant" || !Array.isArray(content)) return content;
  return content.map((block) => {
    if (!block || typeof block !== "object") return block;
    let changed = false;
    for (const k of ASSISTANT_STRIPPED_BLOCK_KEYS) {
      if (k in block) {
        changed = true;
        break;
      }
    }
    if (!changed) return block;
    const out = {};
    for (const k of Object.keys(block)) {
      if (!ASSISTANT_STRIPPED_BLOCK_KEYS.has(k)) {
        out[k] = block[k];
      }
    }
    return out;
  });
}

export function normalizeFreshMessagesForAssemble(freshMessages, cachedMessages) {
  if (!Array.isArray(freshMessages)) return [];
  const keySets = buildCachedKeySets(Array.isArray(cachedMessages) ? cachedMessages : []);
  return freshMessages.map((msg) => {
    if (!msg || typeof msg !== "object") return msg;
    const allowed = keySets.byRole.get(msg.role) ?? keySets.allKeys;
    const projectedContent = stripAssistantBlockSignatures(
      msg.role,
      projectContentForAssemble(msg),
    );
    const out = {};
    for (const k of Object.keys(msg)) {
      if (ALWAYS_DROPPED_INFLIGHT_KEYS.has(k)) continue;
      if (!allowed.has(k)) continue;
      out[k] = k === "content" ? projectedContent : msg[k];
    }
    if (!("content" in out) && projectedContent !== undefined) {
      out.content = projectedContent;
    }
    return out;
  });
}

function extractToolCalls(msg) {
  if (!Array.isArray(msg?.content)) return null;
  const calls = msg.content.filter((b) => b && typeof b === "object" && b.type === "toolCall");
  return calls.length > 0 ? calls : null;
}

function messagesMatchForPrefix(a, b) {
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false;
  if (a.role !== b.role) return false;
  if ((a.toolCallId ?? null) !== (b.toolCallId ?? null)) return false;
  if ((a.toolName ?? null) !== (b.toolName ?? null)) return false;
  const contentA = stripAssistantBlockSignatures(a.role, a.content);
  const contentB = stripAssistantBlockSignatures(b.role, b.content);
  if (safeJsonStringify(contentA) !== safeJsonStringify(contentB)) return false;
  if (safeJsonStringify(extractToolCalls(a)) !== safeJsonStringify(extractToolCalls(b))) {
    return false;
  }
  return true;
}

/**
 * Create the 3-2-1-compact ContextEngine.
 *
 * OpenClaw 2026.12.3 contract notes:
 * - Declares `transcriptSemantics` (`before-current-turn-entry-v1` +
 *   `atomic-idempotent-v1`) and implements `commitTurn` so the host never
 *   degrades the engine to `legacy` on logical turns.
 * - `assemble()` receives full active-branch messages from
 *   `buildSessionContext().messages`, calls `POST /assemble` (never `/compact`),
 *   and returns the fixed summary prefix + verbatim tail so llama.cpp's prompt
 *   cache stays warm between compactions.
 * - `commitTurn()` handles fire-and-forget `POST /embed-turn` from the real
 *   persisted transcript (never post-assembly messages).
 * - `afterTurn()` is intentionally a no-op so post-assembly `agent.messages`
 *   are never sent to the sidecar.
 * - `compact()` reads the real full transcript via `readFullTranscript()`
 *   (falling back to the cache), passes `force: true` when requested, and falls
 *   back to `delegateCompaction()` if the sidecar is unreachable or errors.
 */
// One content-free line per compaction (counts, sizes, timings, turn indices only): what the sidecar's
// /history used to hold, for reviews that read the gateway log.
export function compactStatsLine(sessionId, sessionKey, ms, nMessages, st, extra = {}) {
  const s = st && typeof st === "object" ? st : {};
  const n = (v) => (typeof v === "number" && Number.isFinite(v) ? v : "?");
  const parts = [`compact-stats session=${sessionId}`];
  if (sessionKey) parts.push(`sessionKey=${sessionKey}`);
  parts.push(`ms=${ms}`, `n_messages=${nMessages}`);
  for (const k of ["turns", "compacted_turns", "kept", "budget_dropped", "repeat_turns", "repeat_chars",
    "before_tokens", "summary_tokens", "tail_tokens", "newly_embedded", "embed_ms", "compact_ms"]) {
    if (k in s) parts.push(`${k}=${n(s[k])}`);
  }
  if ([s.kept, s.layer_mid, s.layer_index, s.layer_ids, s.compacted_turns].every((v) => typeof v === "number")) {
    parts.push(`layers=full:${s.kept - s.layer_mid - s.layer_index},shortened:${s.layer_mid},` +
      `one_line:${s.layer_index},id_only:${s.compacted_turns - s.kept},aged_out:${s.layer_ids}`);
  }
  if (Array.isArray(s.focus)) parts.push(`focus_turns=${s.focus.filter((v) => Number.isInteger(v)).join(",") || "-"}`);
  if (Number.isInteger(extra?.summaryCap) && extra.summaryCap > 0) parts.push(`summary_cap=${extra.summaryCap}`);
  if (Number.isInteger(extra?.overhead)) {
    // the host's own prompt part (system prompt, tool definitions) that the plugin does not see, last measured
    parts.push(`prompt_overhead=${extra.overhead}`);
    if (Number.isInteger(extra?.tokensAfter)) parts.push(`prompt_after_est=${extra.tokensAfter + extra.overhead}`);
  }
  if (Number.isInteger(extra?.sizingOverhead)) {
    // the robust value sizing and the no-room guard act on (lowest recent reading); the single last reading above
    // can include a turn's tool results and then overstates the prompt after compaction
    parts.push(`sizing_overhead=${extra.sizingOverhead}`);
    if (Number.isInteger(extra?.tokensAfter)) {
      parts.push(`prompt_after_est_sizing=${extra.tokensAfter + extra.sizingOverhead}`);
    }
  }
  if (Number.isInteger(extra?.hostBudget)) parts.push(`host_history_budget=${extra.hostBudget}`);
  return parts.join(" ");
}

export function createCompact321Engine({
  cfg,
  client,
  delegateCompaction,
  readFullTranscript,
  inFlightReadTimeoutMs = INFLIGHT_READ_TIMEOUT_MS,
  logger,
  stateStore = null,
}) {
  const log = {
    info: (m) => logger?.info?.(`[compact-321] ${m}`),
    warn: (m) => logger?.warn?.(`[compact-321] ${m}`),
  };

  // Map<sessionId, { messages: AgentMessage[], lastSummaryText: string | null, lastSummaryBoundary: number | null }>
  const sessionCache = new Map();
  // Map<sessionId, { baseLen: number, inflight: AgentMessage[], assembleChecked: boolean, committed: boolean }>
  const probeState = new Map();
  // Bounded Set<advancementKey> for atomic-idempotent-v1 commitTurn deduplication
  const committedTurnKeys = new Set();

  function setProbeState(sessionId, entry) {
    if (!sessionId) return;
    if (probeState.has(sessionId)) {
      probeState.delete(sessionId);
    } else if (probeState.size >= MAX_CACHED_SESSIONS) {
      const oldestKey = probeState.keys().next().value;
      if (oldestKey !== undefined) probeState.delete(oldestKey);
    }
    probeState.set(sessionId, entry);
  }

  async function runCompactProbe({ sessionId, params, cachedMessages, cachedFromAssemble }) {
    if (!sessionId || typeof readFullTranscript !== "function") return;
    try {
      const fresh = extractStandardMessages(await readFullTranscript(params)).standardMessages;
      const cmpLen = Math.min(cachedMessages.length, fresh.length);
      let mismatch = null;
      for (let i = 0; i < cmpLen; i += 1) {
        if (safeJsonStringify(cachedMessages[i]) !== safeJsonStringify(fresh[i])) {
          const { topKeys, contentKeys } = diffTopAndContentKeys(cachedMessages[i], fresh[i]);
          mismatch = {
            idx: i,
            role: fresh[i]?.role ?? cachedMessages[i]?.role ?? "unknown",
            topKeys,
            contentKeys,
          };
          break;
        }
      }
      let prefixOk = mismatch === null && fresh.length >= cachedMessages.length;
      if (!mismatch && fresh.length < cachedMessages.length) {
        mismatch = {
          idx: fresh.length,
          role: cachedMessages[fresh.length]?.role ?? "unknown",
          topKeys: ["<missing_in_fresh>"],
          contentKeys: [],
        };
      }

      const inflightRaw = fresh.length > cachedMessages.length ? fresh.slice(cachedMessages.length) : [];
      const inflight = trimTrailingUnmatchedToolCalls(inflightRaw);
      const inflightTokens = estimateTokensRough(inflight);
      const prevProbe = probeState.get(sessionId);
      const replacedUncommitted = Boolean(prevProbe && !prevProbe.committed);

      const mismatchPart = mismatch
        ? ` mismatch_idx=${mismatch.idx} mismatch_role=${mismatch.role} ` +
          `top_keys=[${mismatch.topKeys.join(",")}] content_keys=[${mismatch.contentKeys.join(",")}]`
        : "";
      log.info(
        `probe compact session=${sessionId} cached_from_assemble=${cachedFromAssemble} ` +
          `cached=${cachedMessages.length} fresh=${fresh.length} prefix_ok=${prefixOk}${mismatchPart} ` +
          `inflight_raw=${inflightRaw.length} inflight_trimmed=${inflight.length} ` +
          `inflight_tokens=${inflightTokens} inflight_roles={${summarizeRoles(inflight)}}` +
          (replacedUncommitted ? " prev_uncommitted=true" : ""),
      );

      setProbeState(sessionId, {
        baseLen: cachedMessages.length,
        inflight,
        assembleChecked: false,
        committed: false,
      });
    } catch (err) {
      log.warn(`probe compact error (ignored): ${err?.message ?? err}`);
    }
  }

  function setCachedSession(sessionId, entry) {
    if (!sessionId) return;
    if (sessionCache.has(sessionId)) {
      sessionCache.delete(sessionId);
    } else if (sessionCache.size >= MAX_CACHED_SESSIONS) {
      const oldestKey = sessionCache.keys().next().value;
      if (oldestKey !== undefined) sessionCache.delete(oldestKey);
    }
    sessionCache.set(sessionId, entry);
  }

  function markCommittedKey(key) {
    if (!key) return false;
    if (committedTurnKeys.has(key)) return true;
    if (committedTurnKeys.size >= MAX_COMMITTED_KEYS) {
      const oldest = committedTurnKeys.values().next().value;
      if (oldest !== undefined) committedTurnKeys.delete(oldest);
    }
    committedTurnKeys.add(key);
    return false;
  }

  function isAgentManaged(sessionKey, explicitAgentId, sessionId) {
    if (isInternalSystemSession(sessionKey, sessionId)) return false;
    return agentAllowed(sessionKey, explicitAgentId);
  }

  function agentAllowed(sessionKey, explicitAgentId) {
    if (!cfg.agents) return true;
    const agentId = extractAgentId(sessionKey, explicitAgentId);
    return Boolean(agentId && cfg.agents.has(agentId));
  }

  // Compacted sessions an internal run (memory flush, dreaming) may be working on, newest last:
  // Map<sessionId, {agent, summary, boundary, fp}>, fp = looseFingerprint of the messages before the boundary.
  const compactedParents = new Map();
  const internalLogged = new Set();
  const MAX_PARENTS = 64;
  const MAX_OFFSET = 3;

  function registerParent(sessionId, sessionKey, summary, boundary, messages) {
    if (!cfg.compactInternalRuns || !sessionId || typeof summary !== "string" || !summary) return;
    if (!Number.isInteger(boundary) || boundary <= 0 || boundary > messages.length) return;
    const old = compactedParents.get(sessionId);
    if (old && old.summary === summary && old.boundary === boundary) return;
    compactedParents.delete(sessionId);
    compactedParents.set(sessionId, {
      agent: extractAgentId(sessionKey) ?? null, summary, boundary, fp: looseFingerprint(messages, 0, boundary),
    });
    if (compactedParents.size > MAX_PARENTS) compactedParents.delete(compactedParents.keys().next().value);
  }

  // An internal run gets the compacted view of the session whose history it carries, or passes through.
  function internalView(params) {
    const { sessionId, sessionKey, messages } = params;
    const fullMessages = Array.isArray(messages) ? messages : [];
    const pass = { messages: fullMessages, estimatedTokens: 0 };
    if (!cfg.compactInternalRuns || !agentAllowed(sessionKey) || fullMessages.length === 0) return pass;
    const { standardMessages, indexMap } = extractStandardMessages(fullMessages);
    const agent = extractAgentId(sessionKey) ?? null;
    const once = (line) => {
      const k = `${sessionId}|${line.split(" ")[0]}`;
      if (internalLogged.has(k)) return;
      internalLogged.add(k);
      if (internalLogged.size > 1000) internalLogged.delete(internalLogged.values().next().value);
      log.info(line);
    };
    const cands = [...compactedParents.entries()].reverse().filter(([, p]) => p.agent === agent);
    for (const [parentId, p] of cands) {
      for (let off = 0; off <= MAX_OFFSET && off + p.boundary <= standardMessages.length; off++) {
        if (looseFingerprint(standardMessages, off, off + p.boundary) !== p.fp) continue;
        const startOrig = off < indexMap.length ? indexMap[off] : fullMessages.length;
        const cut = off + p.boundary;
        const origBoundary = cut < indexMap.length ? indexMap[cut] : fullMessages.length;
        const assembled = [
          ...fullMessages.slice(0, startOrig),
          { role: "user", content: [{ type: "text", text: p.summary }] },
          ...fullMessages.slice(origBoundary),
        ];
        const estimatedTokens = estimateTokensRough(assembled);
        once(`internal-run view session=${sessionId} sessionKey=${sessionKey ?? "none"} parent=${parentId} ` +
          `offset=${off} boundary=${p.boundary}/${standardMessages.length} assembled=${assembled.length} ` +
          `estimatedTokens=${estimatedTokens} before=${estimateTokensRough(fullMessages)}`);
        return { messages: assembled, estimatedTokens };
      }
    }
    once(`internal-run passthrough session=${sessionId} sessionKey=${sessionKey ?? "none"} ` +
      `reason=${cands.length ? "no_match" : "no_compacted_parent"} candidates=${cands.length} messages=${standardMessages.length}`);
    return pass;
  }

  function triggerBackgroundEmbed(sessionId, messages, source) {
    if (!sessionId || !Array.isArray(messages) || messages.length === 0) return;
    void client
      .embedTurn({ session: sessionId, messages }, { timeoutMs: cfg.embedTimeoutMs })
      .then((res) => {
        log.info(
          `POST /embed-turn 200 (${source}) session=${sessionId} turns=${res?.turns ?? "?"} ` +
            `newly_embedded=${res?.newly_embedded ?? "?"}`,
        );
      })
      .catch((err) => {
        log.warn(`POST /embed-turn (${source}) failed (ignored) session=${sessionId}: ${err?.message ?? err}`);
      });
  }

  // Map<sessionId, promptTokens when a compaction ran>, until the first count after it: that count may still be
  // the pre-compaction size, so it does not start a new request.
  const budgetCompactedAt = new Map();
  const requestingNow = new Set();
  const lastPromptTokens = new Map();
  // Map<sessionId, plugin's estimate of the messages it last returned> and Map<sessionId, measured overhead>:
  // the host's provider count minus that estimate is the part of the prompt the plugin does not see (system
  // prompt, tool definitions). Logged only; nothing decides on it.
  const lastEstimate = new Map();
  // results of the passthrough path: their estimate is the rough character count of a view whose tool payloads
  // it can overstate about twofold, so overhead readings paired with it run low; such an estimate is not used
  // for readings
  const roughViews = new WeakSet();
  // sessions whose stored compaction was already looked up in this process (found or not)
  const restoreChecked = new Set();

  async function restoreFromDisk(sessionId, standardMessages) {
    if (!stateStore || !sessionId || restoreChecked.has(sessionId)) return null;
    restoreChecked.add(sessionId);
    if (restoreChecked.size > 2000) restoreChecked.delete(restoreChecked.values().next().value);
    let rec;
    try {
      rec = await stateStore.get(sessionId);
    } catch (err) {
      log.warn(`stored compaction unreadable session=${sessionId}: ${err?.message ?? err}`);
      return null;
    }
    if (!rec) return null;
    const ageS = Math.max(0, Math.round((Date.now() - (rec.at ?? Date.now())) / 1000));
    if (rec.boundary > standardMessages.length) {
      log.info(`stored compaction not used session=${sessionId} reason=fewer_messages boundary=${rec.boundary} messages=${standardMessages.length}`);
      return null;
    }
    if (messagesFingerprint(standardMessages, rec.boundary) !== rec.fp) {
      log.info(`stored compaction not used session=${sessionId} reason=prefix_changed boundary=${rec.boundary} messages=${standardMessages.length}`);
      return null;
    }
    log.info(`stored compaction found session=${sessionId} boundary=${rec.boundary}/${standardMessages.length} age_s=${ageS}`);
    // in-process: right after a restart the core may still be loading; re-seeding needs it
    if (typeof client.waitReady === "function" && !(await client.waitReady(RESTORE_WAIT_MS))) {
      log.warn(`stored compaction not used session=${sessionId} reason=not_loaded`);
      restoreChecked.delete(sessionId);
      return null;
    }
    return rec;
  }

  function persistCompaction(sessionId, summary, boundary, messages) {
    if (!stateStore || !sessionId) return;
    const t0 = Date.now();
    stateStore.put(sessionId, { summary, boundary, messages }).then(
      (bytes) => log.info(`compaction stored session=${sessionId} boundary=${boundary}/${messages.length} bytes=${bytes} ms=${Date.now() - t0}`),
      (err) => log.warn(`compaction not stored session=${sessionId}: ${err?.message ?? err}`),
    );
  }
  const promptOverhead = new Map();
  // Map<sessionId, {n, min}>: how many overhead readings the session has had and the lowest one. One reading
  // (provider count minus the plugin's last estimate) can pair a mid-turn provider count, which includes that
  // turn's tool results, with a turn-start estimate, so single readings run far too high. Sizing uses the lowest
  // reading of the session (since the last restart); readings against a passthrough view's rough estimate are not
  // taken (they run low), so one reading is enough; a sliding window of recent readings would lose the one
  // accurate reading in a long single-turn tool loop. A reading at or above window - reserve is not used.
  const overheadSamples = new Map();
  const warnedOverheadBand = new Set();
  function addOverheadSample(sessionId, v) {
    const prev = overheadSamples.get(sessionId);
    remember(overheadSamples, sessionId, { n: (prev?.n ?? 0) + 1, min: Math.min(prev?.min ?? Infinity, v) });
  }
  function sizingOverhead(sessionId, window, reserve) {
    const s = overheadSamples.get(sessionId);
    if (!s || s.n < 1) return undefined;
    const v = s.min;
    if (v >= Math.max(0, window - reserve)) {
      warnOnce(warnedOverheadBand, sessionId,
        `overhead reading not used session=${sessionId} overhead=${v} window=${window} reserve=${reserve}: ` +
          `not below the usable window; configured sizes kept`);
      return undefined;
    }
    return v;
  }
  // Map<sessionId, {window, reserve, limit, agentId}> from the host's last budget, so compact() can size the
  // summary and the kept tail to the room the fixed prompt overhead leaves.
  const sessionCtx = new Map();
  const hostHistoryBudget = new Map();
  // Map<sessionId, prompt tokens>: a compaction left the prompt at or above the limit (the fixed overhead leaves
  // too little room); no new request until the prompt has grown by NO_ROOM_GROWTH past this value.
  const settledAt = new Map();
  const warnedNoRoom = new Set();
  const warnedOverhead = new Set();
  const growthStep = (window, reserve) => Math.max(1024, Math.floor(0.05 * Math.max(0, window - reserve)));
  const warnOnce = (set, sessionId, msg) => {
    if (set.has(sessionId)) return;
    set.add(sessionId);
    if (set.size > 500) set.delete(set.values().next().value);
    log.warn(msg);
  };

  // Tail and summary sizes for one compaction. When the history room (limit minus the fixed overhead) is small,
  // at most half of it, so the compacted prompt lands well below the limit and the session has room to grow; the
  // tail gets up to 60% of that. Large rooms, or unknown window or overhead: the configured values, unchanged.
  // Only windows whose usable part (window - reserve) is at most SMALL_WINDOW are sized automatically; larger
  // ones always keep the configured values, whatever the overhead readings say.
  const SMALL_ROOM = 65536;
  const SMALL_WINDOW = 131072;
  function compactionSizes(sessionId, agentId, overhead) {
    const s = settingsFor(cfg, agentId);
    const ctx = sessionCtx.get(sessionId);
    const small = cfg.autoSizeSmallWindows === true && ctx && ctx.window - ctx.reserve <= SMALL_WINDOW;
    const room = small && Number.isFinite(overhead) && overhead >= 0 ? Math.max(0, ctx.limit - overhead) : Infinity;
    if (!(room < SMALL_ROOM)) {
      return { keep: s.keepRecentTokens, cap: s.summaryMaxTokens, scaled: false };
    }
    const target = Math.floor(room * 0.5);
    const keep = Math.min(s.keepRecentTokens, Math.floor(target * 0.6));
    const roomCap = Math.max(300, target - keep);
    const cap = s.summaryMaxTokens > 0 ? Math.min(s.summaryMaxTokens, roomCap) : roomCap;
    return { keep, cap, scaled: true, room, target, limit: ctx.limit, window: ctx.window, reserve: ctx.reserve };
  }
  const remember = (m, k, v) => {
    m.delete(k);
    m.set(k, v);
    if (m.size > 500) m.delete(m.keys().next().value);
  };

  function wantsCompaction(params) {
    const b = params?.budget;
    const sessionId = params?.sessionId;
    const agentId = extractAgentId(params?.sessionKey);
    const share = settingsFor(cfg, agentId).requestCompactionAt;
    if (!share || !sessionId || !b || b.compactionDeclined === true) return false;
    const window = Number(b.contextWindowTokens);
    const reserve = Number(b.reserveTokens) || 0;
    const tokens = Number(b.promptTokens);
    if (!Number.isFinite(window) || window <= 0 || !Number.isFinite(tokens)) return false;
    lastPromptTokens.set(sessionId, tokens);
    if (lastPromptTokens.size > 500) lastPromptTokens.delete(lastPromptTokens.keys().next().value);
    // the host's own budget for the assembled history (usable window, calibrated on the last request, minus its
    // estimate of system prompt, tools and pending messages); logged only
    const hostBudget = Number(params?.tokenBudget);
    if (Number.isFinite(hostBudget) && hostBudget > 0) remember(hostHistoryBudget, sessionId, Math.floor(hostBudget));
    else hostHistoryBudget.delete(sessionId);
    const est = lastEstimate.get(sessionId);
    if (b.source === "provider_context_usage" && Number.isFinite(est) && est > 0 && tokens > est) {
      remember(promptOverhead, sessionId, Math.round(tokens - est));
      addOverheadSample(sessionId, Math.round(tokens - est));
    }
    const limit = Math.floor((window - reserve) * share);
    remember(sessionCtx, sessionId, { window, reserve, limit, agentId });
    const overhead = sizingOverhead(sessionId, window, reserve);
    if (cfg.autoSizeSmallWindows === true && Number.isFinite(overhead) && overhead > 0.7 * (window - reserve)) {
      warnOnce(warnedOverhead, sessionId,
        `overhead takes most of the window session=${sessionId} agent=${agentId ?? "?"} overhead=${overhead} ` +
          `window=${window} reserve=${reserve}: little room is left for history, so compaction runs often; ` +
            `shorten the system prompt or tools, or use a larger window`);
    }
    // After a compaction the first count may still be the pre-compaction one, so it never starts a request; it is
    // only the starting point. A count under the limit ends the wait; otherwise the wait follows the lowest count
    // seen and ends once the prompt has grown by growthStep past it, whatever the size before the compaction was.
    const after = budgetCompactedAt.get(sessionId);
    let settled = settledAt.get(sessionId);
    const first = after !== undefined;
    if (first) {
      budgetCompactedAt.delete(sessionId);
      settled = tokens;
    }
    if (settled !== undefined) {
      if (tokens < limit) {
        settledAt.delete(sessionId);
      } else if (tokens < settled + growthStep(window, reserve)) {
        remember(settledAt, sessionId, Math.min(settled, tokens));
        // a first count at or above the old size may be the stale one: no warning about it
        if (!first || tokens < after) {
          warnOnce(warnedNoRoom, sessionId,
            `overhead leaves no room session=${sessionId} agent=${agentId ?? "?"} prompt_after=${tokens} limit=${limit} ` +
              `overhead=${overhead ?? "?"}: no new compaction request until the prompt grows by ${growthStep(window, reserve)}`);
        }
        return false;
      } else {
        settledAt.delete(sessionId);
      }
    }
    const want = tokens >= limit;
    if (want !== requestingNow.has(sessionId)) {
      if (want) {
        requestingNow.add(sessionId);
        log.info(
          `requesting compaction session=${sessionId} sessionKey=${params?.sessionKey ?? "none"} ` +
            `promptTokens=${tokens} limit=${limit} ` +
            `window=${window} reserve=${reserve} source=${b.source ?? "?"}` +
            (promptOverhead.has(sessionId) ? ` overhead=${promptOverhead.get(sessionId)}` : "") +
            (hostHistoryBudget.has(sessionId) ? ` host_history_budget=${hostHistoryBudget.get(sessionId)}` : ""),
        );
      } else {
        requestingNow.delete(sessionId);
      }
    }
    return want;
  }

  // The running turn, which OpenClaw 2026.12.25+ hands to assemble() after the history (activeTurnProjection).
  const turns = createActiveTurns();
  // A mid-turn compaction asked for by the plugin costs a notes run and a restart of the attempt, so older history
  // is compacted that way only when that frees at least this share of the usable window; otherwise the running
  // turn's own results are shortened in place.
  const HISTORY_WORTH = 0.1;

  // history: what the host sent before the turn; view: what goes out for it; active: the running turn as sent.
  // Returns the turn to send, and the prompt size after shortening when something was shortened now.
  function projectTurn(params, view, active) {
    const { sessionId, budget } = params;
    const state = turns.peek(sessionId);
    const s = settingsFor(cfg, extractAgentId(params.sessionKey));
    let out = turns.apply(sessionId, active).map((m) =>
      // the host accepts only block lists as tool result content
      m?.role === "toolResult" && typeof m.content === "string" ? { ...m, content: [{ type: "text", text: m.content }] } : m);
    const histEst = estimateView(view);
    const tokens = turns.measure(sessionId, [...view, ...out], histEst, budget);
    state.tokens = tokens;
    state.active = active;
    const window = Number(budget.contextWindowTokens);
    const usable = window - (Number(budget.reserveTokens) || 0);
    const pending = state.pending;
    state.pending = null;
    let after = null;
    if (Number.isFinite(window) && usable > 0) {
      const limit = s.requestCompactionAt ? Math.floor(usable * s.requestCompactionAt) : usable;
      const target = turns.target(limit);
      const tail = isAlreadyAssembled(view, sessionCache.get(sessionId)) ? estimateView(view.slice(1)) : histEst;
      const historyFirst = s.requestCompactionAt > 0 && budget.compactionDeclined !== true &&
        tail * state.scale - s.keepRecentTokens >= HISTORY_WORTH * usable;
      const reason = pending && tokens > target ? "refused"
        : tokens >= usable ? "window"
          : tokens >= limit && !historyFirst ? "limit" : null;
      if (reason) {
        const need = tokens - target;
        const hard = reason !== "limit";
        let plan = turns.plan(sessionId, out, { need, keep: s.keepRecentTokens });
        if (hard && tokens - plan.saved >= limit) plan = turns.plan(sessionId, out, { need, keep: 0, hard: true });
        // small savings are not worth a re-read of the chat while there is still room
        if (plan.picks.length && (hard || plan.saved >= growthStep(window, window - usable))) {
          const tools = params.availableTools;
          const canRecall = tools instanceof Set ? tools.has("recall_turns") : Array.isArray(tools) && tools.includes("recall_turns");
          turns.shorten(sessionId, sessionCache.get(sessionId)?.messages ?? [], active, plan.picks, canRecall);
          out = turns.apply(sessionId, out);
          after = Math.max(0, tokens - plan.saved);
          log.info(
            `active-turn shortened session=${sessionId} sessionKey=${params.sessionKey ?? "none"} reason=${reason} ` +
              `results=${plan.picks.length}/${active.filter((m) => m?.role === "toolResult").length} tokens=${tokens} ` +
              `after_est=${after} limit=${limit} target=${target} scale=${state.scale.toFixed(2)}`,
          );
        } else {
          log.info(
            `active-turn nothing to shorten session=${sessionId} reason=${reason} tokens=${tokens} limit=${limit} ` +
              `possible=${plan.saved}`,
          );
        }
      }
    }
    if (state.recallStale) {
      // recall_turns has to find the full results while the turn is still running
      state.recallStale = false;
      triggerBackgroundEmbed(sessionId, sessionMessages(sessionId), "active-turn");
    }
    return { messages: out, after };
  }

  // the session's full messages: the history before the turn and, while results of it are shortened, the turn
  function sessionMessages(sessionId) {
    const cached = sessionCache.get(sessionId)?.messages;
    const state = turns.peek(sessionId);
    if (!state?.active || !state.short.size) return cached;
    return [...(cached ?? []), ...extractStandardMessages(state.active).standardMessages];
  }

  const engine = {
    info: {
      id: "compact-321",
      name: "3-2-1 Compact Context Engine",
      version: "2.5.0",
      ownsCompaction: true,
      activeTurnProjection: "tool-results",
      transcriptSemantics: {
        currentTurnFence: "before-current-turn-entry-v1",
        turnAdvancementIdempotency: "atomic-idempotent-v1",
      },
    },

    getCachedMessages(sessionId) {
      return sessionMessages(sessionId);
    },

    async ingest({ sessionId, sessionKey, message }) {
      if (!isAgentManaged(sessionKey, undefined, sessionId)) {
        return { ingested: false };
      }
      if (sessionId && message) {
        const cached = sessionCache.get(sessionId);
        if (cached) {
          setCachedSession(sessionId, {
            ...cached,
            messages: [...cached.messages, message],
          });
        }
      }
      return { ingested: true };
    },

    async ingestBatch({ sessionId, sessionKey, messages }) {
      if (!isAgentManaged(sessionKey, undefined, sessionId)) {
        return { ingestedCount: 0 };
      }
      const list = Array.isArray(messages) ? messages : [];
      if (sessionId && list.length > 0) {
        const cached = sessionCache.get(sessionId);
        if (cached) {
          setCachedSession(sessionId, {
            ...cached,
            messages: [...cached.messages, ...list],
          });
        }
      }
      return { ingestedCount: list.length };
    },

    async assemble(params) {
      const { sessionId, sessionKey } = params ?? {};
      if (!isAgentManaged(sessionKey, undefined, sessionId)) {
        const res = await engine.assembleView(params);
        if (!isInternalSystemSession(sessionKey, sessionId) || !agentAllowed(sessionKey)) return res;
        const messages = turns.applyForAgent(extractAgentId(sessionKey), res.messages);
        return messages === res.messages ? res : { ...res, messages };
      }
      const all = Array.isArray(params.messages) ? params.messages : [];
      // Only a mid-turn call carries a budget, and only a durable turn (which also passes the prompt) is
      // delimited by the host; anything else is history as before.
      const midTurn = Boolean(sessionId && params.budget && params.prompt !== undefined);
      if (sessionId && !params.budget) turns.turnStart(sessionId, extractAgentId(sessionKey), all);
      const start = midTurn ? turns.startOf(sessionId, all) : all.length;
      const history = start < all.length ? all.slice(0, start) : params.messages;
      const full = Array.isArray(history) ? turns.restore(sessionId, history) : history;
      const res = await engine.assembleView(full === params.messages ? params : { ...params, messages: full });
      const view = turns.apply(sessionId, res.messages);
      const turn = start < all.length ? projectTurn(params, view, all.slice(start)) : null;

      const want = wantsCompaction(turn?.after != null
        ? { ...params, budget: { ...params.budget, promptTokens: turn.after, source: "active_turn_shortened" } }
        : params);
      if (sessionId && res && roughViews.has(res)) {
        lastEstimate.delete(sessionId);
      } else if (sessionId && Number.isFinite(res?.estimatedTokens) && res.estimatedTokens > 0) {
        remember(lastEstimate, sessionId, res.estimatedTokens);
      }
      const out = turn
        ? { ...res, messages: [...view, ...turn.messages], estimatedTokens: Math.round(estimateView([...view, ...turn.messages])) }
        : view === res.messages ? res : { ...res, messages: view, estimatedTokens: Math.round(estimateView(view)) };
      return want ? { ...out, requestCompaction: true } : out;
    },

    async assembleView(params) {
      const { sessionId, sessionKey, messages, availableTools } = params;
      const fullMessages = Array.isArray(messages) ? messages : [];

      if (isInternalSystemSession(sessionKey, sessionId)) return internalView(params);
      if (!isAgentManaged(sessionKey, undefined, sessionId)) {
        return { messages: fullMessages, estimatedTokens: 0 };
      }

      const { standardMessages, indexMap } = extractStandardMessages(fullMessages);
      const prev = sessionCache.get(sessionId);

      if (isAlreadyAssembled(standardMessages, prev)) {
        const hasRecallTool =
          availableTools instanceof Set
            ? availableTools.has("recall_turns")
            : Array.isArray(availableTools) && availableTools.includes("recall_turns");
        const estimatedTokens = estimateTokensRough(fullMessages);
        log.info(
          `assemble passthrough (already compacted view) session=${sessionId} ` +
            `messages=${standardMessages.length} total=${fullMessages.length} estimatedTokens=${estimatedTokens}`,
        );
        const view = {
          messages: fullMessages,
          estimatedTokens,
          ...(hasRecallTool ? { systemPromptAddition: RECALL_SYSTEM_PROMPT_ADDITION } : {}),
        };
        roughViews.add(view);
        return view;
      }

      try {
        const probe = sessionId ? probeState.get(sessionId) : undefined;
        if (probe && !probe.assembleChecked) {
          let equal = 0;
          let different = 0;
          let missing = 0;
          let firstDiff = null;
          for (let k = 0; k < probe.inflight.length; k += 1) {
            const idx = probe.baseLen + k;
            if (idx >= standardMessages.length) {
              missing += 1;
              continue;
            }
            if (safeJsonStringify(probe.inflight[k]) === safeJsonStringify(standardMessages[idx])) {
              equal += 1;
            } else {
              different += 1;
              if (!firstDiff) {
                firstDiff = {
                  idx,
                  role: standardMessages[idx]?.role ?? probe.inflight[k]?.role ?? "unknown",
                  paths: diffKeyPaths(probe.inflight[k], standardMessages[idx]),
                };
              }
            }
          }
          const diffPart = firstDiff
            ? ` first_diff_idx=${firstDiff.idx} role=${firstDiff.role} diff_keys=[${firstDiff.paths.join(",")}]`
            : "";
          log.info(
            `probe assemble session=${sessionId} base=${probe.baseLen} inflight=${probe.inflight.length} ` +
              `assemble_len=${standardMessages.length} equal=${equal} different=${different} missing=${missing}${diffPart}`,
          );
          probe.assembleChecked = true;
          if (probe.inflight.length > 0 && standardMessages.length <= probe.baseLen) {
            log.info(
              `probe aborted session=${sessionId} base=${probe.baseLen} inflight=${probe.inflight.length} ` +
                `next_assemble_len=${standardMessages.length} rolled_back=true`,
            );
            probeState.delete(sessionId);
          }
        } else if (probe && probe.assembleChecked && !probe.committed) {
          log.info(
            `probe aborted session=${sessionId} base=${probe.baseLen} inflight=${probe.inflight.length} ` +
              `next_assemble_len=${standardMessages.length} rolled_back=${standardMessages.length <= probe.baseLen}`,
          );
          probeState.delete(sessionId);
        }
      } catch (probeErr) {
        log.warn(`probe assemble error (ignored): ${probeErr?.message ?? probeErr}`);
      }

      const shouldEmbed = prev?.lastEmbeddedLen !== standardMessages.length;
      let keptSummaryText = prev?.lastSummaryText ?? null;
      let keptSummaryBoundary = prev?.lastSummaryBoundary ?? null;
      if (!keptSummaryText && standardMessages.length > 0) {
        const rec = await restoreFromDisk(sessionId, standardMessages);
        if (rec) {
          keptSummaryText = rec.summary;
          keptSummaryBoundary = rec.boundary;
        }
      }
      setCachedSession(sessionId, {
        messages: standardMessages,
        fromAssemble: true,
        lastSummaryText: keptSummaryText,
        lastSummaryBoundary: keptSummaryBoundary,
        lastEmbeddedLen: prev?.lastEmbeddedLen ?? null,
      });

      if (!sessionId || standardMessages.length === 0) {
        log.info(
          `assemble skipped (empty history) session=${sessionId ?? "none"} total=${fullMessages.length}`,
        );
        return { messages: fullMessages, estimatedTokens: 0 };
      }

      try {
        let res = await client.assemble(
          { session: sessionId, messages: standardMessages },
          { timeoutMs: cfg.assembleTimeoutMs },
        );

        if (
          res?.compacted !== true &&
          typeof keptSummaryText === "string" &&
          keptSummaryText.length > 0 &&
          Number.isInteger(keptSummaryBoundary) &&
          keptSummaryBoundary > 0
        ) {
          try {
            const seedRes = await client.seed(
              {
                session: sessionId,
                messages: standardMessages,
                summary: keptSummaryText,
                boundary: keptSummaryBoundary,
              },
              { timeoutMs: cfg.assembleTimeoutMs },
            );
            if (seedRes?.seeded === true) {
              log.info(`reseeded session=${sessionId} (cut ${seedRes.cut})`);
              res = await client.assemble(
                { session: sessionId, messages: standardMessages },
                { timeoutMs: cfg.assembleTimeoutMs },
              );
            } else if (seedRes?.seeded === false) {
              keptSummaryText = null;
              keptSummaryBoundary = null;
              setCachedSession(sessionId, {
                messages: standardMessages,
                fromAssemble: true,
                lastSummaryText: null,
                lastSummaryBoundary: null,
                lastEmbeddedLen: prev?.lastEmbeddedLen ?? null,
              });
            }
          } catch (seedErr) {
            log.warn(`POST /seed failed (continuing uncompacted) session=${sessionId}: ${seedErr?.message ?? seedErr}`);
          }
        }

        if (shouldEmbed) {
          setCachedSession(sessionId, {
            messages: standardMessages,
            fromAssemble: true,
            lastSummaryText:
              res?.compacted === true && typeof res.summary === "string" && res.summary.length > 0
                ? res.summary
                : keptSummaryText,
            lastSummaryBoundary:
              res?.compacted === true && Number.isInteger(res.boundary) && res.boundary > 0
                ? res.boundary
                : keptSummaryBoundary,
            lastEmbeddedLen: standardMessages.length,
          });
          triggerBackgroundEmbed(sessionId, standardMessages, "assemble");
        }

        if (
          res?.compacted === true &&
          typeof res.summary === "string" &&
          res.summary.length > 0 &&
          Number.isInteger(res.boundary) &&
          res.boundary > 0 &&
          res.boundary <= standardMessages.length
        ) {
          setCachedSession(sessionId, {
            messages: standardMessages,
            fromAssemble: true,
            lastSummaryText: res.summary,
            lastSummaryBoundary: res.boundary,
            lastEmbeddedLen: shouldEmbed ? standardMessages.length : (prev?.lastEmbeddedLen ?? null),
          });
          registerParent(sessionId, sessionKey, res.summary, res.boundary, standardMessages);

          const origBoundary =
            res.boundary < indexMap.length ? indexMap[res.boundary] : fullMessages.length;

          const assembledMessages = [
            { role: "user", content: [{ type: "text", text: res.summary }] },
            ...fullMessages.slice(origBoundary),
          ];

          const estimatedTokens =
            typeof res.estimated_tokens === "number" && Number.isFinite(res.estimated_tokens)
              ? Math.max(0, Math.floor(res.estimated_tokens))
              : estimateTokensRough(assembledMessages);

          const hasRecallTool =
            availableTools instanceof Set
              ? availableTools.has("recall_turns")
              : Array.isArray(availableTools) && availableTools.includes("recall_turns");

          log.info(
            `POST /assemble 200 session=${sessionId} compacted=true ` +
              `boundary=${res.boundary}/${standardMessages.length} origBoundary=${origBoundary}/${fullMessages.length} ` +
              `assembled=${assembledMessages.length} estimatedTokens=${estimatedTokens} recallHint=${hasRecallTool}`,
          );

          return {
            messages: assembledMessages,
            estimatedTokens,
            ...(hasRecallTool ? { systemPromptAddition: RECALL_SYSTEM_PROMPT_ADDITION } : {}),
          };
        }

        const estimatedTokens =
          typeof res?.estimated_tokens === "number" && Number.isFinite(res.estimated_tokens)
            ? Math.max(0, Math.floor(res.estimated_tokens))
            : 0;
        log.info(
          `POST /assemble 200 session=${sessionId} compacted=false ` +
            `messages=${standardMessages.length} total=${fullMessages.length} estimatedTokens=${estimatedTokens}`,
        );
        return { messages: fullMessages, estimatedTokens };
      } catch (err) {
        log.warn(`POST /assemble failed (passing through unchanged) session=${sessionId}: ${err?.message ?? err}`);
        return { messages: fullMessages, estimatedTokens: 0 };
      }
    },

    async commitTurn(params) {
      const { advancementKey, sessionId, sessionKey, messages } = params;
      if (markCommittedKey(advancementKey)) {
        return { status: "duplicate" };
      }
      if (!isAgentManaged(sessionKey, params?.sessionTarget?.agentId, sessionId) || !sessionId) {
        return { status: "committed" };
      }

      const turnMessages = Array.isArray(messages) ? messages : [];
      const filteredTurnMessages = extractStandardMessages(turnMessages).standardMessages;

      try {
        const probe = probeState.get(sessionId);
        if (probe) {
          probe.committed = true;
          log.info(
            `probe commitTurn session=${sessionId} committed=true filtered_turn_messages=${filteredTurnMessages.length} ` +
              `probed_inflight=${probe.inflight.length} assemble_checked=${probe.assembleChecked}`,
          );
          probeState.delete(sessionId);
        }
      } catch (probeErr) {
        log.warn(`probe commitTurn error (ignored): ${probeErr?.message ?? probeErr}`);
      }
      const cached = sessionCache.get(sessionId);
      let fullMessages;
      let fromAssemble = false;

      if (cached?.fromAssemble && Array.isArray(cached.messages) && cached.messages.length > 0) {
        // Preserve the post-pipeline sanitized prefix captured by assemble() and
        // append only the filtered new turn messages so manual /compact stays
        // aligned with the next assemble().
        fullMessages = [...cached.messages, ...filteredTurnMessages];
        fromAssemble = true;
      } else if (typeof readFullTranscript === "function") {
        try {
          const loaded = await readFullTranscript(params);
          if (Array.isArray(loaded) && loaded.length > 0) {
            fullMessages = loaded;
          }
        } catch (err) {
          log.warn(`commitTurn transcript read failed (using cache): ${err?.message ?? err}`);
        }
      }

      if (!fullMessages) {
        fullMessages = cached?.messages
          ? [...cached.messages, ...filteredTurnMessages]
          : filteredTurnMessages;
      }

      fullMessages = extractStandardMessages(fullMessages).standardMessages;

      turns.turnEnd(sessionId, fullMessages.slice(cached?.lastSummaryBoundary ?? 0));
      if (fullMessages.length > 0) {
        setCachedSession(sessionId, {
          messages: fullMessages,
          fromAssemble,
          lastSummaryText: cached?.lastSummaryText ?? null,
          lastSummaryBoundary: cached?.lastSummaryBoundary ?? null,
          lastEmbeddedLen: fullMessages.length,
        });
        // Fire-and-forget: embed new turns off the agent path.
        triggerBackgroundEmbed(sessionId, fullMessages, "commitTurn");
      }

      return { status: "committed" };
    },

    async afterTurn() {
      // Intentionally a no-op: OpenClaw passes post-assembly `agent.messages` to
      // `afterTurn`, so embedding is handled exclusively in `commitTurn` from
      // the real persisted transcript.
    },

    async compact(params) {
      const {
        sessionId,
        sessionKey,
        agentId,
        force,
        currentTokenCount,
        abortSignal,
      } = params;

      // any compaction, also one the host starts for an overflow: the host's next count is still the
      // pre-compaction one and must not look like a new request
      if (sessionId) {
        requestingNow.delete(sessionId);
        const seen = lastPromptTokens.get(sessionId);
        const t = Number(currentTokenCount);
        const at = Number.isFinite(seen) ? seen : Number.isFinite(t) && t > 0 ? t : undefined;
        if (at !== undefined) budgetCompactedAt.set(sessionId, at);
      }

      if (!isAgentManaged(sessionKey, agentId, sessionId)) {
        if (typeof delegateCompaction === "function") {
          return delegateCompaction(params);
        }
        return { ok: true, compacted: false, reason: "agent not managed by compact-321" };
      }

      // A compaction inside a run whose turn the host keeps out of the history: the summary may cover the history
      // only (a cut inside the turn would be dropped on the next assemble), the turn's results are shortened there.
      const running = params.reason === "budget" || params.reason === "overflow" ? turns.peek(sessionId) : undefined;
      const activeTurn = running?.active ?? null;
      let canShorten = false;
      if (activeTurn) {
        canShorten = turns.plan(sessionId, activeTurn, { need: 1, keep: 0, hard: true }).picks.length > 0;
        running.recallStale = running.short.size > 0; // the core is about to see the history alone
        if (canShorten && params.reason === "overflow") {
          const t = Math.max(Number(currentTokenCount) || 0, running.tokens || 0);
          running.pending = { tokens: t, est: running.estAll };
        }
      }
      const shortenOnly = () => {
        if (!canShorten) return { ok: true, compacted: false, reason: "nothing left to compact in this turn" };
        const t = Math.max(Number(currentTokenCount) || 0, running.tokens || 0);
        running.pending = { tokens: t, est: running.estAll };
        const limit = sessionCtx.get(sessionId)?.limit;
        const tokensAfter = Number.isFinite(limit) ? Math.min(t, turns.target(limit)) : t;
        log.info(`compact session=${sessionId} history=nothing_to_compact active_turn=shorten_next tokens=${t}`);
        return {
          ok: true,
          compacted: true,
          result: {
            summary: "Older tool results of the running turn are shortened; no history was summarised.",
            tokensBefore: t,
            tokensAfter,
            details: { activeTurn: true },
          },
        };
      };

      const cached = sessionCache.get(sessionId);
      if (activeTurn && !(cached?.messages?.length > 0)) {
        budgetCompactedAt.delete(sessionId);
        return shortenOnly();
      }
      const probeCachedMessages = Array.isArray(cached?.messages) ? cached.messages.slice() : [];
      const probeCachedFromAssemble = Boolean(cached?.fromAssemble);
      let fullMessages;
      let fromAssemble = false;

      if (cached?.fromAssemble && Array.isArray(cached.messages) && cached.messages.length > 0) {
        // Prefer the post-pipeline view captured by assemble() so overflow
        // retries and active sessions send the exact same message list and
        // turn count that the next assemble() will send.
        fullMessages = extractStandardMessages(cached.messages).standardMessages;
        fromAssemble = true;
      } else if (typeof readFullTranscript === "function") {
        try {
          const loaded = extractStandardMessages(await readFullTranscript(params)).standardMessages;
          if (loaded.length > 0) {
            fullMessages = loaded;
            setCachedSession(sessionId, {
              messages: fullMessages,
              fromAssemble: false,
              lastSummaryText: cached?.lastSummaryText ?? null,
              lastSummaryBoundary: cached?.lastSummaryBoundary ?? null,
              lastEmbeddedLen: cached?.lastEmbeddedLen ?? null,
            });
          }
        } catch (err) {
          log.warn(`compact transcript read failed (falling back to cache): ${err?.message ?? err}`);
        }
      }

      if (!Array.isArray(fullMessages) || fullMessages.length === 0) {
        fullMessages = extractStandardMessages(cached?.messages).standardMessages;
      }

      if (!Array.isArray(fullMessages) || fullMessages.length === 0) {
        return {
          ok: true,
          compacted: false,
          reason: "no session messages available for compact-321",
        };
      }

      const cachedMessages = fullMessages;
      let compactMessages = cachedMessages;
      let inflightMessages = [];
      let inflightTokens = 0;
      let inflightReadMs = 0;
      const inFlightActive =
        cfg.compactInFlight === true && !activeTurn && fromAssemble && typeof readFullTranscript === "function";

      if (inFlightActive) {
        const readStart = performance.now();
        try {
          const rawFresh = await readWithTimeout(
            () => readFullTranscript(params),
            inFlightReadTimeoutMs,
          );
          inflightReadMs = Math.round(performance.now() - readStart);
          const freshStandard = extractStandardMessages(rawFresh).standardMessages;
          const normalizedFresh = normalizeFreshMessagesForAssemble(freshStandard, cachedMessages);

          let firstMismatch = -1;
          if (normalizedFresh.length < cachedMessages.length) {
            firstMismatch = normalizedFresh.length;
          } else {
            for (let i = 0; i < cachedMessages.length; i += 1) {
              if (!messagesMatchForPrefix(cachedMessages[i], normalizedFresh[i])) {
                firstMismatch = i;
                break;
              }
            }
          }

          if (firstMismatch >= 0) {
            log.warn(`inflight skipped reason=prefix idx=${firstMismatch}`);
          } else {
            const inflightRaw = normalizedFresh.slice(cachedMessages.length);
            inflightMessages = trimTrailingUnmatchedToolCalls(inflightRaw);
            inflightTokens = estimateTokensRough(inflightMessages);
            if (inflightMessages.length > 0) {
              compactMessages = [...cachedMessages, ...inflightMessages];
            }
          }
        } catch (err) {
          inflightReadMs = Math.round(performance.now() - readStart);
          const reason = err?.code === "INFLIGHT_READ_TIMEOUT" ? "timeout" : "read_error";
          log.warn(
            `inflight skipped reason=${reason} read_ms=${inflightReadMs}: ${err?.message ?? err}`,
          );
        }
      }

      const tokensBefore =
        typeof currentTokenCount === "number" && Number.isFinite(currentTokenCount)
          ? Math.floor(currentTokenCount)
          : estimateTokensRough(compactMessages);

      // the part of the prompt the plugin does not see (system prompt, tools): the robust reading (lowest recent
      // one), or none; no estimate from currentTokenCount, which carries the same mid-turn mismatch
      const ctxForSizing = sessionCtx.get(sessionId);
      const overhead = ctxForSizing ? sizingOverhead(sessionId, ctxForSizing.window, ctxForSizing.reserve) : undefined;
      const compactAgent = extractAgentId(sessionKey, agentId);
      const sizes = compactionSizes(sessionId, compactAgent, overhead);
      if (sizes.scaled) {
        log.info(
          `room session=${sessionId} agent=${compactAgent ?? "?"} window=${sizes.window} reserve=${sizes.reserve} ` +
            `limit=${sizes.limit} overhead=${overhead} history_room=${sizes.room} keep=${sizes.keep} summary_cap=${sizes.cap}`,
        );
      }

      const compactT0 = Date.now();
      try {
        const res = await client.compact(
          {
            session: sessionId,
            messages: compactMessages,
            keep_recent_tokens: sizes.keep,
            focus: cfg.focus,
            ...(sizes.cap > 0 ? { summary_budget_tokens: sizes.cap } : {}),
            ...(force === true ? { force: true } : {}),
          },
          { timeoutMs: cfg.compactTimeoutMs, signal: abortSignal },
        );

        if (
          !res ||
          !Number.isInteger(res.boundary) ||
          res.boundary <= 0 ||
          typeof res.summary !== "string" ||
          !res.summary.trim()
        ) {
          log.info(
            `POST /compact 200 session=${sessionId} compacted=false ` +
              `messages=${compactMessages.length} force=${force === true} reason=too_little_history`,
          );
          // nothing was compacted, so the prompt will not shrink: do not wait for it to (that would block requests)
          budgetCompactedAt.delete(sessionId);
          if (inFlightActive) {
            log.info(
              `inflight used=${inflightMessages.length} tokens=${inflightTokens} ` +
                `cached=${cachedMessages.length} boundary=0 in_inflight=false read_ms=${inflightReadMs}`,
            );
          }
          if (activeTurn) return shortenOnly();
          await runCompactProbe({
            sessionId,
            params,
            cachedMessages: probeCachedMessages,
            cachedFromAssemble: probeCachedFromAssemble,
          });
          return {
            ok: true,
            compacted: false,
            reason: "too little history to compact",
          };
        }

        persistCompaction(sessionId, res.summary, res.boundary, compactMessages);
        registerParent(sessionId, sessionKey, res.summary, res.boundary, compactMessages);
        setCachedSession(sessionId, {
          messages: cachedMessages,
          fromAssemble,
          lastSummaryText: res.summary,
          lastSummaryBoundary: res.boundary,
          lastEmbeddedLen:
            inflightMessages.length > 0
              ? (cached?.lastEmbeddedLen ?? cachedMessages.length)
              : cachedMessages.length,
        });

        const tokensAfter =
          typeof res.estimated_tokens === "number" && Number.isFinite(res.estimated_tokens)
            ? Math.max(0, Math.floor(res.estimated_tokens))
            : estimateTokensRough([
                { role: "user", content: [{ type: "text", text: res.summary }] },
                ...compactMessages.slice(res.boundary),
              ]);

        log.info(
          `POST /compact 200 session=${sessionId} compacted=true ` +
            `boundary=${res.boundary}/${compactMessages.length} ` +
            `tokensBefore=${tokensBefore} tokensAfter=${tokensAfter} force=${force === true}`,
        );
        log.info(compactStatsLine(sessionId, sessionKey, Date.now() - compactT0, compactMessages.length, res.stats, {
          summaryCap: sizes.cap, overhead: promptOverhead.get(sessionId), tokensAfter,
          sizingOverhead: sizes.scaled && Number.isFinite(overhead) ? overhead : undefined,
          hostBudget: hostHistoryBudget.get(sessionId),
        }));
        const ctxNow = sessionCtx.get(sessionId);
        if (sizes.scaled && ctxNow && Number.isFinite(overhead) && overhead + tokensAfter >= ctxNow.limit) {
          // the compacted prompt is still over the limit: do not ask again until the history has grown
          remember(settledAt, sessionId, overhead + tokensAfter);
          warnOnce(warnedNoRoom, sessionId,
            `overhead leaves no room session=${sessionId} agent=${compactAgent ?? "?"} overhead=${overhead} ` +
              `limit=${ctxNow.limit} prompt_after_est=${overhead + tokensAfter}: no new compaction request until the ` +
              `prompt grows by ${growthStep(ctxNow.window, ctxNow.reserve)}`);
        }
        if (inFlightActive) {
          const inInflight = inflightMessages.length > 0 && res.boundary >= cachedMessages.length;
          log.info(
            `inflight used=${inflightMessages.length} tokens=${inflightTokens} ` +
              `cached=${cachedMessages.length} boundary=${res.boundary} ` +
              `in_inflight=${inInflight} read_ms=${inflightReadMs}`,
          );
        }

        if (!activeTurn) {
          await runCompactProbe({
            sessionId,
            params,
            cachedMessages: probeCachedMessages,
            cachedFromAssemble: probeCachedFromAssemble,
          });
        }

        return {
          ok: true,
          compacted: true,
          result: {
            summary: res.summary,
            tokensBefore,
            tokensAfter,
            details: {
              boundary: res.boundary,
              stats: res.stats ?? null,
            },
          },
        };
      } catch (err) {
        if (abortSignal?.aborted) {
          throw err;
        }
        log.warn(`POST /compact failed session=${sessionId}: ${err?.message ?? err}`);
        budgetCompactedAt.delete(sessionId);
        await runCompactProbe({
          sessionId,
          params,
          cachedMessages: probeCachedMessages,
          cachedFromAssemble: probeCachedFromAssemble,
        });
        if (cfg.fallbackToRuntimeCompaction && typeof delegateCompaction === "function") {
          log.warn(`falling back to built-in OpenClaw compaction for session=${sessionId}`);
          return delegateCompaction(params);
        }
        return {
          ok: false,
          compacted: false,
          reason: `compact-321 sidecar failed: ${err?.message ?? err}`,
        };
      }
    },
  };
  return engine;
}

import { messagesFingerprint, looseFingerprint } from "./state-store.js";
import { extractAgentId, isInternalSystemSession } from "./config.js";
import { isExcludedTranscriptArtifact } from "./transcript.js";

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

  // Map<sessionId, promptTokens when a budget compaction ran>: no new request until the prompt has shrunk,
  // so a request is not repeated while the host still reports the pre-compaction size.
  const budgetCompactedAt = new Map();
  const requestingNow = new Set();
  const lastPromptTokens = new Map();
  // Map<sessionId, plugin's estimate of the messages it last returned> and Map<sessionId, measured overhead>:
  // the host's provider count minus that estimate is the part of the prompt the plugin does not see (system
  // prompt, tool definitions). Logged only; nothing decides on it.
  const lastEstimate = new Map();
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
  const remember = (m, k, v) => {
    m.delete(k);
    m.set(k, v);
    if (m.size > 500) m.delete(m.keys().next().value);
  };

  function wantsCompaction(params) {
    const share = cfg.requestCompactionAt;
    const b = params?.budget;
    const sessionId = params?.sessionId;
    if (!share || !sessionId || !b || b.compactionDeclined === true) return false;
    const window = Number(b.contextWindowTokens);
    const reserve = Number(b.reserveTokens) || 0;
    const tokens = Number(b.promptTokens);
    if (!Number.isFinite(window) || window <= 0 || !Number.isFinite(tokens)) return false;
    lastPromptTokens.set(sessionId, tokens);
    if (lastPromptTokens.size > 500) lastPromptTokens.delete(lastPromptTokens.keys().next().value);
    const est = lastEstimate.get(sessionId);
    if (b.source === "provider_context_usage" && Number.isFinite(est) && est > 0 && tokens > est) {
      remember(promptOverhead, sessionId, Math.round(tokens - est));
    }
    const limit = Math.floor((window - reserve) * share);
    const after = budgetCompactedAt.get(sessionId);
    if (after !== undefined) {
      if (tokens >= after) return false;
      budgetCompactedAt.delete(sessionId);
    }
    const want = tokens >= limit;
    if (want !== requestingNow.has(sessionId)) {
      if (want) {
        requestingNow.add(sessionId);
        log.info(
          `requesting compaction session=${sessionId} sessionKey=${params?.sessionKey ?? "none"} ` +
            `promptTokens=${tokens} limit=${limit} ` +
            `window=${window} reserve=${reserve} source=${b.source ?? "?"}` +
            (promptOverhead.has(sessionId) ? ` overhead=${promptOverhead.get(sessionId)}` : ""),
        );
      } else {
        requestingNow.delete(sessionId);
      }
    }
    return want;
  }

  const engine = {
    info: {
      id: "compact-321",
      name: "3-2-1 Compact Context Engine",
      version: "2.3.2",
      ownsCompaction: true,
      transcriptSemantics: {
        currentTurnFence: "before-current-turn-entry-v1",
        turnAdvancementIdempotency: "atomic-idempotent-v1",
      },
    },

    getCachedMessages(sessionId) {
      return sessionCache.get(sessionId)?.messages;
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
      const res = await engine.assembleView(params);
      if (!isAgentManaged(params?.sessionKey, undefined, params?.sessionId)) return res;
      const want = wantsCompaction(params);
      if (params?.sessionId && Number.isFinite(res?.estimatedTokens) && res.estimatedTokens > 0) {
        remember(lastEstimate, params.sessionId, res.estimatedTokens);
      }
      return want ? { ...res, requestCompaction: true } : res;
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
        return {
          messages: fullMessages,
          estimatedTokens,
          ...(hasRecallTool ? { systemPromptAddition: RECALL_SYSTEM_PROMPT_ADDITION } : {}),
        };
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

      if (params?.reason === "budget" && sessionId) {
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

      const cached = sessionCache.get(sessionId);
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
        cfg.compactInFlight === true && fromAssemble && typeof readFullTranscript === "function";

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

      const compactT0 = Date.now();
      try {
        const res = await client.compact(
          {
            session: sessionId,
            messages: compactMessages,
            keep_recent_tokens: cfg.keepRecentTokens,
            focus: cfg.focus,
            ...(cfg.summaryMaxTokens > 0 ? { summary_budget_tokens: cfg.summaryMaxTokens } : {}),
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
          if (inFlightActive) {
            log.info(
              `inflight used=${inflightMessages.length} tokens=${inflightTokens} ` +
                `cached=${cachedMessages.length} boundary=0 in_inflight=false read_ms=${inflightReadMs}`,
            );
          }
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
          summaryCap: cfg.summaryMaxTokens, overhead: promptOverhead.get(sessionId), tokensAfter,
        }));
        if (inFlightActive) {
          const inInflight = inflightMessages.length > 0 && res.boundary >= cachedMessages.length;
          log.info(
            `inflight used=${inflightMessages.length} tokens=${inflightTokens} ` +
              `cached=${cachedMessages.length} boundary=${res.boundary} ` +
              `in_inflight=${inInflight} read_ms=${inflightReadMs}`,
          );
        }

        await runCompactProbe({
          sessionId,
          params,
          cachedMessages: probeCachedMessages,
          cachedFromAssemble: probeCachedFromAssemble,
        });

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

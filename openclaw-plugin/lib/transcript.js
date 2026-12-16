/**
 * Transcript reader helpers for OpenClaw 2026.12.3.
 *
 * Extracted into lib/ so they can be unit-tested independently of the gateway SDK.
 *
 * `projectActiveContextMessages(entries)` mirrors OpenClaw's `buildSessionContext()`
 * windowing: walks the active parentId chain from the leaf, locates the latest
 * `compaction` or `reset` boundary (and its `firstKeptEntryId`), emits the
 * `compactionSummary` message first when the boundary is a compaction, and then
 * emits visible standard messages (`user`, `assistant`, `toolResult`) from
 * `firstKeptIndex` onward so `compact()` and `commitTurn()` send the exact same
 * active-context prefix that `assemble()` receives.
 */

const ACTIVE_MESSAGE_ROLES = new Set(["user", "assistant", "toolResult"]);

function hasAssistantTextOrToolCall(msg) {
  if (!msg || typeof msg !== "object") return false;
  if (typeof msg.content === "string") {
    return msg.content.trim().length > 0;
  }
  if (Array.isArray(msg.content)) {
    for (const block of msg.content) {
      if (!block || typeof block !== "object") continue;
      if (block.type === "toolCall") return true;
      if (block.type === "text" && typeof block.text === "string" && block.text.trim().length > 0) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Returns true for transcript artifact assistant messages that OpenClaw's
 * pre-assemble replay sanitization drops (`delivery-mirror` rows and empty
 * `error`/`aborted` assistant stubs). Filtering these identically in
 * `projectActiveContextMessages()`, `commitTurn()`, and `extractStandardMessages()`
 * keeps turn counts aligned between `/compact` and `/assemble`.
 */
export function isExcludedTranscriptArtifact(msg) {
  if (!msg || typeof msg !== "object") return true;
  if (msg.role === "assistant") {
    if (msg.model === "delivery-mirror") return true;
    if (
      (msg.stopReason === "error" || msg.stopReason === "aborted") &&
      !hasAssistantTextOrToolCall(msg)
    ) {
      return true;
    }
  }
  return false;
}

function walkActiveEntryChain(entries) {
  if (!Array.isArray(entries) || entries.length === 0) return [];
  const byId = new Map();
  for (const e of entries) {
    if (e && typeof e === "object" && typeof e.id === "string" && e.id.length > 0) {
      byId.set(e.id, e);
    }
  }
  const leaf = entries.at(-1);
  if (!leaf || typeof leaf.id !== "string" || byId.size === 0) {
    return entries;
  }
  const chain = [];
  const seen = new Set();
  let cur = leaf;
  while (cur && typeof cur.id === "string" && !seen.has(cur.id)) {
    seen.add(cur.id);
    chain.push(cur);
    cur = typeof cur.parentId === "string" ? byId.get(cur.parentId) : undefined;
  }
  chain.reverse();
  return chain;
}

export function projectActiveContextMessages(entries) {
  const chain = walkActiveEntryChain(entries);
  if (chain.length === 0) return [];

  let boundaryIndex = -1;
  for (let i = chain.length - 1; i >= 0; i -= 1) {
    const t = chain[i]?.type;
    if (t === "reset" || t === "compaction") {
      boundaryIndex = i;
      break;
    }
  }

  let firstKeptIndex = boundaryIndex;
  if (boundaryIndex >= 0 && typeof chain[boundaryIndex]?.firstKeptEntryId === "string") {
    const keptId = chain[boundaryIndex].firstKeptEntryId;
    const idx = chain.findIndex((e) => e?.id === keptId);
    if (idx >= 0 && idx < boundaryIndex) {
      firstKeptIndex = idx;
    }
  }

  const out = [];
  const boundary = boundaryIndex >= 0 ? chain[boundaryIndex] : null;
  if (
    boundary &&
    boundary.type === "compaction" &&
    typeof boundary.summary === "string" &&
    boundary.summary.length > 0
  ) {
    out.push({
      role: "compactionSummary",
      summary: boundary.summary,
      ...(typeof boundary.tokensBefore === "number" ? { tokensBefore: boundary.tokensBefore } : {}),
      ...(boundary.timestamp !== undefined ? { timestamp: boundary.timestamp } : {}),
    });
  }

  for (let i = 0; i < chain.length; i += 1) {
    if (i === boundaryIndex) continue;
    if (boundaryIndex >= 0 && i < firstKeptIndex) continue;
    const entry = chain[i];
    if (entry?.type !== "message" || !entry.message || typeof entry.message !== "object") {
      continue;
    }
    const msg = entry.message;
    if (msg.excludeFromContext === true) continue;
    if (!ACTIVE_MESSAGE_ROLES.has(msg.role)) continue;
    if (isExcludedTranscriptArtifact(msg)) continue;
    out.push(msg);
  }

  return out;
}

function buildTranscriptScope(params) {
  const target = params?.sessionTarget;
  const sessionId = target?.sessionId ?? params?.sessionId;
  if (!sessionId) return null;
  return {
    ...(target?.agentId ?? params?.agentId ? { agentId: target?.agentId ?? params?.agentId } : {}),
    sessionId,
    ...(target?.sessionKey ?? params?.sessionKey
      ? { sessionKey: target?.sessionKey ?? params?.sessionKey }
      : {}),
    ...(target?.storePath ? { storePath: target.storePath } : {}),
  };
}

export async function readActiveTranscriptWith(readEventsFn, params, fallbackReadDeltaFn) {
  const scope = buildTranscriptScope(params);
  if (!scope) return [];

  if (typeof readEventsFn === "function") {
    try {
      const events = await readEventsFn(scope);
      if (Array.isArray(events)) {
        return projectActiveContextMessages(events);
      }
    } catch {
      // Fall through to visible-message delta reader if raw events read is unavailable.
    }
  }

  if (typeof fallbackReadDeltaFn === "function") {
    return readVisibleTranscriptWith(fallbackReadDeltaFn, params);
  }
  return [];
}

export async function readVisibleTranscriptWith(readDeltaFn, params) {
  const scope = buildTranscriptScope(params);
  if (!scope) return [];

  const messages = [];
  let cursor;
  let maxBytes = 2 * 1024 * 1024;
  let resetRetries = 0;
  const maxPages = 128;

  for (let page = 0; page < maxPages; page += 1) {
    const res = await readDeltaFn({
      ...scope,
      start: "transcript",
      maxMessages: 200,
      maxBytes,
      ...(cursor !== undefined ? { cursor } : {}),
    });
    if (!res) break;

    if (res.kind === "reset") {
      if (resetRetries >= 1 || !res.cursor) break;
      resetRetries += 1;
      messages.length = 0;
      cursor = res.cursor;
      continue;
    }

    if (res.kind !== "page") break;

    const entries = Array.isArray(res.entries) ? res.entries : [];
    if (
      entries.length === 0 &&
      typeof res.requiredBytes === "number" &&
      res.requiredBytes > maxBytes
    ) {
      maxBytes = res.requiredBytes + 65536;
      continue;
    }

    for (const entry of entries) {
      const msg = entry?.message ?? entry;
      if (msg) messages.push(msg);
    }

    if (!res.hasMore || !res.cursor || res.cursor === cursor) break;
    cursor = res.cursor;
  }

  return messages;
}

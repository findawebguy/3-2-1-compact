// 2.5.0: the running turn (info.activeTurnProjection: "tool-results").
//
// Since OpenClaw 2026.12.25 a mid-turn assemble() receives the history followed by the running turn, and may
// change only the content of the running turn's tool results. This module finds where the running turn starts,
// decides when results have to be shortened, and returns the same short bytes for a result ever after.
//
// The compaction core never sees a shortened result: messages are restored to their originals before they
// reach it, so embeddings, boundaries, fingerprints and recall_turns work on the full text.
import { toTurns } from "./core/convert.js";
import { fromJs } from "./core/pyjson.js";

const CHARS_PER_TOKEN = 3.6;
const IMAGE_CHARS = 5400; // about 1,500 tokens; never the length of the base64 data
const HEAD_CHARS = 400;
const TAIL_CHARS = 200;
const LONG_RESULT = 1200; // above: head and tail stay; below: only the marker
const MIN_RESULT = 400; // shorter results are left alone, the marker would not save anything
const TARGET_SHARE = 0.6; // shorten in one go down to this share of the limit: every round costs one re-read
const MIN_SCALE = 0.7;
const MAX_SCALE = 4;
const SCALE_MIN_EST = 2000;
const MAX_SESSIONS = 64;
const MAX_ORIGINAL_CHARS = 64 * 2 ** 20;

const isText = (b) => b && typeof b === "object" && b.type === "text" && typeof b.text === "string";
const isImage = (b) => b && typeof b === "object" && (b.type === "image" || b.type === "image_url" || b.type === "input_image");
const blocksOf = (content) =>
  Array.isArray(content) ? content : typeof content === "string" ? [{ type: "text", text: content }] : [];

function blockChars(b) {
  if (typeof b === "string") return b.length;
  if (isText(b)) return b.text.length;
  if (isImage(b)) return IMAGE_CHARS;
  if (b && b.type === "thinking") return typeof b.thinking === "string" ? b.thinking.length : 0;
  try {
    return JSON.stringify(b)?.length ?? 0;
  } catch {
    return 0;
  }
}

const contentChars = (content) => blocksOf(content).reduce((n, b) => n + blockChars(b), 0);

/** Rough size in tokens; a picture counts as a fixed amount. */
export function estimateView(messages, end = messages.length) {
  let chars = 0;
  for (let i = 0; i < end; i += 1) chars += contentChars(messages[i]?.content) + 20;
  return chars / CHARS_PER_TOKEN;
}

// The host's own identity of a tool result: call id plus timestamp. Call ids alone may repeat.
function resultKey(m) {
  if (m?.role !== "toolResult" || typeof m.toolCallId !== "string" || !m.toolCallId) return null;
  if (typeof m.timestamp !== "number" && typeof m.timestamp !== "string") return null;
  return `${m.toolCallId}|${m.timestamp}`;
}

function sameContent(a, b) {
  if (a === b) return true;
  const x = blocksOf(a);
  return x.length === b.length && x.every((v, i) => isText(v) && v.text === b[i].text);
}

// no half surrogate pair at a cut
const headOf = (s, n) => s.slice(0, n).replace(/[\uD800-\uDBFF]$/, "");
const tailOf = (s, n) => s.slice(-n).replace(/^[\uDC00-\uDFFF]/, "");

/** The short form of one tool result: always one text block. */
export function shortContent(content, turnId = null) {
  const blocks = blocksOf(content);
  const text = blocks.filter(isText).map((b) => b.text).join("\n");
  const images = blocks.filter(isImage).length;
  const long = text.length > LONG_RESULT;
  const left = long ? text.length - HEAD_CHARS - TAIL_CHARS : text.length;
  const what = [
    ...(text.length ? [`${left} of ${text.length} characters`] : []),
    ...(images ? [`${images} picture${images > 1 ? "s" : ""}`] : []),
  ].join(" and ") || "the content";
  const recall = text.length && Number.isInteger(turnId) ? ` recall_turns ids=[${turnId}] returns the text${text.length > 20000 ? " (up to 20,000 characters)" : ""}.` : "";
  const marker = `[Shortened by 3-2-1-compact to save space: ${what} left out here.${recall}` +
    `${images ? " Pictures cannot be recalled." : ""}]`;
  return [{ type: "text", text: long ? `${headOf(text, HEAD_CHARS)}\n${marker}\n${tailOf(text, TAIL_CHARS)}` : marker }];
}

export function createActiveTurns() {
  // Map<sessionId, state>, least recently used first
  const sessions = new Map();

  function stateOf(sessionId) {
    let s = sessions.get(sessionId);
    if (!s) {
      s = { agent: null, known: null, active: null, short: new Map(), chars: 0,
        base: null, last: null, scale: 1, histEst: null, estAll: 0, pending: null, recallStale: false };
    }
    sessions.delete(sessionId);
    sessions.set(sessionId, s);
    const total = () => [...sessions.values()].reduce((n, v) => n + v.chars, 0);
    while (sessions.size > 1 && (sessions.size > MAX_SESSIONS || total() > MAX_ORIGINAL_CHARS)) {
      sessions.delete(sessions.keys().next().value);
    }
    return s;
  }

  function mapResults(messages, entryOf, contentOf) {
    let out = null;
    for (let i = 0; i < messages.length; i += 1) {
      const key = resultKey(messages[i]);
      const e = key && entryOf(key);
      if (!e) continue;
      const content = contentOf(e, messages[i].content);
      if (content === messages[i].content) continue;
      out ??= messages.slice();
      out[i] = { ...messages[i], content };
    }
    return out ?? messages;
  }

  return {
    peek: (sessionId) => sessions.get(sessionId),

    /** A turn starts (or continues after a compaction): the user messages seen now are not the running turn. */
    turnStart(sessionId, agent, history) {
      const s = stateOf(sessionId);
      s.agent = agent ?? null;
      s.active = null;
      s.known = new Set(history.filter((m) => m?.role === "user" && m.idempotencyKey).map((m) => m.idempotencyKey));
    },

    /** Index of the first message of the running turn, or messages.length when there is none. */
    startOf(sessionId, messages) {
      const known = sessions.get(sessionId)?.known;
      const isNew = (m) => m?.role === "user" && typeof m.idempotencyKey === "string" && m.idempotencyKey;
      let start = known
        ? messages.findIndex((m) => isNew(m) && !known.has(m.idempotencyKey))
        : messages.findLastIndex(isNew);
      if (start < 0) return messages.length;
      while (start > 0 && messages[start - 1]?.role === "custom") start -= 1;
      return start;
    },

    /** Short results back to their originals (same array when there are none). */
    restore(sessionId, messages) {
      const short = sessions.get(sessionId)?.short;
      if (!short?.size) return messages;
      return mapResults(messages, (k) => short.get(k), (e, c) => (sameContent(c, e.short) ? e.original : c));
    },

    /** The stored short form of every result that has one (same array when there are none). */
    apply(sessionId, messages) {
      const short = sessions.get(sessionId)?.short;
      if (!short?.size) return messages;
      return mapResults(messages, (k) => short.get(k), (e, c) => (sameContent(c, e.short) ? c : e.short));
    },

    /** For an internal run (memory flush), which carries the history of another session of the agent. */
    applyForAgent(agent, messages) {
      const maps = [...sessions.values()].filter((s) => s.short.size && s.agent === (agent ?? null)).map((s) => s.short);
      if (!maps.length) return messages;
      const find = (k) => maps.find((m) => m.has(k))?.get(k);
      return mapResults(messages, find, (e, c) => (sameContent(c, e.short) ? c : e.short));
    },

    /**
     * How large the next prompt is, in the provider's tokens. The host's count is right for a fresh
     * measurement, but it is the old size right after the view shrank, and it prices added text by a rough rule
     * that runs up to three times low on dense numbers. `scale` corrects that from the measurements themselves.
     */
    measure(sessionId, view, histEst, budget) {
      const s = stateOf(sessionId);
      if (s.histEst !== null && Math.abs(s.histEst - histEst) > 1) s.base = null;
      s.histEst = histEst;
      const all = estimateView(view);
      const host = Number(budget?.promptTokens);
      const m = budget?.source === "provider_context_usage" ? Number(budget?.measuredTokens) : NaN;
      let tokens = host;
      if (Number.isFinite(m) && m > 0 && m !== s.last?.measured) {
        const est = estimateView(view, view.findLastIndex((x) => x?.role === "assistant") + 1);
        if (!s.base) s.base = { measured: m, est };
        else if (est - s.base.est >= SCALE_MIN_EST && m > s.base.measured) {
          s.scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, (m - s.base.measured) / (est - s.base.est)));
        }
        s.last = { measured: m, est };
        tokens = Math.max(host, m + s.scale * (all - est));
      } else if (s.last && (Number.isFinite(m) || budget?.source !== "provider_context_usage")) {
        // the same measurement as before, or none: go on from the last one by what the view gained or lost
        tokens = s.last.measured + s.scale * (all - s.last.est);
      }
      if (s.pending) {
        // a request was refused at this size; the host may only have a rough estimate of the retry
        const refused = s.pending.tokens - s.scale * (s.pending.est - all);
        if (Number.isFinite(refused)) tokens = Math.max(tokens, refused);
      }
      s.estAll = all;
      return Math.max(0, Math.round(tokens));
    },

    /**
     * Which results of the running turn to shorten, oldest first, until `need` tokens are saved. The newest
     * results stay complete: always those the model has not seen yet, and `keep` tokens before them unless
     * `hard`.
     */
    plan(sessionId, active, { need, keep, hard = false }) {
      const s = stateOf(sessionId);
      const unseen = active.findLastIndex((m) => m?.role === "assistant");
      const cost = (m) => (contentChars(m.content) / CHARS_PER_TOKEN) * s.scale;
      const seen = [];
      for (let i = 0; i < unseen; i += 1) if (active[i]?.role === "toolResult") seen.push(i);
      let end = seen.length;
      if (!hard) {
        let used = active.slice(unseen + 1).reduce((n, m) => n + (m?.role === "toolResult" ? cost(m) : 0), 0);
        while (end > 0 && used + cost(active[seen[end - 1]]) <= keep) used += cost(active[seen[(end -= 1)]]);
      }
      const picks = [];
      let saved = 0;
      for (const i of seen.slice(0, end)) {
        if (saved >= need) break;
        const m = active[i];
        const key = resultKey(m);
        const chars = contentChars(m.content);
        if (!key || s.short.has(key) || chars < MIN_RESULT) continue;
        const gain = ((chars - contentChars(shortContent(m.content, 9999))) / CHARS_PER_TOKEN) * s.scale;
        if (gain <= 0) continue;
        picks.push(i);
        saved += gain;
      }
      return { picks, saved: Math.round(saved) };
    },

    /** Shorten the picked results. `history` holds the full messages before the turn, for the recall ids. */
    shorten(sessionId, history, active, picks, canRecall) {
      const s = stateOf(sessionId);
      const turnOf = new Map();
      if (canRecall) {
        try {
          for (const t of toTurns(fromJs([...history, ...active]))) for (const i of t.msgs) turnOf.set(i, t.id);
        } catch {
          // no ids then; the results can still be found by topic
        }
      }
      for (const i of picks) {
        const original = active[i].content;
        s.short.set(resultKey(active[i]), {
          original, short: shortContent(original, turnOf.get(history.length + i) ?? null),
        });
        s.chars += contentChars(original);
      }
      s.base = null; // sizes before and after do not compare
      s.recallStale = true;
    },

    target: (limit) => Math.floor(limit * TARGET_SHARE),

    /** The turn is over: keep short forms only for results that are still sent. */
    turnEnd(sessionId, liveMessages) {
      const s = sessions.get(sessionId);
      if (!s) return;
      s.active = null;
      s.pending = null;
      if (!s.short.size) return;
      const live = new Set(liveMessages.map((m) => m?.toolCallId).filter(Boolean));
      for (const [k, e] of s.short) {
        if (live.has(k.slice(0, k.lastIndexOf("|")))) continue;
        s.short.delete(k);
        s.chars -= contentChars(e.original);
      }
    },
  };
}

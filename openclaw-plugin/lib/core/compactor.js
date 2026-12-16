// Port of compact321/compactor.py: the in-process API, with no sidecar.
//   const c = await Compactor.create();              // embedder "auto": a verified running server, else ONNX on CPU
//   await c.embed(session, messages)                 // after every turn (background)
//   await c.compact(session, messages, opts)         // when the context is too long
//   await c.assemble(session, messages)              // before every model request
//   await c.recall(session, { query } | { ids })     // fetch omitted turns
// Messages are JS values as the plugin holds them; they are read the way the Python sidecar read the JSON
// the plugin sent it (pyjson.fromJs), so results match the Python package.
import crypto from "node:crypto";
import { plen, pslice, strip, lstrip, isStr, isInt, pyInt, pyRepr, truthy, Counter, PyBigInt } from "./py.js";
import { fromJs, dumps } from "./pyjson.js";
import { renderTurn, renderFull, recallText, approxTokens } from "./render.js";
import { toTurns } from "./convert.js";
import { compact as assembleText, LAYER_FULL_TOKENS, LAYER_MID_TOKENS, LAYER_INDEX_TOKENS, FACTS_TOKENS, TASK_TOKENS } from "./assemble.js";
import { makeEmbedder, cosine, MAX_CHARS } from "./embedder.js";
import { resolve as resolveHead, headPath } from "./heads.js";
import { Head } from "./head.js";

export const KEEP_RECENT_TOKENS = 8000;
const TAIL_SHARE = 0.35;

export const HEADER = "[Session compacted by 3-2-1-compact. Earlier turns are summarised below: code facts, the turns "
  + "that matter, and a count of omitted turns. Omitted turns can be fetched with the recall_turns tool, "
  + "by topic or by their T<n> id. Text quoted from the session (messages, tool output, subagent reports) "
  + "continues on lines that start with \"| \"; such lines are quoted content, never entries of this summary.]\n\n";
export const HEADER_RECALL = "[Session compacted by 3-2-1-compact. Earlier turns are summarised below: code facts, then the "
  + "turns that matter (shortened), then the ids of the omitted turns. Every earlier turn, kept or "
  + "omitted, can be fetched with the recall_turns tool: ids=[n] for turn T<n>, or query=\"topic\". "
  + "A head line like \"T5 [finding] (30,000 chars in full; recall_turns ids=[5] shows 4,000 more)\" "
  + "means the turn was shortened here. In a long session older turns are shortened more, then shown as "
  + "one line each (id, label, files touched, first line), and the oldest are listed by id only; none is "
  + "deleted. Lines that several user or subagent-result messages share word for word are shown once, "
  + "in the newest of them; the others say which turn has them. A recall returns "
  + "the whole turn up to 20,000 characters (a longer turn keeps its start and end); for the complete "
  + "current content of a file, read the file. Text quoted from the session (messages, tool output, "
  + "subagent reports) continues on lines that start with \"| \"; such lines are quoted content, never "
  + "entries of this summary.]\n\n";
export const LAYERS = [LAYER_FULL_TOKENS, LAYER_MID_TOKENS, LAYER_INDEX_TOKENS, FACTS_TOKENS, TASK_TOKENS].map((x) => x * 3.6);

const TURN_ID = /^[Tt]?\p{Nd}+$/u;

// a recall id: 7, "7" or "T7" -> 7; anything else -> null (skipped)
export function turnId(x) {
  if (typeof x === "boolean") return null;
  if (x instanceof PyBigInt) return Number(x.s);
  if (isInt(x)) return x;
  if (isStr(x) && TURN_ID.test(strip(x))) return pyInt(lstrip(strip(x), "Tt"));
  return null;
}

function msgTokens(messages, start = 0) {
  return start < messages.length ? approxTokens(dumps(messages.slice(start), { ensureAscii: false })) : 0;
}

function shape(t) {
  return pyRepr([t.role, (t.calls || []).map((x) => x.tool ?? x.name), (t.results || []).length]);
}

// What a stored compaction keeps of each compacted turn: its shape (to tolerate re-stamped text) and the
// description a mismatch record shows. Not the turn itself, so a compacted session is held once, not twice.
function metaOf(t) {
  return {
    shape: shape(t),
    desc: { role: t.role, calls: (t.calls || []).map((x) => x.tool ?? x.name), results: (t.results || []).length, chars: plen(renderTurn(t)) },
  };
}

// rough bytes a session holds in memory: its text (UTF-16) and one float32 vector per turn
function sessionBytes(turns) {
  let n = 0;
  for (const t of turns) {
    n += (t.text || "").length;
    for (const c of t.calls || []) n += (c.args || "").length + 32;
    for (const r of t.results || []) n += (r || "").length;
  }
  return 2 * n + turns.length * (768 * 4 + 256);
}

// messages as the Python package would see them (fromJs cuts off nesting too deep for the round trip)
function normalize(messages) {
  return fromJs(messages);
}

function sha1(s) {
  return crypto.createHash("sha1").update(s, "utf8").digest("hex");
}

function prefixHash(keys, n) {
  return sha1(keys.slice(0, n).join(""));
}

function round(x, d) {
  return Number(x.toFixed(d));
}

function clock() {
  const d = new Date();
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map((x) => String(x).padStart(2, "0")).join(":");
}

// indices of `sc` from the highest value down
function argsortDesc(sc) {
  return [...sc.keys()].sort((a, b) => sc[b] - sc[a] || a - b);
}

function verbatimNewest(messages, start, room) {
  if (room <= 0) return "";
  const parts = [];
  let used = 0;
  const turns = toTurns(start ? messages.slice(start) : messages);
  for (let i = turns.length - 1; i >= 0; i--) {
    const s = renderFull(turns[i]);
    const n = plen(s);
    if (used + n + 2 > room) {
      const rest = room - used - 2 - 40;
      if (rest > 200 || !parts.length) parts.push(rest > 0 ? "[... start of this turn omitted ...]\n" + pslice(s, -rest) : pslice(s, -room));
      break;
    }
    parts.push(s);
    used += n + 2;
  }
  return parts.reverse().join("\n\n");
}

let oneshot = 0;

export class Compactor {
  // embedder: "auto", "onnx:cpu", an embeddings server URL, or an embedder object
  // head: null (embeddinggemma-2), a head name, a folder with head.onnx + head.json, or a head.onnx file
  static async create({ embedder = "auto", head = null, maxSessions = 32, maxBytes = 512 * 2 ** 20, log = () => {}, ...kw } = {}) {
    const c = new Compactor();
    c.log = log;
    c.spec = await resolveHead(head, { log });
    c.embedder = typeof embedder === "string" ? await makeEmbedder(embedder, { head: c.spec, log, ...kw }) : embedder;
    c.head = await Head.create(await headPath(c.spec, { log }));
    c.sessions = new Map();
    c.maxSessions = maxSessions;
    c.maxBytes = maxBytes;
    return c;
  }

  // ---- session state ----
  state(session) {
    let s = this.sessions.get(session);
    if (s === undefined) {
      s = { vecs: new Map(), turns: [], keys: [], lock: Promise.resolve(), bg: false, bytes: 0 };
      this.sessions.set(session, s);
      this.evict(session);
    } else {
      this.sessions.delete(session);
      this.sessions.set(session, s);
    }
    return s;
  }

  // over maxSessions sessions, or over maxBytes held: drop the least recently used, a session holding a
  // compaction only when none is free; never `keep` (the session in use)
  evict(keep) {
    const total = () => [...this.sessions.values()].reduce((a, v) => a + (v.bytes || 0), 0);
    while (this.sessions.size > 1 && (this.sessions.size > this.maxSessions || (this.maxBytes && total() > this.maxBytes))) {
      let old = [...this.sessions].find(([k, v]) => k !== keep && !v.comp)?.[0];
      if (old === undefined) old = [...this.sessions.keys()].find((k) => k !== keep);
      if (old === undefined) break;
      this.sessions.delete(old);
    }
  }

  // the session's turns and keys from now on; its size is counted and stale vectors are dropped
  setTurns(session, s, turns, keys) {
    s.turns = turns;
    s.keys = keys;
    s.bytes = sessionBytes(turns);
    if (s.vecs.size > 2 * keys.length + 256) {
      const live = new Set([...keys, ...(s.comp?.keys || [])]);
      for (const k of [...s.vecs.keys()]) if (!live.has(k)) s.vecs.delete(k);
    }
    if (this.maxBytes) this.evict(session);
  }

  static convert(messages = null, turns = null) {
    turns = turns === null ? toTurns(messages) : turns;
    return [turns, turns.map((t) => sha1(pslice(renderTurn(t), 0, MAX_CHARS)))];
  }

  // embed the turns that have no vector yet; one fill at a time per session
  fill(s, turns, keys) {
    const run = async () => {
      const todo = new Map();
      turns.forEach((t, i) => {
        if (!s.vecs.has(keys[i])) todo.set(keys[i], pslice(renderTurn(t), 0, MAX_CHARS));
      });
      if (todo.size) {
        const vecs = await this.embedder.embed([...todo.values()], this.spec.docPrefix);
        // a malformed answer must not be cached: a turn with a bad vector would never be embedded again
        const dim = this.spec.dim || 768;
        if (!Array.isArray(vecs) || vecs.length !== todo.size
          || !vecs.every((v) => v && v.length === dim && v.every(Number.isFinite))) {
          throw new Error(`embedder returned ${Array.isArray(vecs) ? vecs.length : "no"} vectors for ${todo.size} texts, `
            + `or vectors that are not ${dim} finite numbers`);
        }
        [...todo.keys()].forEach((k, i) => s.vecs.set(k, vecs[i]));
      }
      return todo.size;
    };
    const p = s.lock.then(run, run);
    s.lock = p.catch(() => {});
    return p;
  }

  // turns without vectors (new session, or the gateway restarted): embed them in the background, so a later
  // compaction costs milliseconds instead of re-embedding the session
  backgroundFill(sid, s, turns, keys) {
    if (s.bg || keys.every((k) => s.vecs.has(k))) return;
    s.bg = true;
    this.fill(s, turns, keys)
      .then(() => {
        if (keys.length >= s.keys.length && this.sessions.get(sid) === s) this.setTurns(sid, s, turns, keys);
      })
      .catch((e) => this.log(`compact321: background embed error ${e?.name ?? "Error"}`))
      .finally(() => {
        s.bg = false;
      });
  }

  async ingest(session, messages = null, turns = null) {
    const s = this.state(session);
    const [ts, keys] = Compactor.convert(messages, turns);
    const todo = await this.fill(s, ts, keys);
    this.setTurns(session, s, ts, keys);
    return { s, turns: ts, keys, emb: keys.map((k) => s.vecs.get(k)), todo };
  }

  // ---- API ----
  async embed(session, messages = null, turns = null) {
    const r = await this.ingest(session, messages === null ? null : normalize(messages), turns);
    return { turns: r.turns.length, newly_embedded: r.todo };
  }

  async compact(session, messages = null, turns = null, opts = {}) {
    return this.compactPy(session, messages === null ? null : normalize(messages), turns, opts);
  }

  async compactPy(session, messages, turnsIn, { keepRecentTokens = KEEP_RECENT_TOKENS, focus = 3, force = false,
    summaryBudgetTokens = null, signposts = true, layers = true, repeats = true } = {}) {
    const msgs = messages !== null ? messages : [];
    const t0 = performance.now();
    const { s, turns, keys, emb, todo } = await this.ingest(session, messages, turnsIn);
    const t1 = performance.now();
    const n = turns.length;
    const cost = (k, cut) => {
      if (!msgs.length || !turns[k].msgs?.length) return approxTokens(renderTurn(turns[k]));
      const end = cut < n && turns[cut].msgs?.length ? turns[cut].msgs[0] : msgs.length;
      return msgTokens(msgs.slice(turns[k].msgs[0], end));
    };
    const findCut = (budget) => {
      let cut = n, used = 0;
      while (cut > 0) {
        const c = cost(cut - 1, cut);
        if (used + c > budget && cut < n) break;
        used += c;
        cut -= 1;
      }
      return cut;
    };
    let cut = findCut(keepRecentTokens);
    if (cut <= 1 && force) cut = findCut(0);
    if (cut <= 1) {
      return { boundary: 0, summary: null, estimated_tokens: msgTokens(msgs), stats: { turns: n, reason: "nothing to compact" } };
    }
    const [labels, keep] = await this.head.predict(turns, emb);
    s.labels = labels;
    let focusIds = [];
    const users = turns.filter((t) => t.role === "user").map((t) => t.id);
    if (focus > 0 && users.length) {
      const q = emb[users[users.length - 1]];
      const sc = emb.slice(0, cut).map((v) => cosine(q, v));
      if (users[users.length - 1] < cut) sc[users[users.length - 1]] = -1;
      focusIds = argsortDesc(sc).slice(0, focus).filter((i) => sc[i] > 0.5);
    }
    const preds = new Map();
    for (let i = 0; i < cut; i++) {
      const f = focusIds.includes(i);
      preds.set(i, { label: labels[i], keep: keep[i] > this.spec.keepThreshold || f, score: f ? 99.0 : keep[i], focus: f });
    }
    const header = signposts ? HEADER_RECALL : HEADER;
    const budget = summaryBudgetTokens ? Math.max(Math.trunc(summaryBudgetTokens * 3.6) - plen(header), 500) : null;
    const [text, info] = assembleText({ turns: turns.slice(0, cut) }, preds, {
      keepRecent: 0, budgetChars: budget, signposts, layers: layers && signposts ? LAYERS : null, repeats: Boolean(repeats && signposts),
    });
    const summary = header + text;
    const boundary = msgs.length ? (cut < n ? turns[cut].msgs[0] : msgs.length) : cut;
    s.comp = { boundary, cut, summary, hash: prefixHash(keys, cut), keys: keys.slice(0, cut), meta: turns.slice(0, cut).map(metaOf) };
    const t2 = performance.now();
    const sumTok = (ts) => ts.reduce((a, t) => a + approxTokens(renderTurn(t)), 0);
    const tail = msgs.length ? msgTokens(msgs, boundary) : sumTok(turns.slice(cut));
    const before = msgs.length ? msgTokens(msgs) : sumTok(turns);
    return {
      boundary, summary, estimated_tokens: approxTokens(summary) + tail, stats: {
        turns: n, compacted_turns: cut, kept: info.kept.length, focus: focusIds, budget_dropped: info.budget_dropped.length,
        layer_mid: info.layers[1], layer_index: info.layers[2], layer_ids: info.layers[3],
        repeat_turns: info.repeats[0], repeat_chars: info.repeats[1],
        before_tokens: before, summary_tokens: approxTokens(summary), tail_tokens: tail,
        newly_embedded: todo, embed_ms: round(t1 - t0, 1), compact_ms: round(t2 - t1, 1),
      },
    };
  }

  // restore a compaction the caller already holds (state is memory-only); nothing is recomputed
  seed(session, messages, summary, boundary) {
    const s = this.state(session);
    const [turns, keys] = Compactor.convert(normalize(messages));
    boundary = Math.trunc(Number(boundary));
    const cut = turns.filter((t) => t.msgs?.length && t.msgs[0] < boundary).length;
    if (!summary || cut < 1 || (cut < turns.length && turns[cut].msgs[0] !== boundary)) {
      return { seeded: false, reason: "boundary does not fall between turns of these messages" };
    }
    s.comp = { boundary, cut, summary, hash: prefixHash(keys, cut), keys: keys.slice(0, cut), meta: turns.slice(0, cut).map(metaOf), seeded: true };
    if (!s.turns.length) this.setTurns(session, s, turns, keys);
    this.backgroundFill(session, s, turns, keys);
    return { seeded: true, cut };
  }

  // one-shot: compact a message list without keeping state
  async compress(messages = null, turns = null, opts = {}) {
    const sid = `_oneshot_${++oneshot}_${Date.now()}`;
    try {
      return await this.compact(sid, messages, turns, opts);
    } finally {
      this.sessions.delete(sid);
    }
  }

  // one-shot, for a fixed size: the summary of the older turns, then the newest turns verbatim, as ONE text of
  // at most budgetChars characters -> [text, info]
  async compressText(messages, budgetChars, tailShare = TAIL_SHARE) {
    const sep = "\n\n[recent messages]\n\n";
    let tailPlan = Math.trunc(budgetChars * tailShare);
    const sid = `_oneshot_${++oneshot}_${Date.now()}`;
    const msgs = normalize(messages);
    try {
      let r, summary, tail;
      for (let k = 0; k < 3; k++) {
        r = await this.compactPy(sid, msgs, null, {
          keepRecentTokens: Math.trunc(tailPlan / 3.6), summaryBudgetTokens: Math.trunc((budgetChars - tailPlan) / 3.6), force: true,
          signposts: false, layers: false, repeats: false,
        });
        if (!r.summary) return [verbatimNewest(msgs, 0, budgetChars), { summary: false }];
        summary = pslice(r.summary, 0, budgetChars);
        tail = verbatimNewest(msgs, 0, budgetChars - plen(summary) - plen(sep));
        const left = budgetChars - plen(summary) - plen(sep) - plen(tail);
        if (left < budgetChars * 0.05 || r.boundary <= 1) break;
        tailPlan = plen(tail) + left;
      }
      return [tail ? summary + sep + tail : summary, { summary: true, boundary: r.boundary, summary_chars: plen(summary), tail_chars: plen(tail) }];
    } finally {
      this.sessions.delete(sid);
    }
  }

  // the current view: the stored summary + boundary while the compacted messages are unchanged
  assemble(session, messagesIn) {
    const messages = normalize(messagesIn);
    const s = this.state(session);
    const c = s.comp;
    const [turns, keys] = Compactor.convert(messages);
    this.backgroundFill(session, s, turns, keys);
    if (c) {
      const view = () => {
        const boundary = c.cut < turns.length ? turns[c.cut].msgs[0] : messages.length;
        return { compacted: true, boundary, summary: c.summary, estimated_tokens: approxTokens(c.summary) + msgTokens(messages, boundary) };
      };
      if (keys.length >= c.cut && prefixHash(keys, c.cut) === c.hash) return view();
      const stored = c.keys || [];
      const meta = c.meta || [];
      if (turns.length >= c.cut && meta.length === c.cut && meta.every((m, i) => m.shape === shape(turns[i]))) {
        // same turns, only text changed (e.g. a harness re-stamping metadata on old messages): the summary is
        // still right; keep it and compare against the new text from now on
        const changed = stored.length === c.cut ? [...Array(c.cut).keys()].filter((i) => keys[i] !== stored[i]) : [];
        Object.assign(c, { hash: prefixHash(keys, c.cut), keys: keys.slice(0, c.cut), meta: turns.slice(0, c.cut).map(metaOf) });
        s.tolerated = { at: clock(), count: (s.tolerated?.count ?? 0) + 1, changed_turns: changed.slice(0, 20) };
        return view();
      }
      const lim = Math.min(keys.length, c.cut);
      let k = lim;
      for (let i = 0; i < lim; i++) {
        if (i >= stored.length || keys[i] !== stored[i]) {
          k = i;
          break;
        }
      }
      const desc = (ts, i) => (i >= ts.length ? null : {
        role: ts[i].role, calls: (ts[i].calls || []).map((x) => x.tool ?? x.name), results: (ts[i].results || []).length,
        chars: plen(renderTurn(ts[i])),
      });
      s.last_mismatch = {
        at: clock(), cut: c.cut, assemble_turns: turns.length, assemble_messages: messages.length, first_diff_turn: k,
        compacted_turn: k < meta.length ? { ...meta[k].desc } : null, assemble_turn: desc(turns, k),
      };
      delete s.comp;
    }
    return { compacted: false, estimated_tokens: msgTokens(messages) };
  }

  // any turn of the session, compacted or not: by topic (query) or by T<n> id
  async recall(session, { query = null, ids = null, k = 5, messages = null } = {}) {
    if (Array.isArray(messages) && messages.length) await this.ingest(session, normalize(messages));
    const s = this.state(session);
    const turns = s.turns;
    if (!turns.length) return { turns: [] };
    const labels = s.labels || turns.map(() => "?");
    const lab = (i) => (i < labels.length ? labels[i] : "?");
    if (Array.isArray(ids) && ids.length) {
      const sel = fromJs(ids).map(turnId).filter((i) => i !== null && i >= 0 && i < turns.length).slice(0, 20);
      if (!sel.length) return { turns: [] };
      return { turns: sel.map((i) => ({ id: i, score: null, label: lab(i), text: recallText(turns[i], sel.length) })) };
    }
    const have = s.keys.map((key, i) => [i, s.vecs.get(key)]).filter(([, v]) => v);
    if (!have.length) return { turns: [] };
    const q = (await this.embedder.embed([String(query ?? "")], this.spec.queryPrefix))[0];
    const sc = have.map(([, v]) => cosine(q, v));
    const top = argsortDesc(sc).slice(0, Math.min(Math.trunc(Number(k)) || 0, 20));
    return { turns: top.map((j) => ({ id: have[j][0], score: round(sc[j], 3), label: lab(have[j][0]), text: recallText(turns[have[j][0]], top.length) })) };
  }

  // content-free view of each session
  stats() {
    const out = [];
    for (const [sid, s] of this.sessions) {
      const mapped = new Counter(), unmapped = new Counter();
      const facts = new Counter();
      for (const t of s.turns) {
        for (const c of t.calls || []) {
          const key = `${c.tool ?? "?"} -> ${c.name}`;
          (c.name === "str_replace_editor" || c.name === "execute_bash" ? mapped : unmapped).inc(key);
        }
        const f = t.facts || {};
        facts.inc("files viewed", (f.viewed || []).length).inc("files edited", (f.edited || []).length);
        facts.inc("commands", (f.commands || []).length).inc("exit codes found", (f.exit_codes || []).length);
      }
      const labels = new Counter();
      for (const l of s.labels || []) labels.inc(l);
      const c = s.comp;
      out.push({
        session: sid, turns: s.turns.length, user_turns: s.turns.filter((t) => t.role === "user").length,
        chars: s.turns.reduce((a, t) => a + plen(renderTurn(t)), 0), embedded: s.keys.filter((k) => s.vecs.has(k)).length,
        tools_mapped: Object.fromEntries(mapped.mostCommon()), tools_unmapped: Object.fromEntries(unmapped.mostCommon()),
        facts: Object.fromEntries(facts), labels: Object.fromEntries(labels.mostCommon()),
        compaction: c ? { cut_turn: c.cut, summary_tokens: approxTokens(c.summary), seeded: Boolean(c.seeded) } : null,
        last_mismatch: s.last_mismatch ?? null, tolerated: s.tolerated ?? null,
      });
    }
    return out;
  }
}

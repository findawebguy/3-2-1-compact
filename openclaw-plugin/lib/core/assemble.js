// Port of compact321/assemble.py: the compacted session assembled from code facts and head labels.
// Nothing is generated. See the Python module for the rules; constants and output must stay identical.
import { plen, pslice, splitlines, strip, rstrip, lstrip, pyStr, isStr, isDict, truthy, thousands, Counter, RX } from "./py.js";
import { clip, renderTurn, recallText, argsDict } from "./render.js";
import { delegations, isSpawn, reportOf, argsOf, firstOf, BRIEF_KEYS, labelOf } from "./delegation.js";

export const KEEP_RECENT = 3;
const PINNED_MAX = 16000;
const TASK_MAX = 3000, TEXT_MAX = 600, ARG_MAX = 400, OUT_HEAD = 300, OUT_TAIL = 500;
const STEP_TEXT_MAX = 400;
const REPORT_MAX = 1500;
const LEDGER_MAX = 30;
const OMITTED_IDS = 40;
const SHRINK_FLOOR = 300;
export const LAYER_FULL_TOKENS = 15000;
export const LAYER_MID_TOKENS = 10000;
export const LAYER_INDEX_TOKENS = 6000;
export const FACTS_TOKENS = 3000;
export const TASK_TOKENS = 4000;
const MID_MAX = 350, MID_MAX_LONG = 700;
const MID_LONG_LABELS = ["decision", "finding", "task", "subagent result"];
const INDEX_MAX = 160;
const REPEAT_MIN_TURNS = 3;
const REPEAT_MIN_CHARS = 40;
const REPEAT_MIN_SAVED = 200;
const EDIT_COMMANDS = ["str_replace", "insert", "create", "write"];

// ---- source 1: code facts -> ledgers and staleness ----
function ledgers(turns) {
  const files = new Map();
  const cmds = new Map();
  for (const t of turns) {
    const f = t.facts;
    for (const p of f.viewed) {
      if (!files.has(p)) files.set(p, { viewed: [], edited: [] });
      files.get(p).viewed.push(t.id);
    }
    for (const p of f.edited) {
      if (!files.has(p)) files.set(p, { viewed: [], edited: [] });
      files.get(p).edited.push(t.id);
    }
    const outs = commandResults(t);
    f.commands.forEach((c, k) => {
      const ec = f.exit_codes;
      const code = k < ec.length ? ec[k] : ec.length ? ec[ec.length - 1] : null;
      if (!cmds.has(c)) cmds.set(c, []);
      cmds.get(c).push([t.id, code, outcomeOf(outs.has(c) ? outs.get(c) : "")]);
    });
  }
  return [files, cmds];
}

function commandResults(t) {
  const out = new Map();
  const res = t.results || [];
  (t.calls || []).forEach((c, k) => {
    const a = argsDict(c);
    if (isStr(a.command) && k < res.length) out.set(pslice(a.command, 0, 300), res[k]);
  });
  return out;
}

const OUTCOME_RES = [
  new RegExp(`test result: ${RX.DOT}*`, "gu"),
  new RegExp(`${RX.BOL}Tests?:${RX.S}+${RX.DOT}*${RX.B}total${RX.B}${RX.DOT}*`, "gu"),
  new RegExp(`${RX.BOL}${RX.DOT}*${RX.B}${RX.D}+ (passed|failed|errors?)${RX.B}${RX.DOT}*${RX.EOL}`, "gu"),
  new RegExp(`${RX.BOL}(OK|FAILED)( \\(${RX.DOT}*\\))?${RX.EOL}`, "gu"),
  new RegExp(`${RX.BOL}(ok|FAIL|---${RX.S}*FAIL:?)${RX.S}+${RX.NS}+${RX.DOT}*${RX.EOL}`, "gu"),
  new RegExp(`${RX.BOL}${RX.DOT}*${RX.B}(${RX.W}*Error|${RX.W}*Exception|error:|fatal:|FAILED|Traceback)${RX.B}${RX.DOT}*${RX.EOL}`, "gu"),
];
const UNITTEST_RE = OUTCOME_RES[3];
const RAN_RE = new RegExp(`${RX.BOL}Ran ${RX.D}+ tests?${RX.DOT}*${RX.EOL}`, "gu");
const OUTCOME_SUB = new RegExp(`[=\\-]{3,}|${RX.S}{2,}`, "gu");
const FOOTER = /^\[(The command completed|Current working directory|Python interpreter|Command finished)/u;
const CD_PREFIX = new RegExp(`^cd${RX.S}+(${RX.NS}+)${RX.S}*&&${RX.S}*`, "u");
const EXPLORE_CMD = new RegExp(`^(cd [^&]+&& )?${RX.S}*(grep|find|ls|cat|head|tail|wc|sed -n|tree|echo|pwd|which)${RX.B}`, "u");
const DECORATION = /^[=\-_*# ]{8,}$/u;
const SQUEEZE = new RegExp(`\\n${RX.S}*\\n(${RX.S}*\\n)+`, "gu");

function lastMatch(rx, s) {
  let last = null;
  for (const m of s.matchAll(rx)) last = m;
  return last;
}

export function outcomeOf(r) {
  r = splitlines(r || "")
    .filter((l) => !FOOTER.test(l))
    .map((l) => strip(l.replace(OUTCOME_SUB, " ")))
    .filter((x) => x)
    .join("\n");
  if (!r) return null;
  for (const rx of OUTCOME_RES) {
    const hit = lastMatch(rx, r);
    if (hit) {
      let line = strip(hit[0], " =-");
      if (rx === UNITTEST_RE) {
        const ran = lastMatch(RAN_RE, r);
        line = (ran ? ran[0] + ": " : "") + line;
      }
      return oneLine(pslice(line, 0, 160));
    }
  }
  return null;
}

function editsOf(t) {
  const out = [];
  for (const c of t.calls || []) {
    const a = argsDict(c);
    if (truthy(a.path) && EDIT_COMMANDS.includes(a.command)) out.push(a);
  }
  return out;
}

function basename(p) {
  p = pyStr(p);
  return p.slice(p.lastIndexOf("/") + 1);
}

function staleTurns(turns, files, cmds) {
  const drop = new Map();
  const content = new Map();
  const setdefault = (m, k, v) => { if (!m.has(k)) m.set(k, v); };
  for (const [p, d] of files) {
    if (d.edited.length) {
      const lastEdit = Math.max(...d.edited);
      for (const j of d.viewed) if (j < lastEdit) setdefault(content, j, `${basename(p)} changed at T${lastEdit}`);
    }
  }
  const laterOld = [];
  for (const t of turns) {
    for (const a of editsOf(t)) {
      if (a.command === "str_replace" && truthy(a.old_str)) laterOld.push([t.id, a.path, a.old_str]);
    }
  }
  for (const t of turns) {
    for (const a of editsOf(t)) {
      const nw = strip(pyStr(truthy(a.new_str) ? a.new_str : ""));
      if (a.command === "str_replace" && plen(nw) >= 20) {
        const hit = laterOld.filter(([k, p, old]) => k > t.id && p === a.path && isStr(old) && old.includes(nw)).map((x) => x[0]);
        if (hit.length) setdefault(drop, t.id, `rewritten at T${hit[0]}`);
      }
    }
  }
  for (const runs of cmds.values()) {
    const ok = runs.filter(([, code]) => code === 0).map(([i]) => i);
    for (const [i, code] of runs) {
      if (code !== 0 && code !== null && ok.some((k) => k > i)) {
        setdefault(drop, i, `command later succeeded at T${Math.min(...ok.filter((k) => k > i))}`);
      }
    }
  }
  return [drop, content];
}

// ---- assembly ----
// Session text is fenced so it can never pose as a summary entry: quoted multi-line text continues on lines
// starting with "| ", single-line fields lose their line breaks (the ones str.splitlines() knows).
const LINE_BREAKS = /\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]/g;

function quote(s) {
  return s ? splitlines(s).join("\n| ") : s;
}

function block(s) {
  return s ? "| " + quote(s) : s;
}

function oneLine(s) {
  return isStr(s) ? s.replace(LINE_BREAKS, " ") : s;
}

function tidy(r) {
  const lines = splitlines(r).filter((l) => !FOOTER.test(l) && !DECORATION.test(strip(l)));
  return strip(lines.map((l) => (plen(l) <= 200 ? l : pslice(l, 0, 200) + " ...")).join("\n"));
}

function firstLine(c) {
  const s = strip(c);
  const l = s ? splitlines(s)[0] : c;
  return l + (s.includes("\n") ? " ..." : "");
}

function short(p, root) {
  if (root && p.startsWith(root)) return oneLine(lstrip(p.slice(root.length), "/") || p);
  return oneLine(p);
}

function renderKept(t, label, root, staleContent) {
  const head = `T${t.id} [${label}]`;
  if (t.role === "user") return `${head} user: ${quote(clip(t.text || "", t.pinned ? PINNED_MAX : TASK_MAX))}`;
  const parts = [head];
  const text = strip(t.text || "");
  const thoughts = [];
  for (const c of t.calls || []) {
    const a = argsDict(c);
    if (c.name === "think" && truthy(a.thought)) thoughts.push(a.thought);
  }
  const body = [text, ...thoughts].filter(truthy).map(pyStr).join("\n");
  if (body && ["finding", "decision", "task"].includes(label)) parts.push(block(clip(body, TEXT_MAX)));
  else if (body && ["edit", "verify", "error"].includes(label)) parts.push(block(clip(body, STEP_TEXT_MAX)));
  const reports = [];
  const res = t.results || [];
  (t.calls || []).forEach((c, k) => {
    if (c.name === "think") return;
    const rep = reportOf(c, k < res.length ? res[k] : "");
    if (rep) reports.push(rep);
    if (isSpawn(c)) {
      const a = argsOf(c);
      const lab = oneLine(labelOf(a));
      parts.push(`spawn subagent${lab ? ` [${lab}]` : ""}: ${quote(clip(firstOf(a, BRIEF_KEYS) || "", ARG_MAX))}`);
      return;
    }
    if (rep) {
      parts.push("wait for subagent");
      return;
    }
    const a = argsDict(c);
    if (truthy(a.path) && EDIT_COMMANDS.includes(a.command)) {
      const bits = [`${a.command} ${short(pyStr(a.path), root)}`];
      for (const key of ["old_str", "new_str", "file_text"]) {
        if (truthy(a[key])) bits.push(`  ${key}: ${quote(clip(pyStr(a[key]), ARG_MAX))}`);
      }
      parts.push(bits.join("\n"));
    } else if (truthy(a.path)) {
      const cmd = Object.prototype.hasOwnProperty.call(a, "command") ? pyStr(a.command) : "view";
      parts.push(`${oneLine(cmd)} ${short(pyStr(a.path), root)}`);
    } else if (isStr(a.command)) {
      parts.push(`$ ${clip(firstLine(a.command), ARG_MAX)}`);
    }
  });
  for (const r of reports) parts.push("-> subagent report: " + quote(clip(tidy(r), REPORT_MAX)));
  if (reports.length) return parts.join("\n");
  if (staleContent) {
    parts.push(`(file content omitted: ${staleContent})`);
  } else if (["verify", "error", "finding", "explore"].includes(label)) {
    for (let r of res) {
      r = tidy(r);
      parts.push("-> " + quote(label === "verify" || label === "error" ? clip(r, 0, OUT_TAIL) : clip(r, OUT_HEAD)));
    }
  }
  return parts.join("\n");
}

// os.path.commonpath of absolute paths; "" unless at least two levels deep
function commonRoot(turns) {
  const paths = [];
  for (const t of turns) for (const p of [...t.facts.viewed, ...t.facts.edited]) if (isStr(p) && p.startsWith("/")) paths.push(p);
  if (!paths.length) return "";
  const split = paths.map((p) => p.split("/").filter((c) => c && c !== "."));
  let common = split[0];
  for (const s of split.slice(1)) {
    let i = 0;
    while (i < common.length && i < s.length && common[i] === s[i]) i++;
    common = common.slice(0, i);
  }
  const root = "/" + common.join("/");
  return (root.match(/\//g) || []).length >= 2 ? root : "";
}

const DROP_ORDER = ["explore", "verify", "edit", "error", "finding", "decision"];
const RECALL_MIN = 500;

function signpost(t, label, block) {
  let full = plen(t.text || "");
  for (const c of t.calls || []) full += plen(c.args || "");
  for (const r of t.results || []) full += plen(r || "");
  if (full - plen(block) < RECALL_MIN) return block;
  const head = `T${t.id} [${label}]`;
  if (!block.startsWith(head)) return block;
  const more = plen(recallText(t)) - plen(block);
  const note = ` (${thousands(full)} chars in full` + (more >= 200 ? `; recall_turns ids=[${t.id}] shows ${thousands(more)} more)` : ")");
  return head + note + block.slice(head.length);
}

function uniq(xs) {
  return [...new Set(xs)];
}

function pathsOf(t, root) {
  const f = t.facts || {};
  return [uniq((f.edited || []).map((p) => short(p, root))), uniq((f.viewed || []).map((p) => short(p, root)))];
}

function midBlock(t, label, block, root) {
  const n = MID_LONG_LABELS.includes(label) ? MID_MAX_LONG : MID_MAX;
  if (plen(block) <= n + 60) return block;
  let out = rstrip(pslice(block, 0, n)) + " [...]";
  const [ed, vw] = pathsOf(t, root);
  const missing = [...ed, ...vw].filter((p) => !out.includes(p));
  if (missing.length) out += "\nfiles: " + clip(missing.join(", "), 200).replaceAll("\n", " ");
  return out;
}

function indexLine(t, label, root) {
  const head = `T${t.id} [${label}]`;
  const [ed, vw] = pathsOf(t, root);
  const facts = [];
  if (ed.length) facts.push("edited " + ed.join(", "));
  if (vw.length) facts.push("viewed " + vw.join(", "));
  const spawns = (t.calls || []).filter(isSpawn).map((c) => oneLine(labelOf(argsOf(c))) || "");
  if (spawns.length) facts.push("spawn subagent" + spawns.filter((x) => x).map((x) => ` [${x}]`).join(""));
  const cmds = (t.facts || {}).commands || [];
  if (cmds.length && !(ed.length || vw.length || spawns.length)) {
    facts.push("$ " + pslice(firstLine(cmds[0]), 0, 80) + (cmds.length > 1 ? ` (+${cmds.length - 1} more)` : ""));
  }
  const text = splitlines(t.text || "").map((l) => strip(l)).find((l) => l) ?? "";
  const bits = ["edit", "explore", "verify", "error"].includes(label) ? [...facts, text] : [text, ...facts];
  let gist = bits.filter((x) => x).join("; ");
  if (plen(gist) > INDEX_MAX) gist = rstrip(pslice(gist, 0, INDEX_MAX)) + " ...";
  return head + (t.role === "user" ? " user:" : "") + (gist ? " " + gist : "");
}

function repeatedLines(kept) {
  const count = new Counter();
  const newest = new Map();
  for (const [t] of kept) {
    if (t.role !== "user" || t.pinned) continue;
    for (const l of new Set(splitlines(t.text || "").map((x) => strip(x)))) {
      if (plen(l) >= REPEAT_MIN_CHARS) {
        count.inc(l);
        newest.set(l, t.id);
      }
    }
  }
  const out = new Map();
  for (const [l, c] of count) if (c >= REPEAT_MIN_TURNS) out.set(l, newest.get(l));
  return out;
}

function withoutRepeats(t, rep) {
  const noted = [], plain = [], run = [];
  const close = () => {
    if (run.length) {
      const k = new Counter();
      for (const x of run) k.inc(x);
      const top = k.mostCommon(1)[0][0];
      noted.push(`[${run.length} line${run.length > 1 ? "s" : ""} not repeated here: same text in T${top}]`);
      run.length = 0;
    }
  };
  for (const l of splitlines(t.text || "")) {
    const k = rep.get(strip(l));
    if (k !== undefined && k !== t.id) {
      run.push(k);
    } else if (run.length && !strip(l)) {
      // blank lines inside a run go with it
    } else {
      close();
      noted.push(l);
      plain.push(l);
    }
  }
  close();
  const squeeze = (ls) => strip(ls.join("\n").replace(SQUEEZE, "\n\n"));
  const a = squeeze(noted);
  const saved = plen(t.text || "") - plen(a);
  if (saved < REPEAT_MIN_SAVED) return [t, t, 0];
  return [{ ...t, text: a }, { ...t, text: squeeze(plain) }, saved];
}

function cmpKeys(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] < b[i]) return -1;
    if (a[i] > b[i]) return 1;
  }
  return 0;
}

function predOf(preds, id) {
  return preds.get(id) ?? {};
}

function fitBudget(kept, must, preds, budget, fixed) {
  let size = fixed + kept.reduce((s, [, , b]) => s + plen(b) + 1, 0);
  if (size <= budget) return [kept, []];
  const last = {};
  for (const lab of ["verify", "error"]) {
    const ids = kept.filter(([, lab2]) => lab2 === lab).map(([t]) => t.id);
    last[lab] = ids.length ? Math.max(...ids) : null;
  }
  const rank = new Map(DROP_ORDER.map((lab, k) => [lab, k]));
  const key = ([t, lab]) => {
    const p = predOf(preds, t.id);
    return [truthy(p.redundant) ? 0 : 1, rank.has(lab) ? rank.get(lab) : rank.size, p.score ?? 0.0, t.id];
  };
  const cand = kept
    .filter(([t, lab]) => !must.has(t.id) && t.id !== (last[lab] ?? null))
    .map((x) => [key(x), x])
    .sort((a, b) => cmpKeys(a[0], b[0]))
    .map((x) => x[1]);
  const gone = new Set();
  for (const [t, , b] of cand) {
    if (size <= budget) break;
    gone.add(t.id);
    size -= plen(b) + 1;
  }
  kept = kept.filter(([t]) => !gone.has(t.id));
  if (size > budget && kept.length) {
    const room = Math.max(budget - fixed, 0);
    const total = kept.reduce((s, [, , b]) => s + plen(b) + 1, 0);
    const ratio = total ? room / total : 1.0;
    kept = kept.map(([t, lab, b]) => [t, lab, plen(b) <= SHRINK_FLOOR ? b : clip(b, Math.max(SHRINK_FLOOR, Math.trunc(plen(b) * ratio) - 40))]);
    size = fixed + kept.reduce((s, [, , b]) => s + plen(b) + 1, 0);
    const order = kept.map((x) => [[x[0].id === 0 ? 1 : 0, x[0].id], x]).sort((a, b) => cmpKeys(a[0], b[0])).map((x) => x[1]);
    for (const [t, , b] of order) {
      if (size <= budget) break;
      gone.add(t.id);
      size -= plen(b) + 1;
    }
    kept = kept.filter(([t]) => !gone.has(t.id));
  }
  return [kept, [...gone].sort((a, b) => a - b)];
}

// preds: Map turn id -> {label, keep, score, focus}
export function compact(session, preds, { keepRecent = KEEP_RECENT, budgetChars = null, signposts = false, layers = null, repeats = false } = {}) {
  const turns = session.turns;
  const n = turns.length;
  const [files, cmds] = ledgers(turns);
  const [drop, content] = staleTurns(turns, files, cmds);
  const root = commonRoot(turns);
  const recent = new Set();
  if (keepRecent > 0) for (let i = Math.max(0, n - keepRecent); i < n; i++) recent.add(i);
  const dels = delegations(turns);
  const returned = new Set(dels.filter((d) => d.result !== null).map((d) => d.result));
  let kept = [];
  const dropped = new Counter();
  const droppedIds = new Map();
  const addDropped = (lab, i) => {
    dropped.inc(lab);
    if (!droppedIds.has(lab)) droppedIds.set(lab, []);
    droppedIds.get(lab).push(i);
  };
  for (const t of turns) {
    const i = t.id;
    const p = preds.get(i) ?? { label: "explore", keep: true };
    if (recent.has(i)) continue;
    const must = truthy(t.pinned) || (t.role === "user" && (i === 0 || p.label === "task")) || returned.has(i);
    if (must || (p.keep && p.label !== "chatter" && !drop.has(i))) {
      kept.push([t, returned.has(i) && t.role === "user" ? "subagent result" : p.label]);
    } else {
      addDropped(p.label, i);
    }
  }
  const nLayer = [0, 0, 0, 0];
  const final = (t, lab, b) => (signposts ? signpost(t, lab, b) : b);
  const slim = new Map(), gist = new Map(), nRep = [0, 0];
  if (repeats) {
    const rep = repeatedLines(kept);
    if (rep.size) {
      for (const [t] of kept) {
        if (t.role !== "user" || t.pinned || t.id === 0) continue;
        const [a, b, saved] = withoutRepeats(t, rep);
        if (a !== t) {
          slim.set(t.id, a);
          gist.set(t.id, b);
          nRep[0] += 1;
          nRep[1] += saved;
        }
      }
    }
  }
  const full = (t, lab) => renderKept(slim.get(t.id) ?? t, lab, root, content.get(t.id));
  let blocks;
  if (layers) {
    const latest = new Set();
    for (const x of ["verify", "error"]) {
      const ids = kept.filter(([, lab]) => lab === x).map(([t]) => t.id);
      latest.add(ids.length ? Math.max(...ids) : null);
    }
    const room = layers.slice(0, 3);
    let k = 0;
    let taskRoom = layers[4];
    const rev = [];
    const forms = [
      (t, lab) => full(t, lab),
      (t, lab) => midBlock(t, lab, full(t, lab), root),
      (t, lab) => indexLine(gist.get(t.id) ?? t, lab, root),
    ];
    for (let x = kept.length - 1; x >= 0; x--) {
      const [t, lab] = kept[x];
      if (truthy(t.pinned) || t.id === 0 || latest.has(t.id) || truthy(predOf(preds, t.id).focus)) {
        rev.push([t, lab, final(t, lab, full(t, lab))]);
        nLayer[0] += 1;
        continue;
      }
      const task = t.role === "user" && lab === "task";
      let b;
      while (k < 3) {
        b = final(t, lab, forms[k](t, lab));
        if (plen(b) + 1 <= room[k] || room[k] === layers[k]) break;
        k += 1;
      }
      if (task && k >= 2) {
        const bm = final(t, lab, forms[1](t, lab));
        if (plen(bm) + 1 <= taskRoom || taskRoom === layers[4]) {
          taskRoom -= plen(bm) + 1;
          nLayer[1] += 1;
          rev.push([t, lab, bm]);
          continue;
        }
      }
      if (k === 3) {
        addDropped(lab, t.id);
        nLayer[3] += 1;
        continue;
      }
      room[k] -= plen(b) + 1;
      nLayer[k] += 1;
      rev.push([t, lab, b]);
    }
    blocks = rev.reverse();
    kept = blocks.map(([t, lab]) => [t, lab]);
  } else {
    blocks = kept.map(([t, lab]) => [t, lab, final(t, lab, full(t, lab))]);
  }
  const mustIds = new Set(kept.filter(([t]) => truthy(t.pinned) || returned.has(t.id)
    || (t.role === "user" && (t.id === 0 || predOf(preds, t.id).label === "task"))).map(([t]) => t.id));
  let out = [];
  if (root) out.push(`## Workspace\n${oneLine(root)}`);
  const newest = (rows, what) => {
    if (!layers || rows.reduce((s, [, l]) => s + plen(l) + 1, 0) <= layers[3]) return rows.map(([, l]) => l);
    let size = 0;
    const keep = new Set();
    const order = rows.map((r, k) => [k, r]).sort((a, b) => b[1][0] - a[1][0]);
    for (const [k, [, l]] of order) {
      if (size + plen(l) + 1 > layers[3]) break;
      keep.add(k);
      size += plen(l) + 1;
    }
    return rows.filter((_, k) => keep.has(k)).map(([, l]) => l).concat([`- (${rows.length - keep.size} ${what} not listed)`]);
  };
  out.push("## Files (code facts)");
  let rows = [];
  for (const [pth, d] of files) {
    const e = d.edited.length ? `edited T${d.edited.join(",")}` : "";
    const v = d.viewed.length ? `viewed T${d.viewed.slice(-3).join(",")}` : "";
    rows.push([Math.max(...d.edited, ...d.viewed), `- ${short(pyStr(pth), root)}: ` + [e, v].filter((x) => x).join("; ")]);
  }
  out.push(...newest(rows, "files last touched earlier"));
  const shownCmds = [...cmds].filter(([c, runs]) => runs.length > 1 || (runs[runs.length - 1][1] !== 0 && runs[runs.length - 1][1] !== null) || !EXPLORE_CMD.test(strip(c)));
  if (shownCmds.length) {
    const cds = new Counter();
    for (const [c] of shownCmds) {
      const m = CD_PREFIX.exec(strip(c));
      if (m) cds.inc(m[1]);
    }
    const top = cds.size ? cds.mostCommon(1)[0] : null;
    const cwd = top && top[1] >= 2 ? top[0] : null;
    out.push("## Commands (code facts, latest result; test/build runs, repeats and failures)" + (cwd ? `\n(run in ${cwd})` : ""));
    rows = [];
    for (const [c0, runs] of shownCmds) {
      const [i, code, outcome] = runs[runs.length - 1];
      let c = strip(c0);
      const m = CD_PREFIX.exec(c);
      if (m && m[1] === cwd) c = c.slice(m.index + m[0].length);
      rows.push([i, `- \`${clip(firstLine(c), 160)}\` x${runs.length}, last T${i}` + (code !== null ? ` exit ${pyStr(code)}` : "")
        + (outcome && !EXPLORE_CMD.test(c) ? ` -> ${outcome}` : "")]);
    }
    out.push(...newest(rows, "commands last run earlier"));
    if (cmds.size > shownCmds.length) out.push(`- (${cmds.size - shownCmds.length} search/listing commands not listed)`);
  }
  if (dels.length) {
    out.push("## Delegated work (code facts: subagent hand-offs, task -> result)");
    if (dels.length > LEDGER_MAX) {
      out.push(`- (${dels.length - LEDGER_MAX} earlier hand-offs not listed; spawns at T`
        + dels.slice(0, -LEDGER_MAX).slice(-20).map((d) => String(d.spawn)).join(",") + ")");
    }
    for (const d of dels.slice(-LEDGER_MAX)) {
      const bits = [`- T${d.spawn} spawn` + (d.label ? ` [${oneLine(d.label)}]` : "") + `: ${clip(firstLine(d.task || ""), 160)}`];
      if (d.run) bits.push(`run ${oneLine(pslice(d.run, 0, 12))}`);
      const st = truthy(d.status) ? oneLine(pyStr(d.status)) : "no result seen";
      bits.push(st + (d.done !== null && d.done !== d.spawn ? ` at T${d.done}` : ""));
      if (truthy(d.outcome)) bits.push(clip(firstLine(pyStr(d.outcome)), 160));
      if (d.result !== null) bits.push(d.sync ? "report in the spawn turn" : `result T${d.result}`);
      out.push(bits.join("; "));
    }
  }
  let budgetDropped = [];
  if (budgetChars) {
    const sizeOf = (xs) => xs.reduce((s, x) => s + plen(x) + 1, 0);
    let fixed = sizeOf(out) + 200;
    if (fixed > budgetChars * 0.5) {
      const keepLines = out.filter((x) => x.startsWith("## ") || x.includes(" edited T") || x.includes("spawn") || x.includes(" exit "));
      out = sizeOf(keepLines) < fixed ? keepLines : out;
      fixed = sizeOf(out) + 200;
    }
    [blocks, budgetDropped] = fitBudget(blocks, mustIds, preds, budgetChars, fixed);
    const labOf = new Map(kept.map(([t, lab]) => [t.id, lab]));
    for (const i of budgetDropped) addDropped(labOf.get(i), i);
    kept = blocks.map(([t, lab]) => [t, lab]);
  }
  out.push("## Kept turns (head labels; stale content removed by code)");
  out.push(...blocks.map(([, , b]) => b));
  const om = dropped.total();
  if (om && signposts) {
    const ids = (k) => [...droppedIds.get(k)].sort((a, b) => a - b).slice(-OMITTED_IDS).map((i) => `T${i}`).join(", ");
    out.push(`## Omitted (${om} turns; fetch any with recall_turns ids=[n])\n` + dropped.mostCommon()
      .map(([k, v]) => `- ${k} x${v}: ` + (v > OMITTED_IDS ? `... (+${v - OMITTED_IDS} older) ` : "") + ids(k)).join("\n"));
  } else if (om) {
    out.push(`## Omitted (${om} turns, retrievable by id via embeddinggemma-2)\n` + dropped.mostCommon().map(([k, v]) => `${k} x${v}`).join(", "));
  }
  if (recent.size) {
    out.push("## Recent turns (verbatim)");
    out.push(...[...recent].sort((a, b) => a - b).map((i) => quote(renderTurn(turns[i])))); // "### T<n> role", then quoted
  }
  return [out.join("\n"), {
    kept: kept.map(([t]) => t.id), stale: drop, stale_content: content, recent: [...recent].sort((a, b) => a - b),
    delegations: dels.length, returned: [...returned].sort((a, b) => a - b), budget_dropped: budgetDropped, layers: nLayer, repeats: nRep,
  }];
}

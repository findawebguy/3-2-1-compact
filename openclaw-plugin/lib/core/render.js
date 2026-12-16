// Port of compact321/render.py: the exact text every turn is embedded as, and the facts code extracts.
// Rendering must stay identical to training, or the head sees vectors it was not trained on.
import { plen, pslice, pyInt, pyStr, isDict, isStr, truthy, RX } from "./py.js";
import { loads } from "./pyjson.js";

export const LABELS = {
  task: "The user states or changes the goal, requirements or constraints.",
  decision: "The agent commits to an approach, plan or fix strategy that steers later work, e.g. which file or function to change and how. Counts when stated in its own reasoning or think notes, with or without a tool call.",
  finding: "The agent establishes a fact later work depends on: a root cause, where something is defined or called, how a component behaves, what a test expects, why something failed. Counts when the conclusion comes from reading output or is stated in reasoning or think notes.",
  edit: "The agent changes files (create, replace, insert, delete).",
  verify: "The agent runs something to check work (tests, a reproduction script) and gets a result.",
  error: "A tool call or command fails, or an error appears that later work must deal with.",
  explore: "Reading, listing or searching that establishes nothing later work depends on.",
  chatter: "Text that adds nothing new: restating the task or earlier findings, generic step lists or phase headings with no conclusion.",
};
export const LAB = Object.keys(LABELS);

export const TEXT_MAX = 1500;
export const ARGS_MAX = 800;
export const RESULT_HEAD = 2500;
export const RESULT_TAIL = 1500;

export function clip(s, head, tail = 0) {
  s = s || "";
  const n = plen(s);
  if (n <= head + tail) return s;
  const cut = n - head - tail;
  return pslice(s, 0, head) + `\n[... ${cut} chars omitted ...]\n` + (tail ? pslice(s, -tail) : "");
}

export const RECALL_TURN_MAX = 20000;
export const RECALL_TOTAL_MAX = 40000;

export function renderFull(t) {
  const out = [`### T${t.id} ${t.role}`];
  if (t.text) out.push(t.text);
  for (const c of t.calls || []) out.push(`CALL ${pyStr(c.name)} ${c.args}`);
  for (const r of t.results || []) out.push(`RESULT (${plen(r)} chars):\n${r}`);
  return out.join("\n");
}

export function recallText(t, n = 1) {
  const room = Math.max(4000, Math.min(RECALL_TURN_MAX, Math.floor(RECALL_TOTAL_MAX / Math.max(n, 1))));
  return clip(renderFull(t), Math.floor((room * 3) / 4), Math.floor(room / 4));
}

export function renderTurn(t) {
  const out = [`### T${t.id} ${t.role}`];
  if (t.text) out.push(clip(t.text, TEXT_MAX));
  for (const c of t.calls || []) out.push(`CALL ${pyStr(c.name)} ${clip(c.args, ARGS_MAX)}`);
  for (const r of t.results || []) out.push(`RESULT (${plen(r)} chars):\n${clip(r, RESULT_HEAD, RESULT_TAIL)}`);
  return out.join("\n");
}

export function approxTokens(s) {
  return Math.trunc(plen(s) / 3.6);
}

const EXIT_RE = new RegExp(`exit code (-?${RX.D}+)`, "giu");
const EDIT_CMDS = new Set(["create", "str_replace", "insert", "undo_edit", "write"]);
const SHELL_TOOLS = new Set(["execute_bash", "bash", "run_shell"]);

// json.loads(c["args"]) if c["args"] else {}, anything but a dict -> {}
export function argsDict(c) {
  let a;
  try {
    a = c.args ? loads(c.args) : {};
  } catch {
    a = {};
  }
  return isDict(a) ? a : {};
}

export function factsFor(t) {
  const f = { edited: [], viewed: [], commands: [], exit_codes: [] };
  for (const c of t.calls || []) {
    const a = argsDict(c);
    const cmd = a.command;
    const path = a.path;
    if (truthy(path) && EDIT_CMDS.has(cmd)) f.edited.push(path);
    else if (truthy(path)) f.viewed.push(path);
    else if (isStr(cmd) && SHELL_TOOLS.has(c.name)) f.commands.push(pslice(cmd, 0, 300));
  }
  for (const r of t.results || []) {
    for (const m of pslice(r, -400).matchAll(EXIT_RE)) f.exit_codes.push(pyInt(m[1]));
  }
  return f;
}

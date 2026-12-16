// Port of compact321/delegation.py: subagent hand-offs found by code, for the summary's code-facts section.
import { plen, pslice, strip, pyStr, isDict, isStr, truthy, RX } from "./py.js";
import { loads, dumps } from "./pyjson.js";
import { argsDict } from "./render.js";

export const BRIEF_KEYS = ["task", "prompt", "description", "question", "brief", "instructions", "message", "goal", "input"];
const LABEL_KEYS = ["label", "taskName", "task_name", "name", "agentId", "agent_id", "subagent_type", "agent_role"];
const SPAWN_NAMES = new RegExp(`^(task|agent)(_v${RX.D}+)?${RX.END}|spawn|sub_?agent|delegat|dispatch_agent`, "iu");
const NOT_SPAWN_NAMES = /handback|wait|close|cancel|kill|list|followup|send|yield|history|status|result/iu;
const NOT_SPAWN = new Set(["subagents", "sessions_yield", "sessions_list", "sessions_history", "sessions_send", "memory_search"]);
const REPORT_MIN = 200;
const DONE_STATES = ["done", "completed", "ok", "failed", "timeout", "killed"];
const OPEN_STATES = [null, "accepted", "running", "queued", "spawned"];

export const argsOf = argsDict;

function jsonOf(s) {
  s = strip(s || "");
  if (s.startsWith("ERROR: ")) s = strip(pslice(s, 7));
  if (!s.startsWith("{")) return null;
  let v;
  try {
    v = loads(s);
  } catch {
    return null;
  }
  return isDict(v) ? v : null;
}

export function firstOf(d, keys) {
  for (const k of keys) {
    const v = d[k];
    if (isStr(v) && strip(v)) return strip(v);
  }
  return null;
}

export function labelOf(a) {
  if (isStr(a.description) && strip(a.description) && truthy(a.prompt)) {
    const kind = firstOf(a, ["subagent_type", "agent_type", "agent_role"]);
    return strip(a.description) + (kind ? ` (${kind})` : "");
  }
  return firstOf(a, LABEL_KEYS);
}

function toolName(c) {
  for (const v of [c.tool, c.name]) if (truthy(v)) return v;
  return "";
}

export function isSpawn(c) {
  const n = toolName(c);
  if (NOT_SPAWN.has(n) || c.name === "str_replace_editor" || c.name === "execute_bash") return false;
  const ns = pyStr(n);
  if (NOT_SPAWN_NAMES.test(ns)) return false;
  return SPAWN_NAMES.test(ns) && firstOf(argsOf(c), BRIEF_KEYS) !== null;
}

function or(...vals) {
  for (const v of vals) if (truthy(v)) return v;
  return vals[vals.length - 1];
}

export function delegations(turns) {
  const out = [];
  const byRun = new Map();
  const yields = [];
  for (const t of turns) {
    const calls = t.calls || [];
    const results = t.results || [];
    calls.forEach((c, k) => {
      const n = toolName(c);
      const a = argsOf(c);
      const r = k < results.length ? results[k] : "";
      if (isSpawn(c)) {
        const j = jsonOf(r) || {};
        const d = {
          spawn: t.id, label: labelOf(a), task: firstOf(a, BRIEF_KEYS),
          run: firstOf(j, ["runId", "run_id", "agent_id", "id"]) || firstOf(a, ["task_name", "taskName"]),
          key: firstOf(j, ["childSessionKey", "sessionKey", "session_key", "task_name", "nickname"]),
          status: firstOf(j, ["status"]) || (r.startsWith("ERROR: ") ? "error" : null),
          outcome: firstOf(j, ["error"]), done: null, result: null, sync: false,
        };
        if (!truthy(j) && plen(strip(r)) >= REPORT_MIN && !r.startsWith("ERROR: ")) {
          Object.assign(d, { status: "done", done: t.id, result: t.id, sync: true });
        }
        out.push(d);
        for (const x of [d.run, d.key]) if (x) byRun.set(x, d);
      } else if (n === "subagents") {
        const j = jsonOf(r) || {};
        const act = or(a.action, j.action, "list");
        if (act === "wait") {
          for (const run of Array.isArray(j.runs) ? j.runs : []) {
            if (!isDict(run)) continue;
            const d = byRun.get(run.runId) || byRun.get(run.sessionKey);
            if (!d) continue;
            d.status = or(run.status, d.status);
            const oc = run.outcome;
            if (truthy(oc)) d.outcome = isStr(oc) ? oc : pslice(dumps(oc), 0, 300);
            if (truthy(run.endedAt) || DONE_STATES.includes(d.status)) d.done = t.id;
          }
        } else if (act === "cancel") {
          const d = byRun.get(a.runId);
          if (d) Object.assign(d, { status: "cancelled", done: t.id });
        }
      } else if (n === "wait_agent" || n === "collaboration.wait_agent") {
        const rep = reportOf(c, r);
        if (rep) {
          const names = Array.isArray(a.targets) ? a.targets : [];
          const open = out.filter((d) => d.done === null);
          const d = open.find((d) => names.includes(d.run) || names.includes(d.key))
            || open.find((d) => [d.run, d.key, d.label].some((x) => x && rep.includes(x)))
            || (open.length ? open[0] : null);
          if (d) Object.assign(d, { status: "done", done: t.id, result: t.id, outcome: null });
        }
      } else if (n === "close_agent" || n === "collaboration.close_agent") {
        const d = byRun.get(a.target);
        if (d && d.done === null) Object.assign(d, { status: "closed", done: t.id });
      } else if (n === "sessions_yield") {
        yields.push(t.id);
      }
    });
  }
  const users = turns.filter((t) => t.role === "user" && !t.pinned);
  for (const d of out) {
    if (d.result !== null) continue;
    const names = [d.run, d.key].filter((x) => x).concat(d.label && plen(d.label) >= 4 ? [d.label] : []);
    let hit = users.find((u) => u.id > d.spawn && names.some((x) => (u.text || "").includes(x))) ?? null;
    if (hit === null && d.done === null) {
      const y = yields.find((y) => y >= d.spawn);
      if (y !== undefined) hit = users.find((u) => u.id > y) ?? null;
    }
    if (hit !== null) {
      d.result = hit.id;
      d.done = d.done !== null ? d.done : hit.id;
      d.status = OPEN_STATES.includes(d.status) ? "delivered" : d.status;
    }
  }
  return out;
}

export function reportOf(c, result) {
  const r = strip(result || "");
  if (!r || r.startsWith("ERROR: ")) return null;
  const n = toolName(c);
  if (isSpawn(c)) return plen(r) >= REPORT_MIN && !r.startsWith("{") ? r : null;
  if (n === "wait_agent" || n === "collaboration.wait_agent") {
    const j = jsonOf(r);
    if (j === null) return plen(r) >= REPORT_MIN ? r : null;
    const m = j.message;
    return isStr(m) && strip(m) && !truthy(j.timed_out) ? m : null;
  }
  return null;
}

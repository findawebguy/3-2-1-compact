// Port of compact321/convert.py: openclaw messages (AgentMessage[], or the OpenAI chat format) -> the turn
// records the head was trained on. See the Python module for the rules.
import { pslice, pyStr, isDict, isStr, isInt, truthy } from "./py.js";
import { loads, dumps } from "./pyjson.js";
import { factsFor } from "./render.js";

const PATH_KEYS = ["path", "file_path", "filePath", "file", "filename"];
const OLD_KEYS = ["oldText", "old_string", "old_str", "oldString", "old_text"];
const NEW_KEYS = ["newText", "new_string", "new_str", "newString", "new_text"];
const CONTENT_KEYS = ["content", "file_text", "text", "contents"];
const CMD_KEYS = ["command", "cmd", "script"];
const EXIT_KEYS = ["exitCode", "exit_code", "code", "status"];
const IMAGE_TYPES = new Set(["image", "image_url", "input_image"]);

function first(d, keys) {
  for (const k of keys) {
    const v = d[k];
    if (isStr(v) && v) return v;
  }
  return null;
}

function own(d, k) {
  return Object.prototype.hasOwnProperty.call(d, k) ? d[k] : undefined;
}

export function textOf(content, kind = "text") {
  if (isStr(content)) return kind === "text" ? content : "";
  const out = [];
  for (const b of Array.isArray(content) ? content : []) {
    if (isDict(b) && own(b, "type") === kind) {
      out.push(kind === "text" ? own(b, "text") : truthy(own(b, "thinking")) ? own(b, "thinking") : "");
    } else if (kind === "text" && isDict(b) && IMAGE_TYPES.has(own(b, "type"))) {
      const nameV = [own(b, "name"), own(b, "fileName"), own(b, "filename")].find(truthy);
      const mime = own(b, "mimeType");
      out.push(`[image${nameV !== undefined ? ": " + pyStr(nameV) : ""}${truthy(mime) ? " (" + pyStr(mime) + ")" : ""}]`);
    }
  }
  return out.filter(truthy).map(pyStr).join("\n");
}

function normCall(name, args) {
  if (isStr(args)) {
    try {
      args = loads(args);
    } catch {
      args = { input: args };
    }
  }
  if (!isDict(args)) args = {};
  const path = first(args, PATH_KEYS);
  const mk = (a) => ({ name: "str_replace_editor", args: dumps(a) });
  if (path) {
    const edits = Array.isArray(own(args, "edits")) ? args.edits : null;
    if (edits && edits.length) {
      const out = edits.filter(isDict).map((e) =>
        mk({ command: "str_replace", path, old_str: first(e, OLD_KEYS) || "", new_str: first(e, NEW_KEYS) || "" }));
      if (out.length) return [out, false];
    }
    const old = first(args, OLD_KEYS);
    if (old !== null) return [[mk({ command: "str_replace", path, old_str: old, new_str: first(args, NEW_KEYS) || "" })], false];
    const body = first(args, CONTENT_KEYS);
    if (body !== null) return [[mk({ command: "create", path, file_text: body })], false];
    if (!first(args, CMD_KEYS)) return [[mk({ command: "view", path })], false];
  }
  const cmd = first(args, CMD_KEYS);
  if (cmd && !path) return [[{ name: "execute_bash", args: dumps({ command: cmd }) }], true];
  return [[{ name: truthy(name) ? name : "tool", args: dumps(args) }], false];
}

function exitCode(m) {
  const d = own(m, "details");
  if (isDict(d)) {
    for (const k of EXIT_KEYS) {
      const v = own(d, k);
      if (isInt(v)) return v;
    }
  }
  return truthy(own(m, "isError")) ? 1 : 0;
}

function lastAssistant(turns) {
  for (let i = turns.length - 1; i >= 0; i--) if (turns[i].role === "assistant") return turns[i];
  return null;
}

// messages: JSON-shaped values as Python would see them (see pyjson.fromJs)
export function toTurns(messages) {
  const turns = [];
  const owner = new Map();
  const isCmd = new Map();
  (Array.isArray(messages) ? messages : []).forEach((m0, mi) => {
    if (!isDict(m0)) return;
    const m = isDict(own(m0, "message")) && !Object.prototype.hasOwnProperty.call(m0, "role") ? m0.message : m0;
    const role = own(m, "role");
    if (role === "assistant") {
      const c = own(m, "content");
      const t = { role: "assistant", text: textOf(c) || textOf(c, "thinking"), calls: [], results: [], msgs: [mi] };
      for (const b of Array.isArray(c) ? c : []) {
        if (isDict(b) && own(b, "type") === "toolCall") {
          const [calls, cmd] = normCall(own(b, "name"), own(b, "arguments"));
          for (const x of calls) x.tool = truthy(own(b, "name")) ? b.name : "?";
          t.calls.push(...calls);
          owner.set(own(b, "id") ?? null, t);
          isCmd.set(own(b, "id") ?? null, cmd);
        }
      }
      const tcs = own(m, "tool_calls");
      for (const tc of Array.isArray(tcs) ? tcs : []) {
        const f = isDict(tc) ? (truthy(own(tc, "function")) ? tc.function : {}) : {};
        const fd = isDict(f) ? f : {};
        const [calls, cmd] = normCall(own(fd, "name"), own(fd, "arguments"));
        for (const x of calls) x.tool = truthy(own(fd, "name")) ? fd.name : "?";
        t.calls.push(...calls);
        const id = isDict(tc) ? own(tc, "id") ?? null : null;
        owner.set(id, t);
        isCmd.set(id, cmd);
      }
      turns.push(t);
    } else if (role === "toolResult" || role === "tool") {
      const openai = role === "tool";
      const callId = openai ? own(m, "tool_call_id") ?? null : own(m, "toolCallId") ?? null;
      let t = owner.get(callId) || lastAssistant(turns);
      if (t === null) {
        t = { role: "assistant", text: "", calls: [], results: [], msgs: [] };
        turns.push(t);
      }
      t.msgs.push(mi);
      let r = textOf(own(m, "content"));
      if (!openai && isCmd.get(callId) && !pslice(r, -400).toLowerCase().includes("exit code")) {
        r += `\n[The command completed with exit code ${pyStr(exitCode(m))}.]`;
      } else if (truthy(own(m, "isError"))) {
        r = "ERROR: " + r;
      }
      t.results.push(r);
    } else if (role === "compactionSummary" || (!["user", "system", "custom"].includes(role) && isStr(own(m, "summary")))) {
      const txt = isStr(own(m, "summary")) ? m.summary : textOf(own(m, "content"));
      if (txt) {
        turns.push({ role: "user", text: "[Earlier compaction summary]\n" + txt, calls: [], results: [], msgs: [mi], pinned: true });
      }
    } else if (role === "user") {
      const txt = textOf(own(m, "content"));
      if (txt) turns.push({ role: "user", text: txt, calls: [], results: [], msgs: [mi] });
    }
  });
  turns.forEach((t, i) => {
    t.id = i;
    t.facts = factsFor(t);
  });
  return turns;
}

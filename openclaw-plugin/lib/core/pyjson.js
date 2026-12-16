// json.loads / json.dumps with Python's results. Numbers keep their Python type (1.0 stays a float, big ints
// stay exact); dumps uses Python's default separators and escapes (ensure_ascii on by default).
import { PyFloat, PyBigInt, isInt, floatRepr } from "./py.js";

function reviveNumber(key, value, ctx) {
  if (typeof value !== "number" || !ctx || ctx.source === undefined) return value;
  const src = ctx.source;
  if (/[.eE]/.test(src)) return Number.isInteger(value) || !Number.isFinite(value) ? new PyFloat(value) : value;
  if (Number.isSafeInteger(value)) return Object.is(value, -0) ? 0 : value;
  return new PyBigInt(BigInt(src).toString());
}

// Nesting deeper than this is refused (loads) or cut off (capDepth): no real message comes close, and a few
// thousand levels overflow the stack in the reviver, in dumps or in the loose parser.
export const MAX_DEPTH = 500;

// deepest [ / { nesting of a JSON text, strings skipped; stops counting past `limit`
function textDepth(t, limit) {
  let d = 0, max = 0, inStr = false;
  for (let i = 0; i < t.length; i++) {
    const c = t.charCodeAt(i);
    if (inStr) {
      if (c === 92) i++;
      else if (c === 34) inStr = false;
    } else if (c === 34) inStr = true;
    else if (c === 91 || c === 123) {
      if (++d > max && (max = d) > limit) return max;
    } else if (c === 93 || c === 125) d--;
  }
  return max;
}

export function loads(text, { checkDepth = true } = {}) {
  if (checkDepth && typeof text === "string" && text.length > 2 * MAX_DEPTH && textDepth(text, MAX_DEPTH) > MAX_DEPTH) {
    throw new SyntaxError(`JSON nested deeper than ${MAX_DEPTH} levels`);
  }
  try {
    return JSON.parse(text, reviveNumber);
  } catch (e) {
    if (typeof text === "string" && /NaN|Infinity/.test(text)) return new LooseParser(text).document();
    throw e;
  }
}

// What Python sees after the value went through JSON.stringify (the path the sidecar used). A value nested
// too deep for that round trip (RangeError) is cut off at MAX_DEPTH first.
export function fromJs(value) {
  let s;
  try {
    s = JSON.stringify(value);
    return s === undefined ? null : loads(s, { checkDepth: false });
  } catch (e) {
    if (!(e instanceof RangeError)) throw e;
  }
  s = JSON.stringify(capDepth(value));
  return s === undefined ? null : loads(s);
}

// `value` with anything nested deeper than `max` levels replaced by a marker string; `value` itself when
// nothing is that deep (checked without recursion, so any depth is safe)
export function capDepth(value, max = MAX_DEPTH) {
  const stack = [[value, 0]];
  let deep = false;
  while (stack.length && !deep) {
    const [v, d] = stack.pop();
    if (v === null || typeof v !== "object") continue;
    if (d >= max) deep = true;
    else for (const x of Array.isArray(v) ? v : Object.values(v)) stack.push([x, d + 1]);
  }
  if (!deep) return value;
  const cut = (v, d) => {
    if (v === null || typeof v !== "object" || typeof v.toJSON === "function") return v;
    if (d >= max) return "[nested too deep]";
    if (Array.isArray(v)) return v.map((x) => cut(x, d + 1));
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, cut(x, d + 1)]));
  };
  return cut(value, 0);
}

// Python's json module also reads NaN, Infinity and -Infinity
class LooseParser {
  constructor(s) { this.s = s; this.i = 0; this.depth = 0; }
  fail() { throw new SyntaxError(`invalid JSON at ${this.i}`); }
  ws() { while (this.i < this.s.length && " \t\n\r".includes(this.s[this.i])) this.i++; }
  document() {
    this.ws();
    const v = this.value();
    this.ws();
    if (this.i !== this.s.length) this.fail();
    return v;
  }
  lit(word, v) {
    if (this.s.startsWith(word, this.i)) { this.i += word.length; return v; }
    return this.fail();
  }
  value() {
    const c = this.s[this.i];
    if ((c === "{" || c === "[") && this.depth >= MAX_DEPTH) this.fail();
    if (c === "{") { this.depth++; const o = this.object(); this.depth--; return o; }
    if (c === "[") { this.depth++; const a = this.array(); this.depth--; return a; }
    if (c === '"') return this.string();
    if (c === "t") return this.lit("true", true);
    if (c === "f") return this.lit("false", false);
    if (c === "n") return this.lit("null", null);
    if (c === "N") return this.lit("NaN", NaN);
    if (c === "I") return this.lit("Infinity", new PyFloat(Infinity));
    if (c === "-" && this.s.startsWith("-Infinity", this.i)) return this.lit("-Infinity", new PyFloat(-Infinity));
    return this.number();
  }
  object() {
    const out = {};
    this.i++; this.ws();
    if (this.s[this.i] === "}") { this.i++; return out; }
    for (;;) {
      this.ws();
      if (this.s[this.i] !== '"') this.fail();
      const k = this.string();
      this.ws();
      if (this.s[this.i] !== ":") this.fail();
      this.i++; this.ws();
      const v = this.value();
      // a "__proto__" key is an ordinary key, as in Python (plain assignment would set the prototype)
      if (k === "__proto__") Object.defineProperty(out, k, { value: v, writable: true, enumerable: true, configurable: true });
      else out[k] = v;
      this.ws();
      if (this.s[this.i] === ",") { this.i++; continue; }
      if (this.s[this.i] === "}") { this.i++; return out; }
      this.fail();
    }
  }
  array() {
    const out = [];
    this.i++; this.ws();
    if (this.s[this.i] === "]") { this.i++; return out; }
    for (;;) {
      this.ws();
      out.push(this.value());
      this.ws();
      if (this.s[this.i] === ",") { this.i++; continue; }
      if (this.s[this.i] === "]") { this.i++; return out; }
      this.fail();
    }
  }
  string() {
    const m = /^"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"/.exec(this.s.slice(this.i));
    if (!m) this.fail();
    this.i += m[0].length;
    return JSON.parse(m[0]);
  }
  number() {
    const m = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?/.exec(this.s.slice(this.i));
    if (!m) this.fail();
    this.i += m[0].length;
    const v = Number(m[0]);
    return reviveNumber("", v, { source: m[0] });
  }
}

const NAMED = { '"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f" };

function quote(s, ensureAscii) {
  let out = '"';
  let start = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    const esc = c < 0x20 || c === 0x22 || c === 0x5c || (ensureAscii && c > 0x7e);
    if (!esc) continue;
    out += s.slice(start, i);
    const ch = s[i];
    out += NAMED[ch] ?? "\\u" + c.toString(16).padStart(4, "0");
    start = i + 1;
  }
  return out + s.slice(start) + '"';
}

function floatJson(v) {
  if (Number.isNaN(v)) return "NaN";
  if (v === Infinity) return "Infinity";
  if (v === -Infinity) return "-Infinity";
  return floatRepr(v);
}

export function dumps(v, { ensureAscii = true } = {}) {
  if (v === null || v === undefined) return "null";
  if (v === true) return "true";
  if (v === false) return "false";
  if (typeof v === "string") return quote(v, ensureAscii);
  if (typeof v === "number") return isInt(v) ? String(v) : floatJson(v);
  if (v instanceof PyFloat) return floatJson(v.v);
  if (v instanceof PyBigInt) return v.s;
  if (Array.isArray(v)) {
    if (!v.length) return "[]";
    return "[" + v.map((x) => dumps(x, { ensureAscii })).join(", ") + "]";
  }
  const keys = Object.keys(v);
  if (!keys.length) return "{}";
  return "{" + keys.map((k) => quote(k, ensureAscii) + ": " + dumps(v[k], { ensureAscii })).join(", ") + "}";
}

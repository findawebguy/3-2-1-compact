// Python string semantics needed for byte-identical output with the Python package (compact321).
// Python counts and slices strings by code point, JS by UTF-16 unit; Python's splitlines, strip, \s, \w,
// \b, \d, "." and multiline "^"/"$" differ from JS. Everything that must match Python goes through here.

const SURROGATE = /[\uD800-\uDFFF]/;

export function plen(s) {
  if (!SURROGATE.test(s)) return s.length;
  let n = 0;
  for (const _ of s) n++;
  return n;
}

// s[start:end] with Python semantics (negative indices, clamping), by code point
export function pslice(s, start, end) {
  if (!SURROGATE.test(s)) return s.slice(start ?? 0, end ?? s.length);
  const a = Array.from(s);
  return a.slice(start ?? 0, end ?? a.length).join("");
}

// str.splitlines(): \n \r \r\n \v \f \x1c \x1d \x1e \x85 \u2028 \u2029; no empty last item
const LINE_BREAK = /\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/;
export function splitlines(s) {
  if (!s) return [];
  const parts = s.split(LINE_BREAK);
  if (parts[parts.length - 1] === "") parts.pop();
  return parts;
}

// str.isspace() characters
export const WS_CHARS = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000";
const WS_SET = new Set(WS_CHARS);

function stripSet(chars) {
  return chars == null ? WS_SET : new Set(chars);
}

export function lstrip(s, chars) {
  const set = stripSet(chars);
  const a = Array.from(s);
  let i = 0;
  while (i < a.length && set.has(a[i])) i++;
  return i === 0 ? s : a.slice(i).join("");
}

export function rstrip(s, chars) {
  const set = stripSet(chars);
  const a = Array.from(s);
  let j = a.length;
  while (j > 0 && set.has(a[j - 1])) j--;
  return j === a.length ? s : a.slice(0, j).join("");
}

export function strip(s, chars) {
  return lstrip(rstrip(s, chars), chars);
}

export function isspace(ch) {
  return WS_SET.has(ch);
}

// Regex building blocks with Python's (Unicode str pattern) meaning; use with the "u" flag
export const RX = {
  S: "[\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]",
  NS: "[^\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]",
  W: "[\\p{L}\\p{N}_]",
  D: "\\p{Nd}",
  DOT: "[^\\n]",                    // "." without DOTALL
  BOL: "(?<![^\\n])",               // "^" with MULTILINE
  EOL: "(?=\\n|$)",                 // "$" with MULTILINE (no JS "m" flag)
  END: "(?=\\n?$)",                 // "$" without MULTILINE
};
RX.B = `(?:(?<=${RX.W})(?!${RX.W})|(?<!${RX.W})(?=${RX.W}))`;

// int() of a string of Unicode decimal digits (optional sign), as Python's int() reads it
const ND = /^\p{Nd}$/u;
function digitValue(ch) {
  const c = ch.codePointAt(0);
  if (c >= 48 && c <= 57) return c - 48;
  let k = 0;
  while (ND.test(String.fromCodePoint(c - k - 1))) k++;
  return k % 10;
}
export function pyInt(s) {
  let t = strip(s);
  let sign = 1;
  if (t.startsWith("-")) { sign = -1; t = t.slice(1); } else if (t.startsWith("+")) t = t.slice(1);
  let v = 0;
  for (const ch of t) {
    if (ch === "_") continue;
    v = v * 10 + digitValue(ch);
  }
  return sign * v;
}

// f"{n:,}" for an int
export function thousands(n) {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

// collections.Counter: insertion-ordered counts; mostCommon is a stable sort by count, descending
export class Counter extends Map {
  inc(k, n = 1) {
    this.set(k, (this.get(k) ?? 0) + n);
    return this;
  }
  mostCommon(n) {
    const items = [...this.entries()].sort((a, b) => b[1] - a[1]);
    return n === undefined ? items : items.slice(0, n);
  }
  total() {
    let s = 0;
    for (const v of this.values()) s += v;
    return s;
  }
}

// Python truthiness for JSON-shaped values
export function truthy(x) {
  if (x === null || x === undefined || x === false) return false;
  if (typeof x === "number") return x !== 0;
  if (typeof x === "string") return x.length > 0;
  if (Array.isArray(x)) return x.length > 0;
  if (x instanceof PyFloat) return x.v !== 0;
  if (x instanceof PyBigInt) return x.s !== "0";
  if (typeof x === "object") return Object.keys(x).length > 0;
  return Boolean(x);
}

// Numbers whose Python type JS cannot show: a float with an integer value (1.0), an int outside the safe range
export class PyFloat {
  constructor(v) { this.v = v; }
}
export class PyBigInt {
  constructor(s) { this.s = s; }
}

export function isInt(x) {
  return (typeof x === "number" && Number.isInteger(x) && Math.abs(x) < 1e21) || x instanceof PyBigInt;
}
export function isStr(x) {
  return typeof x === "string";
}
export function isDict(x) {
  return x !== null && typeof x === "object" && !Array.isArray(x) && !(x instanceof PyFloat) && !(x instanceof PyBigInt);
}

// repr(float)
export function floatRepr(v) {
  if (Number.isNaN(v)) return "nan";
  if (v === Infinity) return "inf";
  if (v === -Infinity) return "-inf";
  if (v === 0) return Object.is(v, -0) ? "-0.0" : "0.0";
  const neg = v < 0;
  const m = /^(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(Math.abs(v).toExponential());
  const digits = m[1] + (m[2] || "");
  const e = parseInt(m[3], 10);
  let out;
  if (e < -4 || e >= 16) {
    const mant = digits.length > 1 ? digits[0] + "." + digits.slice(1) : digits;
    const ae = Math.abs(e);
    out = mant + "e" + (e < 0 ? "-" : "+") + (ae < 10 ? "0" + ae : String(ae));
  } else if (e >= 0) {
    const intPart = digits.length > e + 1 ? digits.slice(0, e + 1) : digits + "0".repeat(e + 1 - digits.length);
    const frac = digits.length > e + 1 ? digits.slice(e + 1) : "0";
    out = intPart + "." + frac;
  } else {
    out = "0." + "0".repeat(-e - 1) + digits;
  }
  return (neg ? "-" : "") + out;
}

function strRepr(s) {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = q;
  for (const ch of s) {
    const c = ch.codePointAt(0);
    if (ch === q || ch === "\\") out += "\\" + ch;
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (c < 0x20 || c === 0x7f) out += "\\x" + c.toString(16).padStart(2, "0");
    else if (c > 0x7f && /^[\p{C}\p{Z}]$/u.test(ch)) {
      out += c <= 0xff ? "\\x" + c.toString(16).padStart(2, "0")
        : c <= 0xffff ? "\\u" + c.toString(16).padStart(4, "0") : "\\U" + c.toString(16).padStart(8, "0");
    } else out += ch;
  }
  return out + q;
}

// repr() of a JSON-shaped value
export function pyRepr(x) {
  if (x === null || x === undefined) return "None";
  if (x === true) return "True";
  if (x === false) return "False";
  if (typeof x === "string") return strRepr(x);
  if (x instanceof PyBigInt) return x.s;
  if (x instanceof PyFloat) return floatRepr(x.v);
  if (typeof x === "number") return isInt(x) ? String(x) : floatRepr(x);
  if (Array.isArray(x)) return "[" + x.map(pyRepr).join(", ") + "]";
  return "{" + Object.keys(x).map((k) => strRepr(k) + ": " + pyRepr(x[k])).join(", ") + "}";
}

// str() of a JSON-shaped value
export function pyStr(x) {
  return typeof x === "string" ? x : pyRepr(x);
}

// Port of compact321/embedder.py: turn embedders. Every backend must give the vectors the head was trained on
// (embeddinggemma-2 with the document prefix; stored as float16 in training, so vectors are rounded to float16).
//   OnnxEmbedder  ONNX Runtime inside this process (CPU; other execution providers where installed)
//   HttpEmbedder  an OpenAI-compatible /v1/embeddings server already running embeddinggemma-2
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { hubFolder } from "./hub.js";

export const DOC = "title: none | text: ";
export const QUERY = "task: search result | query: ";
export const MAX_CHARS = 6000;
export const MAX_TOKENS = 2048;
export const ONNX_REPO = "onnx-community/embeddinggemma-2-ONNX";
const VARIANTS = { fp32: "model", fp16: "model_fp16", int8: "model_quantized" };
const HERE = path.dirname(fileURLToPath(import.meta.url));

// Round to the nearest float16 value, ties to even (Math.f16round, which Node < 24 lacks).
function roundEven(y) {
  const f = Math.floor(y);
  const d = y - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
}
export function f16roundPoly(x) {
  if (!Number.isFinite(x) || x === 0) return x;
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  if (a >= 65520) return s * Infinity;
  let e = -14;
  if (a >= 2 ** -14) {
    e = Math.floor(Math.log2(a));
    if (2 ** e > a) e -= 1;
    else if (2 ** (e + 1) <= a) e += 1;
  }
  const q = 2 ** (e - 10);
  return s * roundEven(a / q) * q;
}
const f16round = typeof Math.f16round === "function" ? Math.f16round : f16roundPoly;

export function f16(v) {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = f16round(v[i]);
  return out;
}

export class OnnxEmbedder {
  // device: "cpu" or an ONNX Runtime execution provider name; precision: fp32 (default), fp16, int8
  static async create({ device = "cpu", precision = null, threads = 0, modelDir = null, repo = ONNX_REPO, log } = {}) {
    const ort = await import("onnxruntime-node");
    const { Tokenizer } = await import("tokenizers");
    precision = precision || (device === "cpu" ? "fp32" : "fp16");
    const variant = Object.prototype.hasOwnProperty.call(VARIANTS, precision) ? VARIANTS[precision] : null;
    if (!variant) throw new Error(`unknown precision ${precision}`);
    const files = [`onnx/${variant}.onnx`, `onnx/${variant}.onnx_data`, "tokenizer.json"];
    modelDir = modelDir || (await hubFolder(repo, files, { log }));
    const e = new OnnxEmbedder();
    e.ort = ort;
    e.tok = Tokenizer.fromFile(path.join(modelDir, "tokenizer.json"));
    e.tok.setTruncation(MAX_TOKENS);
    const so = { logSeverityLevel: 3, executionProviders: device === "cpu" ? ["cpu"] : [device, "cpu"] };
    if (threads) so.intraOpNumThreads = threads;
    e.sess = await ort.InferenceSession.create(path.join(modelDir, "onnx", `${variant}.onnx`), so);
    e.device = device;
    e.precision = precision;
    e.providers = so.executionProviders;
    e.empty = Object.fromEntries(e.sess.inputNames.filter((n) => n.endsWith("_features"))
      .map((n) => [n, new ort.Tensor("float32", new Float32Array(0), [0, 512])]));
    return e;
  }

  async embed(texts, prefix = null) {
    prefix = prefix === null ? DOC : prefix;
    const out = [];
    for (const t of texts) {
      const enc = await this.tok.encode(prefix + t);
      const ids = BigInt64Array.from(enc.getIds(), (x) => BigInt(x));
      const shape = [1, ids.length];
      const res = await this.sess.run({
        input_ids: new this.ort.Tensor("int64", ids, shape),
        attention_mask: new this.ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
        ...this.empty,
      }, ["sentence_embedding"]);
      out.push(f16(res.sentence_embedding.data));
    }
    return out;
  }
}

function tooLong(status, body) {
  const b = (body || "").toLowerCase();
  return [400, 413, 500].includes(status) && ["too large", "too long", "exceed", "context length", "context size"].some((w) => b.includes(w));
}

class HttpError extends Error {
  constructor(status, body) {
    super(`embeddings server HTTP ${status}`);
    this.status = status;
    this.body = body;
  }
}

// a URL safe to log: no user name, password, query or fragment
export function redactUrl(u) {
  try {
    const x = new URL(u);
    x.username = "";
    x.password = "";
    x.search = "";
    x.hash = "";
    return x.toString();
  } catch {
    return "<unparseable URL>";
  }
}

export class HttpEmbedder {
  constructor(url = "http://127.0.0.1:8001/v1/embeddings", { model = "embeddings", batch = 16, docPrefix = DOC, timeoutMs = 300000, dim = 768 } = {}) {
    Object.assign(this, { url, model, batch, docPrefix, timeoutMs, dim });
    this.device = "http";
    this.precision = "server";
    this.providers = [url];
  }

  async post(inputs) {
    const res = await fetch(this.url, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: this.model, input: inputs }), signal: AbortSignal.timeout(this.timeoutMs),
    });
    const text = await res.text();
    if (!res.ok) throw new HttpError(res.status, text);
    let r;
    try {
      r = JSON.parse(text);
    } catch {
      throw new Error("embeddings server answered with invalid JSON");
    }
    // one finite vector of the head's width per input, or nothing: a short or malformed answer must not
    // be taken for embeddings
    const data = Array.isArray(r?.data) ? r.data : null;
    if (!data || data.length !== inputs.length) {
      throw new Error(`embeddings server returned ${data ? data.length : "no"} vectors for ${inputs.length} inputs`);
    }
    const sorted = data.slice().sort((a, b) => (a?.index ?? 0) - (b?.index ?? 0));
    for (const d of sorted) {
      const v = d?.embedding;
      if (!Array.isArray(v) || v.length !== this.dim || !v.every((x) => typeof x === "number" && Number.isFinite(x))) {
        throw new Error(`embeddings server returned a vector that is not ${this.dim} finite numbers`);
      }
    }
    return sorted.map((d) => f16(d.embedding));
  }

  async one(text, prefix) {
    const a = Array.from(text);
    let c = a.length;
    for (let k = 0; k < 20; k++) {
      try {
        return (await this.post([prefix + a.slice(0, c).join("")]))[0];
      } catch (e) {
        if (c === 0 || !(e instanceof HttpError) || !tooLong(e.status, e.body)) throw e;
        c = Math.trunc(c * 0.75);
      }
    }
    throw new Error("text could not be embedded");
  }

  async embed(texts, prefix = null) {
    prefix = prefix === null ? this.docPrefix : prefix;
    const out = [];
    for (let i = 0; i < texts.length; i += this.batch) {
      const chunk = texts.slice(i, i + this.batch);
      try {
        out.push(...(await this.post(chunk.map((t) => prefix + t))));
      } catch (e) {
        if (!(e instanceof HttpError) || !tooLong(e.status, e.body)) throw e;
        for (const t of chunk) out.push(await this.one(t, prefix));
      }
    }
    return out;
  }
}

function fingerprint() {
  return JSON.parse(fs.readFileSync(path.join(HERE, "fingerprint.json"), "utf8"));
}

export function cosine(a, b) {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    d += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return d / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8);
}

// true if `embedder` produces the vectors the head was trained on (checked by output, not by name)
export async function verify(embedder, { minCosine = null, head = null } = {}) {
  const fp = head ? head.fingerprint : fingerprint();
  minCosine = minCosine ?? (head ? head.minCosine : 0.999);
  let v;
  try {
    v = (await embedder.embed([fp.text], fp.prefix))[0];
  } catch {
    return false;
  }
  if (v.length !== fp.vector.length) return false;
  return cosine(v, Float32Array.from(fp.vector)) >= minCosine;
}

async function getJson(url, timeoutMs = 3000) {
  const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

// An already-running OpenAI-compatible server that serves the head's embedder, verified by fingerprint.
// Only the servers the user listed (embedServers / COMPACT321_EMBED_SERVERS) are tried, never a default
// port: the fingerprint shows a server runs the right model, it does not show the server is trusted, and
// every turn of every session is sent to it. Never makes a server load a model: with llama-swap only models
// it already has loaded are tried.
export async function findServer({ servers = null, log = () => {}, head = null } = {}) {
  servers = servers || (process.env.COMPACT321_EMBED_SERVERS || "").split(/\s+/).filter(Boolean);
  for (let base of servers) {
    base = base.replace(/\/+$/, "");
    let ids;
    try {
      const running = (await getJson(base + "/running")).running || [];
      ids = running.filter((m) => m.state === undefined || m.state === null || m.state === "ready").map((m) => m.model);
    } catch {
      try {
        ids = ((await getJson(base + "/v1/models")).data || []).map((m) => m.id);
        if (ids.length > 1) continue;
      } catch {
        continue;
      }
    }
    ids = [...ids].sort((a, b) => Number(!a.toLowerCase().includes("embed")) - Number(!b.toLowerCase().includes("embed")));
    for (const mid of ids) {
      const e = new HttpEmbedder(base + "/v1/embeddings", { model: mid, docPrefix: head ? head.docPrefix : DOC, dim: head ? head.dim : 768 });
      if (await verify(e, { head })) {
        log(`compact321: session text will be embedded by ${redactUrl(base)} (model ${JSON.stringify(mid)}, fingerprint ok)`);
        return e;
      }
    }
  }
  return null;
}

// "auto" (a verified running server, else ONNX on CPU), "onnx:cpu", "onnx:cpu:int8", "onnx:<provider>",
// or the URL of an OpenAI-compatible embeddings server
export async function makeEmbedder(spec = "auto", { head = null, log = () => {}, ...kw } = {}) {
  const name = head ? head.name : "embeddinggemma-2";
  if (spec === "auto") {
    const found = await findServer({ head, log, servers: kw.servers });
    if (found) return found;
    if (head && !head.onnxEmbedder) {
      throw new Error(`No listed embeddings server serves ${name} (checked by fingerprint). Start one and set its URL as the embedder or list it in embedServers.`);
    }
    spec = "onnx:cpu";
  }
  if (spec.startsWith("http://") || spec.startsWith("https://")) {
    const url = spec.replace(/\/+$/, "").endsWith("/embeddings") ? spec : spec.replace(/\/+$/, "") + "/v1/embeddings";
    const e = new HttpEmbedder(url, { docPrefix: head ? head.docPrefix : DOC, model: kw.model, batch: kw.batch, dim: head ? head.dim : 768 });
    if (!(await verify(e, { head }))) {
      throw new Error(`The embeddings server at ${redactUrl(url)} (model ${JSON.stringify(e.model)}) did not produce ${name} vectors `
        + "matching the ones 3-2-1-compact was trained on. It may be a different model, a heavily quantized copy, or need a "
        + "different model name.");
    }
    return e;
  }
  const parts = spec.split(":");
  if (head && !head.onnxEmbedder) throw new Error(`The ${name} head needs its embedder behind a server (an http URL or "auto").`);
  if (parts[0] !== "onnx") throw new Error(`unknown embedder ${JSON.stringify(spec)}`);
  return OnnxEmbedder.create({ device: parts[1] || "cpu", precision: parts[2] || null, threads: kw.threads, modelDir: kw.modelDir, log });
}

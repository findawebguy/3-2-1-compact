// Port of compact321/heads.py: which head goes with which embedder (prefixes, vector width, clip length,
// fingerprint and the cosine an embedder's output must reach).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { hubFile } from "./hub.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT = "embeddinggemma-2";
export const NAMES = {
  "embeddinggemma-2": ["findawebguy/3-2-1-compact", "heads/embeddinggemma-2"],
  "nomic-embed-text-v1.5": ["findawebguy/3-2-1-compact-nomic-embed-text-v1.5", ""],
  "qwen3-embedding-0.6b": ["findawebguy/3-2-1-compact-qwen3-embedding-0.6b", ""],
  "bge-m3": ["findawebguy/3-2-1-compact-bge-m3", ""],
};

function headSpec(o) {
  return {
    name: DEFAULT, onnx: null, repo: null, folder: "",
    docPrefix: "title: none | text: ", queryPrefix: "task: search result | query: ",
    dim: 768, maxChars: 6000, maxTokens: 2048, minCosine: 0.999, keepThreshold: -1.0,
    fingerprint: null, onnxEmbedder: false, ...o,
  };
}

function gemma(onnx = null) {
  const fp = JSON.parse(fs.readFileSync(path.join(HERE, "fingerprint.json"), "utf8"));
  const [repo, folder] = NAMES[DEFAULT];
  const bundled = path.join(HERE, "..", "..", "heads", DEFAULT, "head.onnx");
  return headSpec({ onnx: onnx ?? (fs.existsSync(bundled) ? bundled : null), repo, folder, fingerprint: fp, onnxEmbedder: true });
}

function fromManifest(name, man, extra) {
  return headSpec({
    name, docPrefix: man.doc_prefix, queryPrefix: man.query_prefix, dim: man.dim, maxChars: man.max_chars,
    maxTokens: man.max_tokens, minCosine: man.min_cosine, keepThreshold: man.keep_threshold ?? -1.0,
    fingerprint: man.fingerprint, ...extra,
  });
}

const join = (folder, f) => `${folder}/${f}`.replace(/^\//, "");

export async function headPath(spec, opts = {}) {
  return spec.onnx || hubFile(spec.repo, join(spec.folder, "head.onnx"), opts);
}

// head: null (embeddinggemma-2), a head name, a folder with head.onnx + head.json, or a head.onnx file
export async function resolve(head = null, opts = {}) {
  if (head && typeof head === "object") return head;
  if (head === null || head === undefined || head === DEFAULT) return gemma();
  let manPath, onnx;
  if (fs.existsSync(head) && fs.statSync(head).isDirectory()) {
    manPath = path.join(head, "head.json");
    onnx = path.join(head, "head.onnx");
  } else if (fs.existsSync(head)) {
    manPath = path.join(path.dirname(head), "head.json");
    onnx = head;
  } else if (NAMES[head]) {
    const [repo, folder] = NAMES[head];
    const man = JSON.parse(fs.readFileSync(await hubFile(repo, join(folder, "head.json"), opts), "utf8"));
    return fromManifest(head, man, { repo, folder });
  } else {
    throw new Error(`unknown head ${JSON.stringify(head)}: a name (${Object.keys(NAMES).join(", ")}), a folder with head.onnx + head.json, or a .onnx file`);
  }
  if (!fs.existsSync(manPath)) return gemma(onnx);
  const man = JSON.parse(fs.readFileSync(manPath, "utf8"));
  return fromManifest(path.basename(path.dirname(path.resolve(onnx))), man, { onnx });
}

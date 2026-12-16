// Port of compact321/head.py: the trained head (ONNX, ~3M parameters) labels every turn of a session from
// its embedding sequence plus 10 code features.
import * as ort from "onnxruntime-node";
import { plen } from "./py.js";
import { LAB } from "./render.js";

export const KEEP_THRESHOLD = -1.0;

// the 10 code features of turn i of n (must match training)
export function feats(t, i, n) {
  const f = t.facts;
  const nz = f.exit_codes.some((c) => c !== 0);
  let res = 0;
  for (const r of t.results || []) res += plen(r);
  return [
    t.role === "user" ? 1 : 0, f.edited.length ? 1 : 0, f.viewed.length ? 1 : 0, f.commands.length ? 1 : 0, nz ? 1 : 0,
    f.exit_codes.length && !nz ? 1 : 0, Math.log1p(plen(t.text || "")) / 10, Math.log1p(res) / 12,
    i / Math.max(n - 1, 1), (t.calls || []).length / 4,
  ];
}

export class Head {
  static async create(onnxPath) {
    const h = new Head();
    h.sess = await ort.InferenceSession.create(onnxPath, {
      intraOpNumThreads: 1, interOpNumThreads: 1, logSeverityLevel: 3, executionProviders: ["cpu"],
    });
    return h;
  }

  // -> [labels, keep logits (Float32Array)] for every turn; emb: array of Float32Array
  async predict(turns, emb) {
    const n = turns.length;
    const dim = n ? emb[0].length : 0;
    const width = dim + 10;
    const x = new Float32Array(n * width);
    turns.forEach((t, i) => {
      x.set(emb[i], i * width);
      x.set(feats(t, i, n), i * width + dim);
    });
    const out = await this.sess.run({ features: new ort.Tensor("float32", x, [1, n, width]) });
    const [lo, ko] = this.sess.outputNames.map((k) => out[k]);
    const nl = lo.dims[2];
    const labels = [];
    for (let i = 0; i < n; i++) {
      let best = 0;
      for (let j = 1; j < nl; j++) if (lo.data[i * nl + j] > lo.data[i * nl + best]) best = j;
      labels.push(LAB[best]);
    }
    return [labels, Float32Array.from(ko.data.subarray(0, n))];
  }
}

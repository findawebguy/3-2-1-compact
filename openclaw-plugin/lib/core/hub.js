// Files from the Hugging Face Hub, pinned: every file the plugin may fetch is listed in pins.json with the
// repo commit it comes from and its SHA-256. A file is used only when its bytes match that hash, whether it
// is downloaded or reused from the huggingface_hub cache; anything not listed is refused.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { pipeline } from "node:stream/promises";
import { Readable } from "node:stream";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PINS = JSON.parse(fs.readFileSync(path.join(HERE, "pins.json"), "utf8"));
const DOWNLOAD_TIMEOUT_MS = 60 * 60 * 1000;   // a whole file, the 1.1 GB embedder included

export function cacheRoot() {
  return process.env.COMPACT321_CACHE || path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"), "compact321");
}

function hfHubCache() {
  if (process.env.HF_HUB_CACHE) return process.env.HF_HUB_CACHE;
  const home = process.env.HF_HOME || path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"), "huggingface");
  return path.join(home, "hub");
}

// the pinned revision and SHA-256 of `file` in `repo`; throws for anything not pinned
export function pinOf(repo, file) {
  const p = Object.prototype.hasOwnProperty.call(PINS, repo) ? PINS[repo] : null;
  const sha = p && Object.prototype.hasOwnProperty.call(p.files, file) ? p.files[file] : null;
  if (!p || !/^[0-9a-f]{40}$/.test(p.revision) || !/^[0-9a-f]{64}$/.test(sha || "")) {
    throw new Error(`${repo}/${file} is not a pinned file of this plugin version`);
  }
  return { revision: p.revision, sha256: sha };
}

async function sha256File(p) {
  const h = crypto.createHash("sha256");
  await pipeline(fs.createReadStream(p), h);
  return h.digest("hex");
}

// the huggingface_hub cache's copy of `file`, if it has one with the pinned hash (the pinned revision's
// snapshot first)
export async function findHfCopy(repo, file, pin) {
  const dir = path.join(hfHubCache(), "models--" + repo.replace("/", "--"), "snapshots");
  let snaps;
  try {
    snaps = fs.readdirSync(dir);
  } catch {
    return null;
  }
  snaps.sort((a, b) => Number(b === pin.revision) - Number(a === pin.revision));
  for (const s of snaps) {
    let real;
    try {
      real = fs.realpathSync(path.join(dir, s, file));
    } catch {
      continue;
    }
    if ((await sha256File(real)) === pin.sha256) return real;
  }
  return null;
}

function token() {
  return process.env.HF_TOKEN || process.env.HUGGING_FACE_HUB_TOKEN || null;
}

// path of pinned `file` from `repo` in our cache, downloaded (and checked) if missing
export async function hubFile(repo, file, { log = () => {} } = {}) {
  const pin = pinOf(repo, file);
  const dest = path.join(cacheRoot(), "hub", repo, pin.revision, file);
  if (fs.existsSync(dest)) return dest;   // only ever written after its hash matched
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const part = `${dest}.${process.pid}.${crypto.randomBytes(4).toString("hex")}.part`;
  try {
    const local = await findHfCopy(repo, file, pin);
    if (local) {
      try {
        fs.linkSync(local, part);
      } catch {
        fs.copyFileSync(local, part);
      }
    } else {
      const url = `https://huggingface.co/${repo}/resolve/${pin.revision}/${file}`;
      const signal = AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS);
      // anonymous first; the token (private repos) only if the Hub asks for it
      let res = await fetch(url, { redirect: "follow", signal });
      if ([401, 403, 404].includes(res.status) && token()) {
        await res.body?.cancel();
        res = await fetch(url, { headers: { Authorization: `Bearer ${token()}` }, redirect: "follow", signal });
      }
      if (!res.ok) throw new Error(`download failed: ${repo}/${file} (HTTP ${res.status})`);
      log(`compact321: downloading ${repo}/${file}`);
      await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(part, { mode: 0o644 }));
      const got = await sha256File(part);
      if (got !== pin.sha256) throw new Error(`checksum mismatch for ${repo}/${file}: refusing it`);
    }
    fs.renameSync(part, dest);
    return dest;
  } finally {
    fs.rmSync(part, { force: true });
  }
}

// a local folder of real files (ONNX Runtime refuses external weights behind the huggingface_hub cache's
// symlinks) holding the pinned `files` of `repo`
export async function hubFolder(repo, files, opts = {}) {
  let dir = null;
  for (const f of files) {
    const p = await hubFile(repo, f, opts);
    dir = dir || p.slice(0, p.length - f.length - 1);
  }
  return dir;
}

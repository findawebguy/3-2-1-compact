/**
 * In-process 3-2-1-compact: the same methods as the sidecar client (client.js), backed by lib/core
 * (the JS port of the compact321 Python package). No service to run.
 *
 * The Compactor (head + embedder) loads in the background on first use. Until it is ready, assemble and
 * seed fail fast (the engine passes the conversation through unchanged), and embed/compact/recall wait for
 * it within their timeouts.
 */
// lib/core is imported on first use, so sidecar mode never loads onnxruntime-node or tokenizers.
const loadCore = () => import("./core/compactor.js");
const KEEP_RECENT_TOKENS = 8000; // = core/compactor.js KEEP_RECENT_TOKENS

function withTimeout(promise, timeoutMs, what) {
  if (!timeoutMs) return promise;
  let timer;
  const t = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what} timed out after ${timeoutMs}ms`)), timeoutMs);
    timer.unref?.();
  });
  return Promise.race([promise, t]).finally(() => clearTimeout(timer));
}

function int(v, fallback) {
  const n = Math.trunc(Number(v));
  return Number.isFinite(n) ? n : fallback;
}

export const RETRY_MIN_MS = 30_000;
export const RETRY_MAX_MS = 300_000;

export function createLocalClient({
  cfg, logger, createCompactor = async (opts) => (await loadCore()).Compactor.create(opts),
  now = () => Date.now(), retryMinMs = RETRY_MIN_MS, retryMaxMs = RETRY_MAX_MS,
}) {
  const log = (m) => logger?.info?.(`[compact-321] ${m}`);
  let compactor = null;
  let loading = null;
  let lastError = null;
  // after a failed load: no new attempt before retryAt (30 s, doubling up to 5 min), so a down embedder
  // costs one attempt and one warning per interval instead of one per turn
  let failures = 0;
  let retryAt = 0;
  const marks = new Map(); // session -> last mismatch/tolerated marks already logged

  function backoffError(what) {
    const sec = Math.max(1, Math.ceil((retryAt - now()) / 1000));
    return new Error(`${what}: 3-2-1-compact unavailable (${lastError?.message ?? "load failed"}; next try in ${sec} s)`);
  }

  function start() {
    if (compactor || loading) return loading;
    if (failures && now() < retryAt) return null;
    const t0 = Date.now();
    loading = createCompactor({
      embedder: cfg.embedder,
      head: cfg.head || null,
      maxSessions: cfg.maxSessions,
      maxBytes: (cfg.maxMemoryMB ?? 512) * 2 ** 20,
      threads: cfg.threads,
      servers: cfg.embedServers,
      model: cfg.embedModel || undefined,
      log,
    }).then(
      (c) => {
        compactor = c;
        loading = null;
        lastError = null;
        failures = 0;
        log(`loaded in ${Date.now() - t0} ms: embedder ${c.embedder.device}/${c.embedder.precision} head ${c.spec.name}`);
        return c;
      },
      (err) => {
        loading = null;
        lastError = err;
        failures += 1;
        const wait = Math.min(retryMaxMs, retryMinMs * 2 ** (failures - 1));
        retryAt = now() + wait;
        logger?.warn?.(`[compact-321] load failed (attempt ${failures}, next try in ${Math.round(wait / 1000)} s): ${err?.message ?? err}`);
        throw err;
      },
    );
    return loading;
  }

  async function ready(timeoutMs, what) {
    if (compactor) return compactor;
    const p = start();
    if (!p) throw backoffError(what);
    return withTimeout(p, timeoutMs, `${what} (3-2-1-compact still loading)`);
  }

  function readyNow(what) {
    if (compactor) return compactor;
    const p = start();
    if (!p) throw backoffError(what);
    p.catch(() => {});
    throw new Error(`${what}: 3-2-1-compact is still loading${lastError ? ` (last error: ${lastError.message})` : ""}`);
  }

  // content-free lines for the assemble events the sidecar's /history recorded: a mismatch (the transcript
  // no longer starts with the compacted turns; the stored compaction is dropped) and a tolerated change
  // (same turns, only text re-stamped; the compaction is kept)
  function logAssembleEvents(c, session) {
    const s = c.sessions?.get?.(session);
    if (!s) return;
    const seen = marks.get(session) ?? {};
    const m = s.last_mismatch;
    if (m && seen.mismatch !== m) {
      seen.mismatch = m;
      logger?.warn?.(`[compact-321] assemble-mismatch session=${session} cut=${m.cut} first_diff_turn=${m.first_diff_turn} ` +
        `assemble_turns=${m.assemble_turns} assemble_messages=${m.assemble_messages} (stored compaction dropped)`);
    }
    const t = s.tolerated;
    if (t && seen.tolerated !== t.count) {
      seen.tolerated = t.count;
      log(`assemble-tolerated session=${session} count=${t.count} changed_turns=${(t.changed_turns ?? []).length}`);
    }
    marks.delete(session);
    marks.set(session, seen);
    if (marks.size > 1024) marks.delete(marks.keys().next().value);
  }

  return {
    start() {
      start()?.catch(() => {});
    },
    // true once loaded; waits up to timeoutMs while a load is running, false at once during a backoff
    async waitReady(timeoutMs) {
      try {
        await ready(timeoutMs, "wait");
        return true;
      } catch {
        return false;
      }
    },
    async health() {
      return compactor
        ? { ok: true, sessions: compactor.sessions.size, embedder: `${compactor.embedder.device}/${compactor.embedder.precision}` }
        : { ok: false, loading: Boolean(loading), error: lastError?.message ?? null, failures,
          retryInMs: failures ? Math.max(0, retryAt - now()) : 0 };
    },
    async embedTurn({ session, messages }, { timeoutMs } = {}) {
      const c = await ready(timeoutMs, "embed");
      return withTimeout(c.embed(session, messages), timeoutMs, "embed");
    },
    async compact({ session, messages, keep_recent_tokens, focus, force, summary_budget_tokens }, { timeoutMs } = {}) {
      const c = await ready(timeoutMs, "compact");
      const cap = int(summary_budget_tokens, 0);
      return withTimeout(c.compact(session, messages, null, {
        keepRecentTokens: int(keep_recent_tokens, KEEP_RECENT_TOKENS), focus: int(focus, 3), force: Boolean(force),
        summaryBudgetTokens: cap > 0 ? cap : null,
      }), timeoutMs, "compact");
    },
    async assemble({ session, messages }) {
      const c = readyNow("assemble");
      const res = await c.assemble(session, messages);
      try {
        logAssembleEvents(c, session);
      } catch {
        // logging must never affect assembly
      }
      return res;
    },
    async seed({ session, messages, summary, boundary }) {
      return readyNow("seed").seed(session, messages, summary, boundary ?? 0);
    },
    async recall({ session, query, ids, k, messages }, { timeoutMs } = {}) {
      const c = await ready(timeoutMs, "recall");
      return withTimeout(c.recall(session, { query: query ?? null, ids: ids ?? null, k: int(k, 5), messages: messages ?? null }),
        timeoutMs, "recall");
    },
    stats() {
      return compactor ? compactor.stats() : [];
    },
  };
}

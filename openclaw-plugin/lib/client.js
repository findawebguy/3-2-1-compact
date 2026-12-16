/**
 * HTTP client for the 3-2-1-compact sidecar.
 *
 * All POST endpoints require `Authorization: Bearer <token>`.
 * `GET /health` requires no token.
 */

function combineAbortSignal(timeoutMs, externalSignal) {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort(new Error(`sidecar request timed out after ${timeoutMs}ms`));
  }, timeoutMs);
  timer.unref?.();

  let onExternalAbort;
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timer);
      controller.abort(externalSignal.reason ?? new Error("aborted"));
    } else {
      onExternalAbort = () => controller.abort(externalSignal.reason ?? new Error("aborted"));
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    cleanup() {
      clearTimeout(timer);
      if (externalSignal && onExternalAbort) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    },
  };
}

export function createSidecarClient({ baseUrl, token, fetchImpl = globalThis.fetch }) {
  const normalizedBase = String(baseUrl || "").replace(/\/+$/, "");

  async function requestJson(method, path, { body, timeoutMs, signal, auth = true } = {}) {
    if (typeof fetchImpl !== "function") {
      throw new Error("global fetch is unavailable");
    }
    const headers = { Accept: "application/json" };
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (auth && token) {
      headers.Authorization = `Bearer ${token}`;
    }

    const { signal: combinedSignal, cleanup } = combineAbortSignal(timeoutMs ?? 5000, signal);
    try {
      const res = await fetchImpl(`${normalizedBase}${path}`, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: combinedSignal,
      });

      const rawText = await res.text();
      let parsed;
      try {
        parsed = rawText ? JSON.parse(rawText) : {};
      } catch {
        throw new Error(`sidecar ${method} ${path} returned non-JSON (HTTP ${res.status})`);
      }

      if (!res.ok) {
        const msg =
          parsed && typeof parsed.error === "string" && parsed.error
            ? parsed.error
            : `HTTP ${res.status}`;
        const err = new Error(`sidecar ${method} ${path} failed (${res.status}): ${msg}`);
        err.status = res.status;
        throw err;
      }

      return parsed;
    } finally {
      cleanup();
    }
  }

  return {
    health(timeoutMs = 2000, signal) {
      return requestJson("GET", "/health", { timeoutMs, signal, auth: false });
    },
    embedTurn({ session, messages }, { timeoutMs = 10000, signal } = {}) {
      return requestJson("POST", "/embed-turn", {
        body: { session, messages },
        timeoutMs,
        signal,
      });
    },
    compact({ session, messages, keep_recent_tokens, focus, force, summary_budget_tokens }, { timeoutMs = 60000, signal } = {}) {
      const payload = { session, messages };
      if (typeof keep_recent_tokens === "number") payload.keep_recent_tokens = keep_recent_tokens;
      if (Number.isInteger(summary_budget_tokens) && summary_budget_tokens > 0) payload.summary_budget_tokens = summary_budget_tokens;
      if (typeof focus === "number") payload.focus = focus;
      if (force === true) payload.force = true;
      return requestJson("POST", "/compact", {
        body: payload,
        timeoutMs,
        signal,
      });
    },
    assemble({ session, messages }, { timeoutMs = 2000, signal } = {}) {
      return requestJson("POST", "/assemble", {
        body: { session, messages },
        timeoutMs,
        signal,
      });
    },
    seed({ session, messages, summary, boundary }, { timeoutMs = 5000, signal } = {}) {
      return requestJson("POST", "/seed", {
        body: { session, messages, summary, boundary },
        timeoutMs,
        signal,
      });
    },
    recall({ session, query, ids, k, messages }, { timeoutMs = 5000, signal } = {}) {
      const payload = { session };
      if (typeof query === "string" && query.trim()) payload.query = query.trim();
      if (Array.isArray(ids) && ids.length > 0) payload.ids = ids;
      if (typeof k === "number") payload.k = k;
      if (Array.isArray(messages) && messages.length > 0) payload.messages = messages;
      return requestJson("POST", "/recall", {
        body: payload,
        timeoutMs,
        signal,
      });
    },
  };
}

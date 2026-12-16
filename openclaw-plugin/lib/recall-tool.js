/**
 * `recall_turns` tool factory for 3-2-1-compact.
 *
 * Uses the tool context's `sessionId` to query POST /recall on the sidecar
 * either by semantic `query` or by explicit turn `ids`. If the sidecar returns
 * empty turns (e.g. after a sidecar restart) and the plugin has cached or
 * persisted session messages, it retries once passing `messages` so `serve.py`
 * can re-ingest them on demand.
 */

function formatTurns(turns, maxChars) {
  if (!Array.isArray(turns) || turns.length === 0) {
    return "No matching turns found in this session.";
  }

  const blocks = turns.map((t) => {
    const id = t?.id !== undefined ? `T${t.id}` : "T?";
    const label = typeof t?.label === "string" && t.label ? t.label : "turn";
    const score =
      typeof t?.score === "number" && Number.isFinite(t.score)
        ? ` score=${t.score.toFixed(3)}`
        : "";
    const text = typeof t?.text === "string" ? t.text : "";
    return `[${id} | ${label}${score}]\n${text}`;
  });

  const joined = blocks.join("\n\n---\n\n");
  if (joined.length <= maxChars) return joined;

  const suffix = `\n\n[...truncated at ${maxChars} chars...]`;
  const budget = Math.max(0, maxChars - suffix.length);
  return `${joined.slice(0, budget)}${suffix}`;
}

export function createRecallToolFactory({ cfg, client, getSessionMessages, logger }) {
  return (ctx) => ({
    name: "recall_turns",
    label: "Recall Turns",
    description:
      "Retrieve earlier turns from the current session (including turns omitted during compaction) " +
      "by topic query or by explicit turn IDs (e.g. ids: [7, 12] for T7 and T12).",
    parameters: {
      type: "object",
      additionalProperties: false,
      properties: {
        query: {
          type: "string",
          description: "Semantic search query describing the earlier work, decision, file, or error to recall.",
        },
        ids: {
          type: "array",
          items: { type: "integer", minimum: 0 },
          description: "Specific integer turn IDs to fetch verbatim (e.g. [7, 12] for T7 and T12).",
        },
        k: {
          type: "integer",
          minimum: 1,
          maximum: 20,
          description: "Maximum number of turns to return for a query (default 5, max 20).",
        },
      },
    },

    async execute(_toolCallId, params, signal) {
      const sessionId = ctx?.sessionId;
      if (!sessionId) {
        return {
          content: [
            {
              type: "text",
              text: "Error: recall_turns requires an active sessionId, which was not provided by the host.",
            },
          ],
        };
      }

      const query = typeof params?.query === "string" ? params.query.trim() : "";
      const ids = Array.isArray(params?.ids)
        ? params.ids.filter((n) => Number.isInteger(n) && n >= 0)
        : [];
      const k =
        Number.isInteger(params?.k) && params.k >= 1
          ? Math.min(20, params.k)
          : undefined;

      if (!query && ids.length === 0) {
        return {
          content: [
            {
              type: "text",
              text: "Error: provide either a non-empty `query` string or a non-empty `ids` array of turn numbers.",
            },
          ],
        };
      }

      const basePayload = {
        session: sessionId,
        ...(query ? { query } : {}),
        ...(ids.length > 0 ? { ids } : {}),
        ...(k !== undefined ? { k } : {}),
      };

      const mode = ids.length > 0 ? "ids" : "query";
      const t0 = Date.now();
      try {
        let res = await client.recall(basePayload, { timeoutMs: cfg.recallTimeoutMs, signal });
        if ((!Array.isArray(res?.turns) || res.turns.length === 0) && typeof getSessionMessages === "function") {
          const cachedMessages = await getSessionMessages(sessionId, ctx);
          if (Array.isArray(cachedMessages) && cachedMessages.length > 0) {
            res = await client.recall(
              { ...basePayload, messages: cachedMessages },
              { timeoutMs: cfg.compactTimeoutMs, signal },
            );
          }
        }
        const turnsCount = Array.isArray(res?.turns) ? res.turns.length : 0;
        logger?.info?.(
          `[compact-321] POST /recall 200 session=${sessionId} mode=${mode} ` +
            `n_ids=${ids.length} turns=${turnsCount} ms=${Date.now() - t0}`,
        );
        const text = formatTurns(res?.turns, cfg.maxRecallChars);
        return {
          content: [{ type: "text", text }],
        };
      } catch (err) {
        logger?.warn?.(`[compact-321] POST /recall failed session=${sessionId} mode=${mode}: ${err?.message ?? err}`);
        return {
          content: [
            {
              type: "text",
              text: `Error: recall_turns failed (3-2-1-compact): ${err?.message ?? err}`,
            },
          ],
        };
      }
    },
  });
}

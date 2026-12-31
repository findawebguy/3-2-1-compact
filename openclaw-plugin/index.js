import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
import { delegateCompactionToRuntime } from "openclaw/plugin-sdk/core";
import { readSessionTranscriptVisibleMessageDelta } from "openclaw/plugin-sdk/context-engine-transcript-runtime";
import { readSessionTranscriptEvents } from "openclaw/plugin-sdk/session-transcript-runtime";
import { resolveConfig, safeUrl, servesAgentDir } from "./lib/config.js";
import { createSidecarClient } from "./lib/client.js";
import { createLocalClient } from "./lib/local-client.js";
import { createCompact321Engine } from "./lib/engine.js";
import { createRecallToolFactory } from "./lib/recall-tool.js";
import { readActiveTranscriptWith } from "./lib/transcript.js";
import { createStateStore } from "./lib/state-store.js";
import os from "node:os";
import path from "node:path";

function readFullTranscriptFromHost(params) {
  return readActiveTranscriptWith(
    readSessionTranscriptEvents,
    params,
    readSessionTranscriptVisibleMessageDelta,
  );
}

export default definePluginEntry({
  id: "compact-321",
  name: "3-2-1 Compact Context Engine",
  description:
    "Owns session compaction with 3-2-1-compact (in-process, or through a sidecar) and provides the recall_turns tool.",
  register(api) {
    const cfg = resolveConfig(api?.pluginConfig);
    const client = cfg.sidecarUrl
      ? createSidecarClient({ baseUrl: cfg.sidecarUrl, token: cfg.token })
      : createLocalClient({ cfg, logger: api?.logger });
    client.start?.();

    const stateDir = cfg.stateDir
      || path.join(process.env.OPENCLAW_STATE_DIR || path.join(os.homedir(), ".openclaw"), "compact-321-state");
    const stateStore = cfg.persistState ? createStateStore({ dir: stateDir }) : null;

    const engine = createCompact321Engine({
      cfg,
      client,
      stateStore,
      delegateCompaction: delegateCompactionToRuntime,
      readFullTranscript: readFullTranscriptFromHost,
      logger: api?.logger,
    });

    // Agents this plugin does not serve keep OpenClaw's own handling of the running turn: the host drops it for
    // every engine that declares activeTurnProjection.
    const { activeTurnProjection: _unused, ...plainInfo } = engine.info;
    const plainEngine = { ...engine, info: plainInfo };
    api.registerContextEngine("compact-321", (ctx) =>
      (servesAgentDir(cfg, ctx?.agentDir) ? engine : plainEngine));
    api.registerTool(
      createRecallToolFactory({
        cfg,
        client,
        getSessionMessages: async (sessionId, ctx) => {
          const cached = engine.getCachedMessages?.(sessionId);
          if (Array.isArray(cached) && cached.length > 0) return cached;
          return readFullTranscriptFromHost({
            sessionId,
            sessionKey: ctx?.sessionKey,
            agentId: ctx?.agentId,
          });
        },
        logger: api?.logger,
      }),
      { names: ["recall_turns"] },
    );

    const scope = cfg.agents ? `agents=[${[...cfg.agents].join(",")}]` : "agents=<all>";
    const mode = cfg.sidecarUrl
      ? `sidecar=${safeUrl(cfg.sidecarUrl)} token=${cfg.token ? "configured" : "MISSING"}`
      : `in-process embedder=${safeUrl(cfg.embedder)}${cfg.embedModel ? ` model=${cfg.embedModel}` : ""} head=${cfg.head || "default"} threads=${cfg.threads}`;
    api?.logger?.info?.(
      `[compact-321] registered ${mode} ${scope} ` +
        `keepRecentTokens=${cfg.keepRecentTokens} focus=${cfg.focus} ` +
        `compactInFlight=${cfg.compactInFlight} summaryMaxTokens=${cfg.summaryMaxTokens} ` +
        `state=${stateStore ? stateDir : "off"}`,
    );
  },
});

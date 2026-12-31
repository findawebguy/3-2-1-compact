export const DEFAULTS = {
  // "" = run 3-2-1-compact inside this process (no service); a URL = use a 3-2-1-compact HTTP sidecar instead
  sidecarUrl: "",
  token: "",
  embedder: "auto",
  embedModel: "",
  embedServers: [],
  head: "",
  threads: 4,
  maxSessions: 64,
  maxMemoryMB: 512,
  tokenEnvVar: "COMPACT_321_TOKEN",
  agents: [],
  keepRecentTokens: 8000,
  // cap on the summary part of a compaction, in tokens (0 = no cap); over it, low-value kept turns are omitted first
  summaryMaxTokens: 0,
  // keep each session's last compaction on disk so a gateway restart does not lose it ("" = default folder)
  persistState: true,
  // memory-flush / dreaming runs that carry a compacted session's history get that session's compacted view
  compactInternalRuns: true,
  stateDir: "",
  focus: 3,
  embedTimeoutMs: 10000,
  compactTimeoutMs: 60000,
  assembleTimeoutMs: 2000,
  recallTimeoutMs: 5000,
  maxRecallChars: 40000,
  requestCompactionAt: 0.9,
  // per-agent values for keepRecentTokens, requestCompactionAt and summaryMaxTokens, e.g. for an agent on a small window
  agentOverrides: {},
  // experimental, off: size compactions on small windows from an inferred prompt overhead; the inference can be
  // far off in tool-heavy sessions, so prefer agentOverrides
  autoSizeSmallWindows: false,
  fallbackToRuntimeCompaction: true,
  compactInFlight: false,
};

function positiveInt(value, fallback) {
  return Number.isInteger(value) && value > 0 ? value : fallback;
}

function shareOf(value, fallback) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1 ? value : fallback;
}

function nonNegativeInt(value, fallback) {
  return Number.isInteger(value) && value >= 0 ? value : fallback;
}

// a URL safe to log (no user name, password, query or fragment); anything else is returned as is
export function safeUrl(u) {
  if (typeof u !== "string" || !/^https?:\/\//i.test(u)) return u;
  try {
    const x = new URL(u);
    x.username = "";
    x.password = "";
    x.search = "";
    x.hash = "";
    return x.toString().replace(/\/$/, "");
  } catch {
    return "<unparseable URL>";
  }
}

export function resolveConfig(pluginConfig = {}, env = process.env) {
  const raw = pluginConfig && typeof pluginConfig === "object" ? pluginConfig : {};
  const sidecarUrl =
    typeof raw.sidecarUrl === "string" && raw.sidecarUrl.trim()
      ? raw.sidecarUrl.trim().replace(/\/+$/, "")
      : DEFAULTS.sidecarUrl;
  const str = (v, fallback) => (typeof v === "string" && v.trim() ? v.trim() : fallback);
  const embedServers = Array.isArray(raw.embedServers)
    ? raw.embedServers.filter((u) => typeof u === "string" && u.trim()).map((u) => u.trim().replace(/\/+$/, ""))
    : DEFAULTS.embedServers;
  const tokenEnvVar =
    typeof raw.tokenEnvVar === "string" && raw.tokenEnvVar.trim()
      ? raw.tokenEnvVar.trim()
      : DEFAULTS.tokenEnvVar;
  const configuredToken = typeof raw.token === "string" ? raw.token.trim() : "";
  const envToken = typeof env?.[tokenEnvVar] === "string" ? env[tokenEnvVar].trim() : "";
  const token = configuredToken || envToken;

  const agentsList = Array.isArray(raw.agents)
    ? raw.agents
        .filter((a) => typeof a === "string" && a.trim().length > 0)
        .map((a) => a.trim())
    : [];

  return {
    sidecarUrl,
    token,
    tokenEnvVar,
    embedder: str(raw.embedder, DEFAULTS.embedder),
    embedModel: str(raw.embedModel, DEFAULTS.embedModel),
    embedServers: embedServers.length ? embedServers : null,
    head: str(raw.head, DEFAULTS.head),
    threads: nonNegativeInt(raw.threads, DEFAULTS.threads),
    maxSessions: positiveInt(raw.maxSessions, DEFAULTS.maxSessions),
    maxMemoryMB: nonNegativeInt(raw.maxMemoryMB, DEFAULTS.maxMemoryMB),
    agents: agentsList.length > 0 ? new Set(agentsList) : null,
    keepRecentTokens: nonNegativeInt(raw.keepRecentTokens, DEFAULTS.keepRecentTokens),
    summaryMaxTokens: nonNegativeInt(raw.summaryMaxTokens, DEFAULTS.summaryMaxTokens),
    persistState: typeof raw.persistState === "boolean" ? raw.persistState : DEFAULTS.persistState,
    compactInternalRuns: typeof raw.compactInternalRuns === "boolean" ? raw.compactInternalRuns : DEFAULTS.compactInternalRuns,
    stateDir: str(raw.stateDir, DEFAULTS.stateDir),
    focus: positiveInt(raw.focus, DEFAULTS.focus),
    embedTimeoutMs: positiveInt(raw.embedTimeoutMs, DEFAULTS.embedTimeoutMs),
    compactTimeoutMs: positiveInt(raw.compactTimeoutMs, DEFAULTS.compactTimeoutMs),
    assembleTimeoutMs: positiveInt(raw.assembleTimeoutMs, DEFAULTS.assembleTimeoutMs),
    recallTimeoutMs: positiveInt(raw.recallTimeoutMs, DEFAULTS.recallTimeoutMs),
    maxRecallChars: positiveInt(raw.maxRecallChars, DEFAULTS.maxRecallChars),
    requestCompactionAt: shareOf(raw.requestCompactionAt, DEFAULTS.requestCompactionAt),
    agentOverrides: resolveOverrides(raw.agentOverrides),
    autoSizeSmallWindows: raw.autoSizeSmallWindows === true,
    fallbackToRuntimeCompaction:
      typeof raw.fallbackToRuntimeCompaction === "boolean"
        ? raw.fallbackToRuntimeCompaction
        : DEFAULTS.fallbackToRuntimeCompaction,
    compactInFlight:
      typeof raw.compactInFlight === "boolean"
        ? raw.compactInFlight
        : DEFAULTS.compactInFlight,
  };
}

// agentOverrides: { "<agentId>": { keepRecentTokens?, requestCompactionAt?, summaryMaxTokens? } }; invalid values are dropped
function resolveOverrides(raw) {
  const out = {};
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return out;
  for (const [agent, o] of Object.entries(raw)) {
    if (!agent.trim() || !o || typeof o !== "object" || Array.isArray(o)) continue;
    const v = {};
    if (Number.isInteger(o.keepRecentTokens) && o.keepRecentTokens >= 0) v.keepRecentTokens = o.keepRecentTokens;
    if (Number.isInteger(o.summaryMaxTokens) && o.summaryMaxTokens >= 0) v.summaryMaxTokens = o.summaryMaxTokens;
    const share = shareOf(o.requestCompactionAt, undefined);
    if (share !== undefined) v.requestCompactionAt = share;
    if (Object.keys(v).length) out[agent.trim()] = v;
  }
  return out;
}

/** The compaction settings for one agent: its agentOverrides entry over the plugin-wide values. */
export function settingsFor(cfg, agentId) {
  const o = (agentId && cfg.agentOverrides?.[agentId]) || {};
  return {
    keepRecentTokens: o.keepRecentTokens ?? cfg.keepRecentTokens,
    requestCompactionAt: o.requestCompactionAt ?? cfg.requestCompactionAt,
    summaryMaxTokens: o.summaryMaxTokens ?? cfg.summaryMaxTokens,
  };
}

/**
 * Extract the agent ID from an explicit agentId or an OpenClaw sessionKey ("agent:<id>:...").
 */
export function extractAgentId(sessionKey, explicitAgentId) {
  if (typeof explicitAgentId === "string" && explicitAgentId.trim()) {
    return explicitAgentId.trim();
  }
  if (typeof sessionKey === "string") {
    const match = /^agent:([^:]+):/.exec(sessionKey);
    if (match?.[1]) return match[1];
  }
  return undefined;
}

/** Whether the agent of an agent folder (".../agents/<id>/agent") is served; true when the folder says nothing. */
export function servesAgentDir(cfg, agentDir) {
  const id = typeof agentDir === "string" ? /[\\/]agents[\\/]([^\\/]+)[\\/]agent[\\/]?$/.exec(agentDir)?.[1] : undefined;
  return !cfg.agents || !id || cfg.agents.has(id);
}

/**
 * Returns true for OpenClaw ephemeral internal/system sessions (such as preflight
 * memory_flush runs or dreaming narratives) that should pass through untouched.
 */
export function isInternalSystemSession(sessionKey, sessionId) {
  if (typeof sessionKey === "string") {
    const lower = sessionKey.toLowerCase();
    if (lower.includes(":internal-session-effects:") || lower.includes(":dreaming-narrative-")) {
      return true;
    }
  }
  if (typeof sessionId === "string") {
    const lowerId = sessionId.toLowerCase();
    if (
      lowerId.startsWith("internal-session-effects-") ||
      lowerId.startsWith("dreaming-narrative-")
    ) {
      return true;
    }
  }
  return false;
}

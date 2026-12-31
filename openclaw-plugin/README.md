# 3-2-1-compact for OpenClaw

Context compaction for OpenClaw with no language model at runtime.

When a session gets too long, OpenClaw normally asks the model to read the whole history and write a
summary. On a local model that takes a minute or more and ties up the model the agent needs. This
plugin replaces that step: a small classifier labels each turn from its embedding as the session goes,
and the compacted session is assembled by code in milliseconds. Every turn stays indexed, so the agent
can fetch any earlier turn back with the `recall_turns` tool.

- **Fast:** compaction takes milliseconds; the only per-turn cost is one embedding, in the background.
- **Nothing generated:** the summary is built from the session itself, so it cannot invent facts.
- **Nothing lost:** omitted and shortened turns can be recalled by id or by topic.
- **Local:** an embedding model (embeddinggemma-2) and a ~3M-parameter head, both run inside OpenClaw
  or on an embeddings server you choose. No API calls.

Results, the design and the Python package are on the model card:
[findawebguy/3-2-1-compact](https://huggingface.co/findawebguy/3-2-1-compact). Scores come from the
[KeepSake](https://huggingface.co/datasets/findawebguy/KeepSake) benchmark (80 public coding-agent
sessions compacted to 20% and 10% of their size).

## Requirements

- OpenClaw 2026.12.1 or later.
- About 1.5 GB of free memory if the embedder runs inside OpenClaw (the default), or an
  OpenAI-compatible embeddings server running embeddinggemma-2 (for example llama.cpp
  `llama-server --embedding`).

## Install

```bash
openclaw plugins install clawhub:openclaw-compact-321
```

Then make it the context engine in `openclaw.json` and choose the agents it serves:

```json
"plugins": {
  "slots": { "contextEngine": "compact-321" },
  "entries": {
    "compact-321": {
      "enabled": true,
      "config": { "agents": ["main"] }
    }
  }
}
```

Add `recall_turns` to each served agent's tool allowlist, then restart the gateway. If you use
`plugins.allow`, add `compact-321` there too.

## Settings

| Key | Default | What it does |
|---|---|---|
| `agents` | all | the agents it serves; the others keep OpenClaw's own compaction |
| `embedder` | `auto` | `auto`, `onnx:cpu`, `onnx:cpu:int8`, or the URL of an OpenAI-compatible embeddings server (with `embedModel`) |
| `embedModel` | | model name to request when `embedder` is a URL (e.g. `embeddinggemma-2`) |
| `embedServers` | none | servers `auto` may use if they already have embeddinggemma-2 loaded; otherwise `auto` runs ONNX on the CPU |
| `head` | downloaded | path to a `head.onnx`; unset, the default head is downloaded |
| `threads` | 4 | CPU threads for the in-process embedder (0 = all cores) |
| `keepRecentTokens` | 8000 | newest turns kept verbatim after a compaction |
| `summaryMaxTokens` | 0 | cap on the summary size (0 = no cap) |
| `persistState` | true | keep each session's last compaction on disk (mode 600), so a gateway restart does not send the whole history to the model |
| `stateDir` | | folder for those files; default `$OPENCLAW_STATE_DIR/compact-321-state` |
| `compactInternalRuns` | true | memory-flush and dreaming runs get the compacted view of the session they belong to |
| `maxSessions` / `maxMemoryMB` | 64 / 512 | bound on sessions held in memory |
| `autoSizeSmallWindows` | `false` | experimental; see "Small context windows" |
| `agentOverrides` | none | per-agent `keepRecentTokens`, `requestCompactionAt` and `summaryMaxTokens`, e.g. `{"content-creator": {"keepRecentTokens": 2000}}` |

**Small context windows.** On a small window most of the prompt can be the fixed system prompt and tool
definitions, and a compaction sized for a large window (8,000 recent tokens, no summary cap) may leave the
prompt above the limit. Set smaller values for that agent with `agentOverrides`, for example
`{"my-agent": {"keepRecentTokens": 2000, "summaryMaxTokens": 1200}}`. If a compaction still leaves the
prompt at or above the limit, the plugin logs one warning and does not ask again until the prompt has grown
(by 5% of the usable window, at least 1,024 tokens), so it never compacts in a loop.
`autoSizeSmallWindows` (experimental, off) sizes compactions from an inferred prompt overhead; the
inference can be far off in tool-heavy sessions.

**When compaction runs.** OpenClaw acts on the plugin's request between tool calls inside a turn. A turn
with no tool calls is not compacted on request: the prompt can grow past `requestCompactionAt` until
OpenClaw finds that the next request no longer fits the window, and then it calls the plugin to compact
before sending. Nothing is lost either way.

**Long turns.** On OpenClaw 2026.12.25 or later the running turn can be shortened too. When the older history is not
worth compacting, the oldest tool results of the turn are cut to a short excerpt with a note, in one round, and stay
that way; the newest stay complete. `recall_turns` returns the full text (up to 20,000 characters). Pictures in
shortened results are dropped and cannot be recalled. After a gateway restart the full results are sent again until the
next compaction.

**Memory flush.** Before a compaction OpenClaw can run a silent turn that saves notes to memory, and on a large
session with a local model that turn can take minutes. OpenClaw also runs it early, after a reply, once the prompt
is within `agents.defaults.compaction.memoryFlush.softThresholdTokens` (default 4,000) of the end of the usable
window. This plugin asks for compaction at 90% of the usable window, which on large windows comes before that
point, so the flush runs while you wait. A larger `softThresholdTokens` (more than 10% of the usable window, for
example 30000 on a 160k window) lets it run after a reply instead. The setting applies to all agents.

`sidecarUrl`, `token` and `tokenEnvVar` are for the optional HTTP server mode of the Python package
(`compact321-server`); leave them unset to run everything inside OpenClaw.

## Network and data

- **Downloads:** on first use the plugin downloads the head (about 11 MB, from
  `findawebguy/3-2-1-compact`) and, if it embeds on the CPU, the embeddinggemma-2 ONNX model (about
  1.1 GB, from `onnx-community/embeddinggemma-2-ONNX`). Both come from pinned Hugging Face commits, are
  checked against their SHA-256, and are cached in `~/.cache/compact321`.
- **Session text** stays on your machine unless you point `embedder` or `embedServers` at a server; every
  turn of every served session is then sent there, so list only servers you trust.
- No telemetry. No child processes. No install scripts are needed (`npm ci --ignore-scripts` works).

## How it works

Each finished turn is embedded once. A small head labels it (`task / decision / finding / edit / verify /
error / explore / chatter`, keep or drop). When OpenClaw asks for compaction, the plugin builds a
summary from code-extracted facts (files edited, commands, exit codes, test results, subagent hand-offs)
and the kept turns, then OpenClaw sends the model that summary plus the newest turns verbatim. The
summary stays fixed between compactions, so a local server's prompt cache keeps working.

## License

Apache-2.0. The embedding model, embeddinggemma-2, is Google's and is downloaded from Hugging Face, not
bundled; its own terms apply.

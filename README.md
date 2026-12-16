# 3-2-1-compact

Context compaction for coding agents, with no language model at runtime: a small classifier labels each
turn of an agent session from its embedding, and the compacted session is assembled by code in
milliseconds. Every turn stays indexed, so the agent can fetch any earlier turn back.

- **Model, Python package, results and design:** [findawebguy/3-2-1-compact on Hugging Face](https://huggingface.co/findawebguy/3-2-1-compact)
- **Benchmark:** [KeepSake](https://huggingface.co/datasets/findawebguy/KeepSake), 80 public coding-agent sessions compacted to 20% and 10% of their size
- **OpenClaw plugin:** [`openclaw-plugin/`](openclaw-plugin/), published on ClawHub as `openclaw-compact-321`

## OpenClaw

```bash
openclaw plugins install clawhub:openclaw-compact-321
```

Setup and settings are in [`openclaw-plugin/README.md`](openclaw-plugin/README.md).

## License

Apache-2.0. The embedding model, embeddinggemma-2, is Google's and is downloaded from Hugging Face, not
bundled; its own terms apply.

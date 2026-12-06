# Public schemas

Two artifacts feed the public Benchmark Explorer. Both are documented
here so third parties can emit compatible rows.

## 1. Scorecard JSON (`standard-bench/1`)

One file per run, consumed by
`datasets/joshuaswarren/standard-bench-scorecards` (`data/runs/*.json`)
and rendered in the Explorer's Scorecards view.

```json
{
  "schema": "standard-bench/1",
  "run_id": "slugs-unique",
  "model": {
    "repo": "org/HF-repo",          // used verbatim for the model link
    "file": "model-q4_K_M.gguf",
    "quant": "Q4_K_M",
    "source": "local|hf|other",
    "bytes": 123456789,
    "footprint_gb": 12.3
  },
  "engine": {
    "name": "llama.cpp|tensorfold|mlx-lm|vllm|...",
    "version": "b1234",
    "backend": "vulkan|metal|cuda|cpu",
    "flags": "notable runtime flags"
  },
  "hardware": {
    "label": "RTX 5060 Ti 16GB",    // free text shown in the UI
    "class": "desktop-gpu|apple-silicon|...",
    "ram_gb": 16,
    "vram_gb": 16
  },
  "suites": {
    "<suite_name>": { "passed": 7, "total": 21, "extra": {} }
  },
  "speed": {
    "decode_tps": 54.9,
    "prefill_tps": 2046,
    "ttft_ms": 428,
    "n": 1                          // concurrency level measured
  },
  "recommendation": {
    "tiers": ["..."],              // hardware tiers the footprint fits
    "verdict": "pick|fallback|skip",
    "basis": "short free text"
  },
  "provenance": {
    "source": "harness name",
    "date": "2026-12-06",
    "notes": "free text"
  }
}
```

Only `schema`, `run_id`, `model.repo`, and `engine.name` are required by
the renderer; everything else degrades to "not reported".

`standard_bench aggregate` builds this file from per-suite receipts;
`standard_bench validate` checks it; `standard_bench render` emits the
Markdown card; `export_hf`/`sync_hf` publish a bundle.

## 2. Throughput row (`data.jsonl` / parquet)

One row per measurement in
`datasets/joshuaswarren/qwen4-35b-day0-multi-hardware-benchmarks`,
rendered in the Explorer's Throughput view.

```json
{
  "row_id": "unique-slug",
  "hardware": "RTX 5060 Ti 16GB",
  "quant": "IQ3_XXS (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)",
  "engine": "llama.cpp b7627 Vulkan",
  "workload": "decode-512|prefill-512|batch-N|mtp|...",
  "tps": 109.1,
  "ttft_ms": 61,
  "ctx": 8192,
  "os_backend": "Linux/Vulkan",
  "date": "2026-12-06",
  "notes": "free text"
}
```

Rules the Explorer relies on:

- **`quant` carries the model repo.** If the repo is explicit in the
  quant string (`Name (org/repo)`), the Space links it directly. Bare
  quants (`IQ4_NL`, `NVFP4`, ...) resolve through the Space's
  engine/quant mapping, so either use the explicit form or open an issue
  before adding a new bare quant.
- `workload` values are free-form but keep the established prefixes
  (`decode-`, `prefill-`, `batch-`, `mtp`, `agg-`) so filtering works.
- `tps` is decode tokens/sec unless `workload` says otherwise; batch
  aggregate rows use `workload=batch-*` with `tps` = aggregate.
- Never publish a modeled or projected number — every row is a measured
  receipt.

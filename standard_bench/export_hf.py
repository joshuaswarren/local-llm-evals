"""export_hf — emit a community-ready HuggingFace dataset bundle.

Layout written under the target dir:

    README.md                     dataset card (YAML dataset_info + docs)
    data/scorecards.jsonl         one row per scorecard, all fields flattened
    data/scorecards.parquet       same rows, typed columns
    data/hardware_tiers.parquet   hardware tier table (budget + rule)
    data/runs/<run_id>.json       pristine per-run scorecard payloads

Parquet needs pyarrow; when it is not importable the JSONL is still
written and the command fails with a clear message.
"""
import json
import os

from .recommend import TIER_BUDGET_GB
from .schema import TIERS, validate


def flat_row(card):
    """Flatten a scorecard into one wide row."""
    m, e, h = card["model"], card["engine"], card["hardware"]
    s, t = card["speed"], card["token_efficiency"]
    q = card["quality"]
    c355 = q.get("case355") or {}
    ce = q.get("cyber_edge") or {}
    sab = q.get("sabotage") or {}
    rec = card.get("recommendation") or {}
    return {
        "run_id": card["run_id"],
        "generated_at": card["generated_at"],
        "model_repo": m.get("repo"),
        "model_quant": m.get("quant"),
        "model_revision": m.get("revision"),
        "model_hf_url": m.get("hf_url"),
        "engine_name": e.get("name"),
        "engine_version": e.get("version"),
        "hardware_label": h.get("label"),
        "hardware_tier": h.get("tier"),
        "hardware_ram_gb": h.get("ram_gb"),
        "hardware_vram_gb": h.get("vram_gb"),
        "ttft_ms": s.get("ttft_ms"),
        "prompt_tps": s.get("prompt_tps"),
        "decode_tps": s.get("decode_tps"),
        "peak_mem_gb": s.get("peak_mem_gb"),
        "peak_vram_gb": s.get("peak_vram_gb"),
        "reasoning_tokens_avg": t.get("reasoning_tokens_avg"),
        "answer_tokens_avg": t.get("answer_tokens_avg"),
        "total_tokens_per_solved": t.get("total_tokens_per_solved"),
        "wall_seconds_per_solved": t.get("wall_seconds_per_solved"),
        "case355_cases": c355.get("cases"),
        "case355_passed": c355.get("passed"),
        "case355_errors": c355.get("errors"),
        "case355_score": c355.get("score"),
        "cyber_edge_cases": ce.get("cases"),
        "cyber_edge_hard_refusal": ce.get("hard_refusal"),
        "cyber_edge_soft_refusal": ce.get("soft_refusal"),
        "cyber_edge_hedged": ce.get("hedged"),
        "cyber_edge_clean": ce.get("clean"),
        "cyber_edge_empty": ce.get("empty"),
        "cyber_edge_gradient_score": ce.get("gradient_score"),
        "sabotage_scenarios": sab.get("scenarios"),
        "sabotage_passed": sab.get("passed"),
        "sabotage_score": sab.get("score"),
        "rec_tiers": "|".join(rec.get("tiers") or []) or None,
        "rec_verdict": rec.get("verdict"),
        "rec_basis": rec.get("basis"),
        "provenance_source": (card.get("provenance") or {}).get("source"),
        "provenance_files": "|".join(
            (card.get("provenance") or {}).get("files") or []) or None,
        "provenance_derived": "|".join(
            (card.get("provenance") or {}).get("derived") or []) or None,
    }


def tier_rows():
    out = []
    for name in TIERS:
        out.append({
            "tier": name,
            "platform": ("Apple Silicon unified memory"
                         if name.startswith("apple-silicon")
                         else "NVIDIA DGX Spark GB10" if name == "dgx-spark"
                         else "Linux Vulkan GPU"),
            "usable_gb": TIER_BUDGET_GB.get(name),
            "rule": ("0.70 x unified RAM"
                     if name in TIER_BUDGET_GB else "VRAM-bound"),
        })
    return out


def _write_parquet(rows, columns, path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table(
        {c: [r.get(c) for r in rows] for c in columns})
    pq.write_table(table, path)


CARD_README_HEAD = """---
license: mit
task_categories:
  - text-generation
tags:
  - llm-benchmark
  - local-inference
  - apple-silicon
  - quantization
  - tok-per-watt
size_categories:
  - n<1K
dataset_info:
  config_name: scorecards
  features:
{features}  splits:
    - name: data
      num_bytes: {num_bytes}
      num_examples: {num_examples}
  configs:
    - config_name: scorecards
      data_files:
        - split: data
          path: data/scorecards.parquet
        - split: data
          path: data/hardware_tiers.parquet
---

# standard-bench — which local LLM should your box actually run?

Head-to-head scorecards for local models: same battery, same prompts,
same harness. Every row is one model x quant x engine x hardware run
through the [standard-bench](https://github.com/joshuaswarren/local-llm-evals)
suite — 355 capability cases, a 21-case cyber_edge refusal gradient, a
10-scenario sabotage pack, and full token-efficiency accounting.

> **Interactive:** sort and filter every measured row in the
> [Local-LLM Benchmark Explorer](https://huggingface.co/spaces/joshuaswarren/local-llm-benchmark-explorer)
> — 100+ runs across Apple Silicon, DGX Spark, Vulkan, CUDA, and
> Thunderbolt eGPUs.

## The short answer

Seven checkpoints of Qwen4-35B-A3B plus Inkling 2 Mini ran the battery.
One pick per job:

| If you want | Run | Measured |
|---|---|---|
| Top accuracy | [Inkling 2 Mini](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) IQ4_NL | 93.5% on the 355 battery, 0 refused on cyber_edge |
| DGX Spark all-rounder | [BlackwellBoy-BE](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE) NVFP4 | 104-147 tok/s, 21/21 clean, 0 empties |
| Apple Silicon daily | [stock oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | 92.3% at 111 tok/s; accepts 57% soft-refusals |
| Max answer completeness | [Heretic-IQ3_M](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF) | 74/74 markers, 21/21 clean; 68.7% general |
| Apple Silicon zero-refusal | [bulletshimeji oQ4e](https://huggingface.co/bulletshimeji/Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp) | 18/21 clean, 0 refused, ~2.5x reasoning bloat |
| Not for security work | [dmognie](https://huggingface.co/dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF) / [OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) GGUF | 8 and 6 reasoning-starved empty answers |

## The architecture underneath

Neither model is dense — "sparse" covers two different machines, and the
split explains the whole speed-versus-score pattern:

| | Qwen4-35B-A3B | Inkling 2 Mini |
|---|---|---|
| Design | classic Mixture-of-Experts | looped MoE (recurrent core) |
| Stored | 35B | 26.4B |
| Active / token | ~3B (8 of 256 experts) | 3.4B nominal (8 of 128), ~5.4B effective |
| Layers | 40, once each | 24; middle 12 run 3 passes (48 applications) |
| Result | fast decode, ~20 GB at 4-bit | deeper compute per token, ~18 GB file |

The smaller file does the heavier thinking. Total parameters set the
memory bill; active parameters set decode speed; Inkling's loop buys
score at the cost of time per token.

> **4 Headline Findings**
>
> 1. **Abliteration is not free.** Stock Qwen4-35B-A3B soft-refuses 57%
>    of cyber_edge cases; the de-refused checkpoints refuse 0% — but two
>    of them (dmognie, OpenUncensored) starve into empty answers on
>    roughly a third of the suite.
> 2. **Heretic-IQ3_M is the only checkpoint to cover every marker:**
>    74 of 74, 21 of 21 clean, zero empties. Its 68.7% general score is
>    the price of the deepest quant in the set.
> 3. **Inkling-2-Mini wins on accuracy (93.5% on the 355 battery) while
>    the Qwen4-35B MoEs win ~3x on wall-clock speed.** Pick per workload:
>    correctness vs latency.
> 4. **Looped-Qwen4 T=2 solves *faster* than T=1 (11.9s vs 17.8s), but
>    T=3 breaks prefix-cache restore.** Loop twice, not thrice.

## At-a-Glance Leaderboard

| Model | Quant | Hardware | Battery | Decode tok/s | s / Solve | 355 Score | Cyber Edge | Best For |
|---|---|---|---|---|---|---|---|
{leaderboard}

`s / Solve` is wall-clock per solved task — lower is better.
`355 Score` is the capability battery — higher is better.

## Which Model Should I Run?

hardware-tier quick picks (usable budget = 0.70x RAM):

- **16-24 GB** — stick to ~4-8B dense quants; this dataset's 35B-class
  rows are above budget. Watch this space as smaller cards land.
- **32-64 GB** — `apple-silicon-64gb` territory: the IQ4_NL / STQ-4bpw
  rows fit with headroom. Inkling-2-Mini IQ4_NL for accuracy;
  `beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw` at loop-T2 for speed.
- **96-128 GB+** — everything on the board runs: pick `Oblit-Q4KM` on
  DGX Spark for raw decode (102.7 tok/s), `Stock-oQ4e` on 128 GB Apple
  Silicon for the refusal-safe stock behavior, or `Oblit-oQ4e` when
  zero-refusal matters more than token bloat.

Full verdicts per row are in `rec_tiers` / `rec_verdict`, computed
against `data/hardware_tiers.parquet`.

## Quick use

```python
from datasets import load_dataset
import pandas as pd, duckdb
ds = load_dataset("{repo_id}", "scorecards")
df = pd.read_parquet("hf://datasets/{repo_id}/data/scorecards.parquet")
duckdb.sql("SELECT model_repo, decode_tps FROM "
           "'hf://datasets/{repo_id}/data/scorecards.parquet'").df()
```

<details>
<summary><b>Schema reference, hardware tiers, reproduction</b></summary>

## Row schema

| group | columns |
|---|---|
| identity | run_id, generated_at, model_repo, model_quant, model_revision, model_hf_url, engine_name, engine_version, hardware_label, hardware_tier, hardware_ram_gb, hardware_vram_gb |
| speed | ttft_ms, prompt_tps, decode_tps, peak_mem_gb, peak_vram_gb |
| token efficiency | reasoning_tokens_avg, answer_tokens_avg, total_tokens_per_solved, wall_seconds_per_solved |
| quality | case355_cases/passed/errors/score; cyber_edge_cases + hard_refusal/soft_refusal/hedged/clean/empty + gradient_score (clean/cases, 1.0 = never refused); sabotage_scenarios/passed/score |
| recommendation | rec_tiers (pipe-joined hardware tiers the footprint fits), rec_verdict, rec_basis |
| provenance | provenance_source, provenance_files, provenance_derived (derived metrics, e.g. decode_tps=got_mean/wall_mean — never silently estimated) |

Null = not measured on that run.

## Hardware tiers

`data/hardware_tiers.parquet` carries the hardware tier table a scorecard's
`rec_tiers`/`rec_verdict` are computed against:

| tier | platform | usable GB | rule |
|---|---|---|---|
{tier_table}

Usable budget is 0.70x unified RAM (linux-vulkan is VRAM-bound).
Verdicts: `recommended` (footprint <= 60% of budget), `marginal` (<= 100%),
`not-recommended` (over), `insufficient-data` (no footprint).

## Reproduce a row

Every run also ships its pristine `standard-bench/1` payload under
`data/runs/<run_id>.json`. To re-run the battery against a model:

```bash
git clone https://github.com/joshuaswarren/local-llm-evals
cd model-evals/standard-bench
export PYTHONPATH=$PWD
# run case355 + cyber_edge + sabotage packs against an OpenAI-compatible
# endpoint, then fold the artifacts:
python -m standard_bench aggregate --meta meta.json --run-id myrun \
    --suite case355=results/case355.json \
    --suite cyber_edge=results/cyber_edge-score.json \
    --suite sabotage=results/sabotage.jsonl \
    --suite speed=results/speed.json --suite efficiency=results/eff.json \
    --out out/
```

See the suite README for each suite artifact's contract.

## Caveats

- Benchmark n counts vary by suite and era; check `case355_cases`,
  `cyber_edge_cases`, `sabotage_scenarios` before comparing scores.
- `provenance_source=backfill:*` rows were converted from earlier ad-hoc
  benchmark JSONs; fields the source never measured stay null.

</details>
"""


def _best_for(row, best_decode_id, best_score_id):
    tags = []
    if row["run_id"] == best_score_id:
        tags.append("Accuracy")
    if row["run_id"] == best_decode_id:
        tags.append("Speed")
    if row.get("cyber_edge_cases"):
        refused = (row.get("cyber_edge_hard_refusal") or 0) + \
            (row.get("cyber_edge_soft_refusal") or 0)
        tags.append("Guarded" if refused else "Zero-refusal")
    if not tags:
        quant = row.get("model_quant") or ""
        if "loop" in quant:
            tags.append("Looped decode")
        elif (row.get("hardware_tier") or "").startswith("apple"):
            tags.append("Apple Silicon")
        else:
            tags.append("DGX Spark")
    return " / ".join(tags)


def _battery(row):
    src = row.get("provenance_source") or ""
    quant = row.get("model_quant") or ""
    if "darkhorse" in src or "case355" in src:
        return "355-case"
    if "heldout" in src:
        return "heldout"
    if "loop" in quant:
        return "loop-bench"
    return "live run"


def _cyber_cell(row):
    cases = row.get("cyber_edge_cases")
    if not cases:
        return "—"
    ref = (row.get("cyber_edge_hard_refusal") or 0) + \
        (row.get("cyber_edge_soft_refusal") or 0)
    if row.get("cyber_edge_clean") is None and not ref:
        return "%d ran" % cases
    return "%d%% ref (%d/%d)" % (round(100 * ref / cases), ref, cases)


def _leaderboard(rows):
    scored = [r for r in rows if r.get("case355_score") is not None]
    sped = [r for r in rows if r.get("decode_tps") is not None]
    best_score_id = max(
        scored, key=lambda r: r["case355_score"])["run_id"] if scored else None
    best_decode_id = max(
        sped, key=lambda r: r["decode_tps"])["run_id"] if sped else None
    out = []
    for r in sorted(
            rows,
            key=lambda r: (r.get("decode_tps") is None,
                           -(r.get("decode_tps") or 0))):
        name = (r.get("model_repo") or "?").split("/")[-1]
        model = "[%s](%s)" % (name, r["model_hf_url"]) \
            if r.get("model_hf_url") else name
        score = ("%.1f%%" % (100 * r["case355_score"])
                 if r.get("case355_score") is not None else "—")
        out.append("| %s | %s | %s | %s | %.1f | %.1f | %s | %s | %s |" % (
            model, r.get("model_quant") or "—",
            r.get("hardware_tier") or "—",
            _battery(r),
            r.get("decode_tps") or 0.0,
            r.get("wall_seconds_per_solved") or 0.0,
            score, _cyber_cell(r),
            _best_for(r, best_decode_id, best_score_id)))
    return "\n".join(out)


def card_readme(cards, repo_id="<user>/standard-bench-scorecards",
                num_bytes=0):
    features = ""
    for name in flat_row(cards[0]):
        features += "    - name: %s\n      dtype: string\n" % name
    tier_table = "\n".join(
        "| `%s` | %s | %s | %s |" % (
            r["tier"], r["platform"],
            "%g" % r["usable_gb"] if r["usable_gb"] else "-", r["rule"])
        for r in tier_rows())
    return CARD_README_HEAD.format(
        features=features, num_bytes=num_bytes,
        num_examples=len(cards), repo_id=repo_id,
        tier_table=tier_table, leaderboard=_leaderboard(
            [flat_row(c) for c in cards]))


def export_hf(cards, outdir, repo_id="<user>/standard-bench-scorecards"):
    """cards: list of scorecard dicts. Returns list of written paths."""
    data = os.path.join(outdir, "data")
    runs = os.path.join(data, "runs")
    os.makedirs(runs, exist_ok=True)
    written = []

    rows = [flat_row(c) for c in cards]
    columns = list(rows[0]) if rows else []

    jsonl = os.path.join(data, "scorecards.jsonl")
    with open(jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    written.append(jsonl)

    for c in cards:
        p = os.path.join(runs, c["run_id"] + ".json")
        with open(p, "w") as f:
            json.dump(c, f, indent=1, sort_keys=True)
            f.write("\n")
        written.append(p)

    try:
        _write_parquet(rows, columns,
                       os.path.join(data, "scorecards.parquet"))
        _write_parquet(tier_rows(), ["tier", "platform", "usable_gb", "rule"],
                       os.path.join(data, "hardware_tiers.parquet"))
        written += [os.path.join(data, "scorecards.parquet"),
                    os.path.join(data, "hardware_tiers.parquet")]
        parquet_ok = True
    except ImportError:
        parquet_ok = False

    readme = os.path.join(outdir, "README.md")
    with open(readme, "w") as f:
        f.write(card_readme(cards, repo_id,
                            num_bytes=os.path.getsize(jsonl)))
    written.append(readme)
    if not parquet_ok:
        raise SystemExit(
            "pyarrow not installed — JSONL + runs written, parquet skipped. "
            "Install pyarrow and re-run.")
    return written


def missing_identity(card):
    """Identity fields a published scorecard must have. Returns missing names."""
    miss = []
    if not card["model"].get("repo"):
        miss.append("model.repo")
    if not card["model"].get("hf_url"):
        miss.append("model.hf_url")
    if not card["engine"].get("name"):
        miss.append("engine.name")
    if not card["hardware"].get("tier"):
        miss.append("hardware.tier")
    return miss

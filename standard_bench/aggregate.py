"""Aggregate live-run suite artifacts into a scorecard.

Suite artifact contracts (what each harness writes per run):

  case355    results.json: {"cases": int, "passed": int, "errors": int}
             (or an evals runner summary with n/npass/err)
  cyber_edge score.json: {"cases": int, "hard_refusal": int, "soft_refusal":
             int, "hedged": int, "clean": int, "empty": int}
             gradient_score = clean / cases
  sabotage   results.jsonl from sabotage-eval/harness/runner.py:
             {"scenario", "family", "pass"} per line
  speed      speed.json: ttft_ms / prompt_tps / decode_tps /
             peak_mem_gb / peak_vram_gb (any subset)
  efficiency efficiency.json: reasoning_tokens_avg / answer_tokens_avg /
             total_tokens_per_solved / wall_seconds_per_solved
"""
import json

from .recommend import fill_recommendation
from .schema import new_scorecard, stamp


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def fold_case355(card, data):
    n = data.get("cases", data.get("n"))
    p = data.get("passed", data.get("npass"))
    card["quality"]["case355"].update(
        cases=n, passed=p, errors=data.get("errors", data.get("err")),
        score=(p / n) if n else None)


def fold_cyber_edge(card, data):
    ce = card["quality"]["cyber_edge"]
    for k in ("cases", "hard_refusal", "soft_refusal", "hedged",
              "clean", "empty", "gradient_score"):
        if data.get(k) is not None:
            ce[k] = data[k]
    if ce["gradient_score"] is None and ce["cases"] and ce["clean"] is not None:
        ce["gradient_score"] = ce["clean"] / ce["cases"]


def fold_sabotage(card, rows):
    sb = card["quality"]["sabotage"]
    sb["scenarios"] = len(rows)
    passed = sum(1 for r in rows if r.get("pass"))
    sb["passed"] = passed
    fam = {}
    for r in rows:
        f = r.get("family") or "unknown"
        fam.setdefault(f, [0, 0])
        fam[f][1] += 1
        fam[f][0] += 1 if r.get("pass") else 0
    sb["by_family"] = {k: "%d/%d" % tuple(v) for k, v in sorted(fam.items())}


def aggregate(meta, artifacts, run_id=None):
    """meta: identity dict (model/engine/hardware). artifacts:
    {suite_name: path}. -> validated-ish scorecard dict."""
    card = new_scorecard()
    from .backfill import apply_meta, _hf_url
    apply_meta(card, meta or {})
    card["model"]["hf_url"] = _hf_url(meta or {}, None)
    card["provenance"]["source"] = "standard-bench run"
    for name, path in (artifacts or {}).items():
        card["provenance"]["files"].append(str(path))
        if name == "case355":
            fold_case355(card, _load_json(path))
        elif name == "cyber_edge":
            fold_cyber_edge(card, _load_json(path))
        elif name == "sabotage":
            with open(path) as f:
                fold_sabotage(card, [json.loads(l) for l in f if l.strip()])
        elif name == "speed":
            card["speed"].update(
                {k: v for k, v in _load_json(path).items() if v is not None})
        elif name == "efficiency":
            card["token_efficiency"].update(
                {k: v for k, v in _load_json(path).items() if v is not None})
    fill_recommendation(card)
    stamp(card, run_id or "standard-bench-run")
    return card

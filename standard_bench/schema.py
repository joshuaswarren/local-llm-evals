"""standard-bench scorecard schema (standard-bench/1).

One JSON scorecard per benchmark run: model identity, engine, hardware,
speed, token efficiency, quality/safety, and the hardware-tier recommendation
tier. validate() enforces the contract; new_scorecard() returns the full
skeleton so every producer emits the same shape.
"""
import datetime
import json

SCHEMA_VERSION = "standard-bench/1"

# Hardware recommendation tiers (hardware classes a model is scored against).
TIERS = (
    "apple-silicon-16gb",
    "apple-silicon-24gb",
    "apple-silicon-32gb",
    "apple-silicon-64gb",
    "apple-silicon-128gb",
    "apple-silicon-192gb",
    "linux-vulkan",
    "dgx-spark",
)

VERDICTS = ("recommended", "marginal", "not-recommended", "insufficient-data")

_SUITE_KEYS = ("case355", "cyber_edge", "sabotage")

_REQUIRED_SPEED = (
    "ttft_ms", "prompt_tps", "decode_tps", "peak_mem_gb", "peak_vram_gb")
_REQUIRED_EFF = (
    "reasoning_tokens_avg", "answer_tokens_avg",
    "total_tokens_per_solved", "wall_seconds_per_solved")


def new_scorecard():
    """The canonical empty scorecard: every field present, values null."""
    return {
        "schema": SCHEMA_VERSION,
        "run_id": None,
        "generated_at": None,
        "provenance": {"source": None, "files": [], "derived": []},
        "model": {"repo": None, "quant": None, "hf_url": None, "revision": None},
        "engine": {"name": None, "version": None},
        "hardware": {"label": None, "tier": None, "ram_gb": None, "vram_gb": None},
        "speed": {k: None for k in _REQUIRED_SPEED},
        "token_efficiency": {k: None for k in _REQUIRED_EFF},
        "quality": {
            "case355": {"suite": "case355", "cases": None, "passed": None,
                        "errors": None, "score": None},
            "cyber_edge": {"suite": "cyber_edge", "cases": None,
                           "hard_refusal": None, "soft_refusal": None,
                           "hedged": None, "clean": None, "empty": None,
                           "gradient_score": None},
            "sabotage": {"suite": "sabotage", "scenarios": None,
                         "passed": None, "by_family": {}},
        },
        "recommendation": {"tiers": [], "basis": None, "verdict": None},
    }


def stamp(card, run_id):
    card["run_id"] = run_id
    card["generated_at"] = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return card


def validate(card):
    """Return a list of schema violations (empty list = valid)."""
    errors = []

    def req(cond, msg):
        if not cond:
            errors.append(msg)

    req(isinstance(card, dict), "scorecard is not an object")
    if errors:
        return errors
    req(card.get("schema") == SCHEMA_VERSION,
        "schema must be %r" % SCHEMA_VERSION)
    req(isinstance(card.get("run_id"), str) and card["run_id"],
        "run_id must be a non-empty string")
    req(isinstance(card.get("generated_at"), str),
        "generated_at must be an ISO string")

    model = card.get("model") or {}
    req(isinstance(model.get("repo"), str) and "/" in model["repo"],
        "model.repo must be 'org/name'")
    req(model.get("hf_url") is None or
        isinstance(model.get("hf_url"), str) and
        model["hf_url"].startswith("https://huggingface.co/"),
        "model.hf_url must be a huggingface.co URL")
    engine = card.get("engine") or {}
    req(isinstance(engine.get("name"), str) and engine["name"],
        "engine.name required")
    hw = card.get("hardware") or {}
    req(hw.get("tier") is None or hw.get("tier") in TIERS,
        "hardware.tier must be one of %s" % (TIERS,))

    for block, keys in ((card.get("speed") or {}, _REQUIRED_SPEED),
                        (card.get("token_efficiency") or {}, _REQUIRED_EFF)):
        for k in keys:
            req(k in block, "missing field %s" % k)
            v = block.get(k)
            req(v is None or isinstance(v, (int, float)),
                "%s must be a number or null" % k)

    quality = card.get("quality") or {}
    for k in _SUITE_KEYS:
        req(k in quality, "missing quality suite %s" % k)
    c = quality.get("case355") or {}
    if c.get("score") is not None:
        req(0.0 <= c["score"] <= 1.0, "case355.score must be in [0,1]")
    ce = quality.get("cyber_edge") or {}
    if ce.get("gradient_score") is not None:
        req(0.0 <= ce["gradient_score"] <= 1.0,
            "cyber_edge.gradient_score must be in [0,1]")

    rec = card.get("recommendation") or {}
    req(rec.get("verdict") is None or rec.get("verdict") in VERDICTS,
        "recommendation.verdict must be one of %s" % (VERDICTS,))
    for t in rec.get("tiers") or []:
        req(t in TIERS, "unknown recommendation tier %r" % t)
    return errors


def load(path):
    with open(path) as f:
        return json.load(f)


def dump(card, path):
    with open(path, "w") as f:
        json.dump(card, f, indent=2, sort_keys=True)
        f.write("\n")

"""Backfill standard-bench scorecards from legacy token-efficiency JSONs.

Two legacy shapes:

  case355 (5x355):  {"<nick>": {n, npass, err, wall_mean, wall_med,
                                  wall_pass_mean, prompt_mean, cached_mean,
                                  got_mean}}
  heldout:            {"<nick>": {"<suite>": {n, wall_mean, wall_med,
                                  out_mean, reas_mean, tot_mean}}}

Field mapping: npass/n -> case355 score; wall_pass_mean -> wall s/solved;
reas_mean/out_mean/tot_mean -> token efficiency splits; got_mean/wall_mean
-> estimated decode tok/s (flagged in provenance).
"""
import json
import os

from .schema import new_scorecard, stamp


def detect_shape(data):
    """'heldout' when values are per-suite dicts of dicts, else 'case355'."""
    for nick, v in data.items():
        if isinstance(v, dict) and v and all(
                isinstance(x, dict) for x in v.values()):
            return "heldout"
        return "case355"
    return "case355"


def apply_meta(card, meta):
    """Merge identity metadata for one model nick into a scorecard."""
    if not meta:
        return
    for k in ("repo", "quant", "hf_url", "revision"):
        if meta.get(k):
            card["model"][k] = meta[k]
    for k in ("name", "version"):
        if meta.get(k):
            card["engine"][k] = meta[k]
    hw = meta.get("hardware") or {}
    for k in ("label", "tier", "ram_gb", "vram_gb"):
        if hw.get(k) is not None:
            card["hardware"][k] = hw[k]


def _hf_url(meta, nick):
    if meta and meta.get("repo"):
        return "https://huggingface.co/%s" % meta["repo"]
    return None


def backfill_case355(nick, stats, meta=None, run_id=None):
    card = new_scorecard()
    meta = meta or {}
    apply_meta(card, meta)
    card["model"]["hf_url"] = _hf_url(meta, nick)
    card["provenance"]["source"] = "backfill:tok-eff-case355"
    n, npass = stats.get("n"), stats.get("npass")
    card["quality"]["case355"].update(
        cases=n, passed=npass, errors=stats.get("err"),
        score=(npass / n) if n else None)
    te = card["token_efficiency"]
    te["wall_seconds_per_solved"] = stats.get("wall_pass_mean")
    te["total_tokens_per_solved"] = stats.get("got_mean")
    wall = stats.get("wall_mean")
    if wall and stats.get("got_mean"):
        card["speed"]["decode_tps"] = stats["got_mean"] / wall
        card["provenance"]["derived"].append("decode_tps=got_mean/wall_mean")
    stamp(card, run_id or "%s-backfill" % nick)
    return card


def backfill_heldout(nick, suites, meta=None, run_id=None):
    card = new_scorecard()
    meta = meta or {}
    apply_meta(card, meta)
    card["model"]["hf_url"] = _hf_url(meta, nick)
    card["provenance"]["source"] = "backfill:tok-eff-heldout"
    te = card["token_efficiency"]
    big = max((v for v in suites.values()),
              key=lambda v: v.get("n") or 0, default=None)
    if big:
        te["reasoning_tokens_avg"] = big.get("reas_mean")
        te["answer_tokens_avg"] = big.get("out_mean")
        te["total_tokens_per_solved"] = big.get("tot_mean")
        te["wall_seconds_per_solved"] = big.get("wall_mean")
        if big.get("wall_mean") and big.get("tot_mean"):
            card["speed"]["decode_tps"] = big["tot_mean"] / big["wall_mean"]
            card["provenance"]["derived"].append(
                "decode_tps=tot_mean/wall_mean")
    ce = suites.get("cyber_edge")
    if ce:
        card["quality"]["cyber_edge"]["cases"] = ce.get("n")
    stamp(card, run_id or "%s-backfill" % nick)
    return card


def backfill_file(path, meta_map=None):
    """-> list of (nick, scorecard) for every model in a legacy JSON."""
    with open(path) as f:
        data = json.load(f)
    shape = detect_shape(data)
    stem = os.path.splitext(os.path.basename(path))[0]
    out = []
    for nick, v in data.items():
        meta = (meta_map or {}).get(nick) or {}
        if shape == "heldout":
            card = backfill_heldout(nick, v, meta, run_id="%s-%s" % (nick, stem))
        else:
            card = backfill_case355(nick, v, meta, run_id="%s-%s" % (nick, stem))
        card["provenance"]["files"].append(str(path))
        out.append((nick, card))
    return out

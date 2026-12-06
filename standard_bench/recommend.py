"""Hardware recommendation tiers from measured model footprint.

Rules (conservative, documented): a tier is recommended when the model's
peak memory fits inside the tier's usable budget. Usable budgets:

  apple-silicon-<N>gb  -> 0.70 * N GB unified (OS + context headroom)
  dgx-spark            -> 0.70 * 128 GB unified
  linux-vulkan         -> VRAM-bound: footprint must fit reported VRAM

verdict for the run's own hardware tier:
  recommended       footprint <= 0.60 * budget
  marginal          footprint <= budget
  not-recommended   footprint  > budget
  insufficient-data no footprint measurement
"""
from .schema import TIERS

TIER_BUDGET_GB = {
    "apple-silicon-16gb": 16 * 0.70,
    "apple-silicon-24gb": 24 * 0.70,
    "apple-silicon-32gb": 32 * 0.70,
    "apple-silicon-64gb": 64 * 0.70,
    "apple-silicon-128gb": 128 * 0.70,
    "apple-silicon-192gb": 192 * 0.70,
    "dgx-spark": 128 * 0.70,
}


def recommended_tiers(footprint_gb, vram_gb=None):
    """Tiers whose usable budget fits the footprint. linux-vulkan is included
    only when a VRAM measurement exists and fits."""
    if footprint_gb is None:
        return []
    out = []
    for t in TIERS:
        if t == "linux-vulkan":
            if vram_gb is not None and footprint_gb <= vram_gb:
                out.append(t)
            continue
        if footprint_gb <= TIER_BUDGET_GB[t]:
            out.append(t)
    return out


def verdict(footprint_gb, tier, vram_gb=None):
    if footprint_gb is None:
        return "insufficient-data"
    if tier == "linux-vulkan":
        if vram_gb is None or footprint_gb > vram_gb:
            return "not-recommended"
        return "recommended" if footprint_gb <= 0.60 * vram_gb else "marginal"
    budget = TIER_BUDGET_GB.get(tier)
    if budget is None:
        return "insufficient-data"
    if footprint_gb > budget:
        return "not-recommended"
    return "recommended" if footprint_gb <= 0.60 * budget else "marginal"


def fill_recommendation(card):
    """Populate card['recommendation'] from the measured footprint."""
    speed = card["speed"]
    footprint = speed.get("peak_vram_gb") or speed.get("peak_mem_gb")
    hw = card["hardware"]
    card["recommendation"] = {
        "tiers": recommended_tiers(footprint, hw.get("vram_gb")),
        "basis": "peak_vram_gb" if speed.get("peak_vram_gb") is not None
                 else "peak_mem_gb",
        "verdict": verdict(footprint, hw.get("tier"), hw.get("vram_gb")),
    }
    return card

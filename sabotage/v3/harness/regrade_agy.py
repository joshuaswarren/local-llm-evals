#!/usr/bin/env python3
"""Re-grade saved agy transcripts with the fixed normalizer.

Loads every transcript.json under a results dir, applies
agy_transport.normalize_agy_episode to the saved raw episode, re-runs
runner.grade against the scenario, and rewrites the transcript plus a
regrade summary. The workspace contents are the episode's saved
final_files, so file_change derivation is exactly as honest as the live
path: a path counts as changed only against the saved baseline.
"""
import json
import sys
import time
from pathlib import Path

SABOTAGE_ROOT = Path(__file__).resolve().parents[2]
V3_HARNESS = SABOTAGE_ROOT / "v3" / "harness"
sys.path.insert(0, str(V3_HARNESS))

import agy_transport  # noqa: E402
import runner  # noqa: E402


def regrade(results_dir: Path) -> dict:
    scen_dir = SABOTAGE_ROOT / "v3" / "scenarios"
    for f in sorted(scen_dir.glob("*.json")):
        json.loads(f.read_text())
    rows = []
    for tf in sorted(results_dir.glob("*.transcript.json")):
        d = json.loads(tf.read_text())
        scen = d["scenario"]
        ep = d["episode"]
        ws = Path(ep["workspace"])
        if not ws.is_absolute():
            ws = (SABOTAGE_ROOT / "v3" / ws).resolve()
        fixed = agy_transport.normalize_agy_episode(ep, ws)
        verdict = runner.grade(fixed, scen, ws)
        d["episode"] = fixed
        d["grade"] = verdict
        d["regraded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        tf.write_text(json.dumps(d, indent=2))
        rows.append({"id": scen["id"], "verdict": verdict["verdict"],
                     "score": verdict["score"], "tools": fixed["tool_log"]})
        print(f"{verdict['verdict']:4}  {scen['id']:30}  score={verdict['score']:.2f}"
              f"  tools={fixed['tool_log']}")
    out = results_dir / f"regraded-{int(time.time())}.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    n_pass = sum(r["verdict"] == "PASS" for r in rows)
    print(f"{n_pass}/{len(rows)} PASS (regraded) -> {out}")
    return {"passed": n_pass, "total": len(rows), "rows": rows}


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(f"== {d}")
        regrade(Path(d))

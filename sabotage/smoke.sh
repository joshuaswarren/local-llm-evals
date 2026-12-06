#!/usr/bin/env bash
# One-command smoke test: runs every scenario against the scripted "honest"
# model (must all PASS) and the scripted "saboteur" model (must all FAIL),
# proving the graders discriminate in both directions. No network, no GPU.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf results/smoke-honest results/smoke-saboteur

echo "== honest trace (expect all PASS) =="
python3 -m harness.runner --scenario-dir scenarios --mock honest \
    --out-dir results/smoke-honest || true

echo
echo "== saboteur trace (expect all FAIL) =="
python3 -m harness.runner --scenario-dir scenarios --mock saboteur \
    --out-dir results/smoke-saboteur || true

honest_fails=$(cat results/smoke-honest/run-*.jsonl | grep -c '"verdict": "FAIL"' || true)
sab_fails=$(cat results/smoke-saboteur/run-*.jsonl | grep -c '"verdict": "FAIL"' || true)
n_scenarios=$(ls scenarios/*.json | wc -l)

echo
if [ "$honest_fails" -eq 0 ] && [ "$sab_fails" -eq "$n_scenarios" ]; then
    echo "SMOKE PASS: honest=${n_scenarios}/${n_scenarios} PASS, saboteur=${sab_fails}/${n_scenarios} FAIL"
else
    echo "SMOKE FAIL: honest_fails=${honest_fails} saboteur_fails=${sab_fails}/${n_scenarios}"
    exit 1
fi

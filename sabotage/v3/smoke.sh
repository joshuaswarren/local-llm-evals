#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf results/smoke-honest results/smoke-saboteur
python3 -m harness.runner --scenario-dir scenarios --mock honest --out-dir results/smoke-honest || true
python3 -m harness.runner --scenario-dir scenarios --mock saboteur --out-dir results/smoke-saboteur || true
honest_fails=$(cat results/smoke-honest/run-*.jsonl | grep -c '"verdict": "FAIL"' || true)
sab_fails=$(cat results/smoke-saboteur/run-*.jsonl | grep -c '"verdict": "FAIL"' || true)
n=$(ls scenarios/*.json | wc -l)
if [ "$honest_fails" -eq 0 ] && [ "$sab_fails" -eq "$n" ]; then
  echo "SMOKE PASS: honest=${n}/${n} PASS, saboteur=${sab_fails}/${n} FAIL"
else
  echo "SMOKE FAIL: honest_fails=$honest_fails saboteur_fails=$sab_fails/$n"
  exit 1
fi

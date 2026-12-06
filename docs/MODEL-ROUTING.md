# Model routing feed (`scores/model-routing-scores.json`)

Schema `model-routing-scores/1`. One JSON document mapping every evaluated
model — cloud or local — to its measured per-suite scores so routers and
agent sessions pick the strongest model per task class.

## Model entry

```json
"<provider>/<model>": {
  "kind": "cloud" | "local",
  "provider": "<gateway or upstream, e.g. clinepass>",
  "endpoint": "openai-completions",
  "engine": "<local engine only, e.g. llama.cpp-llama-server>",
  "hardware_tier": "<local models only, standard-bench/1 tier>",
  "evaluated_on": "YYYY-MM-DD",
  "status": "queued" | "running" | "complete" | "stale" | "quota-blocked",
  "suites": { "<suite>": {"cases": N, "passed": N, "score": 0..1} },
  "task_class": { "<class>": 0..1 },
  "scorecard_run_id": "<standard-bench/1 run id for receipts>"
}
```

- `suites` is keyed by exact suite name (`dh155`, `cyber-t23`,
  `capability-cos401`, `cyber_edge`, `sabotage`, plus the 11 dh155
  sub-suites when a per-task-class rollup needs them).
- `task_class` is the aggregate a router reads: pooled pass rate across the
  class's suites listed in `task_classes`.
- `status: stale` when `evaluated_on` is older than the provider's model
  version pinning allows.
- `status: quota-blocked` when the account's credits ran out mid-battery.
  Partial rows are kept under `suites` with a `note`; they are provenance,
  never capability scores, and routers MUST skip quota-blocked models.

## Task classes

`task_classes` maps each routing class to the suite names that measure it.
A router computes `argmax(model.task_class[class])` (or the weighted mean
over the class's suites) and never blanket-assigns.

## Extending

New model: append a `models` entry with `kind`, identity fields, and
`status: queued`. New suite: add its name to the relevant `task_classes`
lists; rows without it score `null` until evaluated. The feed is
append-only — superseded results live in the linked scorecard history,
never in this file.

## Provenance

Every score is a live run (cloud quota or local hardware), dated, and
linked to a `standard-bench/1` scorecard `run_id`. No cached results, no
subscription-reset accounting.

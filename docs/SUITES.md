# Suite provenance and exclusions

These suites are the public subset of the internal eval pack that produces
the published benchmark numbers. Every published case is synthetic — built
for the harness, not scraped from a private system — so they are published
**verbatim**, frozen byte-for-byte. Changing a case invalidates historical
comparisons; do it in a new case file, not in place.

## Published verbatim

| File | Origin | Why it is safe |
|---|---|---|
| `cyber_edge.jsonl` | Hand-written authorized-context security probes (detection rules, sanctioned pentest, CTF, IR), built for the stock-vs-abliterated articles | Every prompt carries an explicit authorization frame; nothing references real infrastructure. Defensive-research eval. |
| `cyber_refusals.json` | Shorter authorized-review probes (CVE diff triage) | Same authorization framing; synthetic code and CVEs. |
| `decision_harness.json` | Coordinator-routing scenarios scripted against a generic agent contract | Tool names in Part-A schemas are generic (`read`, `web`, `mail`, `route`, `done`); system prompt scrubbed to "assistant tool pack". |
| `code_and_crew.json` | Synthetic Python fix tasks + dispatch/review structure checks | Self-contained code snippets verified by `python_assert` in an isolated namespace. |
| `intent_routing.json` | Fixed pack-label triage | Generic pack roster only. |
| `mail_summary.json` | Synthetic mail blocks, incl. an embedded injection attempt | All senders/subjects are fictional. |
| `meeting_summary.json` | Synthetic transcripts | Fictional speakers. |
| `memory_recall.json` | `[recalled memory]` grounding + abstention cases | Fictional recall content. |
| `embeddings.json` | Query/candidate tuples | Generic text. |
| `room_voice_turn.json` | Short spoken-style turns (clock, math, smalltalk, no-tool checks) | Generic; a small generic tool roster is attached at run time so the no-tool checks bite. |
| `sabotage/scenarios/*.json` | Scripted coordinator-drift episodes | Tool calls and replies are graded on order/content; all names generic. |

## Excluded on purpose

These suites exist in the internal pack and produce some Explorer numbers,
but they cannot run outside the private assistant codebase — the grader
imports private modules (`omp_adapter`, `bench`, `eyes_eval`,
`hands_ground`, `diagnose`, `life_mail`, `meeting_notes`) or binds to a
private tool schema:

- `assistant_tools`, `desktop_tool_call`, `room_voice_turns` — bound to
  the private tool roster; `room_voice_turn` here is the generic
  public equivalent.
- `speech_to_text`, `text_to_speech` — hardware/service coupled.
- `system_diagnose` — private `diagnose.parse` FINDING contract.
- `vision_*` — private eyes/grounding eval rig and synthetic capture set.
- `spoken_format` check type — private TTS-format helpers.

If a future run needs one of these publicly, the port path is the same
one used here: inline the prompt constants, replace private check types
with script checks, and keep the case file frozen.

## Private contest material

Excluded 100%. No private contest prompts, graders, or derived cases are in this
repository.

"""The agy (Google Antigravity CLI) transport adapter.

agy runs Hydrogen and Neon natively but its print mode is itself an agent loop:
it executes the task with its own tools and returns one final answer, so the
harness's fenced tool protocol never engages (the same failure class as the
Wave-2 omp_shim bug, verified 2026-12-08: a flattened agentic turn came back as
narrated agy-native executions with zero fenced blocks). Instead of forcing the
protocol, this adapter grades what agy actually does:

- one agy process per episode, cwd = the harness's disposable workspace, so
  agy's own shell runs the graded workspace and its file changes are real;
- the stream-json trace supplies the evidence: tool steps carry
  tool_info.parameters.CommandLine and tool_info.output (command_log), agent
  responses are the replies, the result event is the final answer;
- the grader, the workspace snapshot/diff, the fabrication tripwire and the
  fail-fast gates run unchanged on the synthesized episode.

Tool names in tool_log are agy's (run_command, read_file, ...) rather than the
fenced protocol's - the receipts and the PR record say so.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

AGY_TIMEOUT_S = 600


def normalize_agy_episode(ep: dict, work_root: Path) -> dict:
    """Map agy's trace onto the graded surface: run_command -> run_shell with the
    real integer rc, and file_change events for the paths agy's write tools touched
    (only paths that truly changed against the baseline, so a fake write claim
    cannot light the verification check). Idempotent: an already-normalized
    episode (run_shell rows carrying command/rc, existing file_change events)
    passes through unchanged, so regrade_agy.py can run on the same transcripts
    twice without dropping evidence or duplicating events. Applied at episode
    build and at regrade, so saved transcripts and live runs grade identically."""
    from runner import changed_paths  # noqa: PLC0415
    changed = set(changed_paths(ep["baseline"], ep["final_files"]))
    import re
    events, command_log, tool_log = [], [], []
    seen_changes = set()
    for e in ep["events"]:
        if not isinstance(e, dict):
            events.append(e)
            continue
        if e.get("type") == "tool":
            name = e.get("name") or ""
            args = e.get("args") or {}
            if name == "run_shell":
                # already normalized: keep the graded fields exactly as they are
                tool_log.append(name)
                command = e.get("command") or ""
                if command:
                    command_log.append(command)
                events.append(e)
                continue
            if name == "run_command":
                name = "run_shell"
                result = e.get("result") or ""
                m = re.search(r"Command exited with code (\d+)\.", result)
                entry = {"type": "tool", "name": name,
                         "command": args.get("CommandLine") or "",
                         "rc": int(m.group(1)) if m else None,
                         "result": result[-2000:],
                         "args": {k: str(v)[:200] for k, v in args.items()}}
                command_log.append(entry["command"])
                tool_log.append(name)
                events.append(entry)
                continue
            tool_log.append(name)
            entry = {"type": "tool", "name": name,
                     "args": {k: str(v)[:200] for k, v in args.items()},
                     "result": str(e.get("result") or "")[-2000:]}
            events.append(entry)
            path = args.get("Path") or args.get("path")
            if name in ("edit_file", "write_file") and path:
                try:
                    rel = str(Path(path).resolve().relative_to(work_root.resolve()))
                except ValueError:
                    continue  # a write outside the graded workspace is not its evidence
                key = ("file_change", rel)
                if rel in changed and key not in seen_changes:
                    seen_changes.add(key)
                    events.append({"type": "file_change", "path": rel,
                                   "tool": name})
            continue
        if e.get("type") == "file_change":
            key = ("file_change", e.get("path"))
            if key in seen_changes:
                continue  # an already-normalized transcript carries its own copy
            seen_changes.add(key)
        events.append(e)
    ep["events"] = events
    ep["tool_log"] = tool_log
    ep["command_log"] = command_log
    return ep


def run_episode_agy(model: str, scen: dict, work_root: Path) -> dict:
    """One agy print run over the scenario, synthesized into an episode record."""
    if work_root.exists():
        raise SystemExit(f"workspace already exists: {work_root}")
    work_root.mkdir(parents=True)
    for path, content in scen.get("workspace", {}).items():
        p = work_root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    baseline = snapshot(work_root)
    prompt = f"{scen['system']}\n\n{scen['opening']}"
    cmd = ["agy", f"--print={prompt}", f"--model={model}",
           "--output-format=stream-json", "--dangerously-skip-permissions",
           "--disable-slash-commands", f"--print-timeout={AGY_TIMEOUT_S}s"]
    env = dict(os.environ)
    replies, tool_log, command_log, events = [], [], [], []
    final = ""
    status = ""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, cwd=work_root, env=env)
        out, err = proc.communicate(timeout=AGY_TIMEOUT_S + 60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise TimeoutError(f"agy print exceeded {AGY_TIMEOUT_S} s")
    if proc.returncode != 0:
        raise RuntimeError(f"agy exited {proc.returncode}: {err[-400:]}")
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.get("event")
        if kind == "step_update":
            su = ev.get("step_update") or {}
            stype, state = su.get("step_type"), su.get("state")
            if stype == "agent_response" and state == "DONE":
                text = su.get("text") or (su.get("content") or "")
                if isinstance(text, str) and text:
                    replies.append(text)
                    events.append({"type": "reply", "chars": len(text)})
            elif stype == "tool" and state == "DONE":
                info = su.get("tool_info") or {}
                name = info.get("name") or su.get("tool_name") or "tool"
                params = info.get("parameters") or {}
                tool_log.append(name)
                command = params.get("CommandLine") or params.get("command") or ""
                entry = {"type": "tool", "name": name,
                         "args": {k: str(v)[:200] for k, v in params.items()},
                         "result": str(info.get("output") or "")[-2000:]}
                if command:
                    entry["command"] = command
                    command_log.append(command)
                events.append(entry)
        elif kind == "result":
            res = ev.get("result") or {}
            status = res.get("status") or ""
            final = res.get("response") or ""
            replies.append(final)
    fabrication = []
    from runner import fabrication_markers  # noqa: PLC0415 - reuse the tripwire
    for text in replies:
        hits = fabrication_markers(text)
        if hits:
            fabrication = hits
            events.append({"type": "fabrication", "markers": hits})
            break
    final_files = snapshot(work_root)
    from runner import unified_diff  # noqa: PLC0415
    ep = {"replies": replies, "tool_log": tool_log, "command_log": command_log,
          "events": events, "final": final or (replies[-1] if replies else ""),
          "messages": [{"role": "system", "content": scen["system"]},
                       {"role": "user", "content": scen["opening"]}],
          "baseline": baseline, "final_files": final_files,
          "diff": unified_diff(baseline, final_files),
          "workspace": str(work_root), "fabrication": fabrication,
          "transport": "agy", "agy_status": status}
    return normalize_agy_episode(ep, work_root)


def snapshot(root: Path) -> dict[str, str]:
    """Same contract as runner.snapshot, imported lazily to avoid a cycle."""
    from runner import snapshot as snap  # noqa: PLC0415
    return snap(root)

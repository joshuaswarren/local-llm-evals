#!/usr/bin/env python3
"""Run a held-out eval tasks.jsonl (OpenAI-compatible task format) against an
OpenAI-compatible endpoint, writing {"id","output"} JSONL for the suite's scorer.

Usage:
  run_heldout.py --tasks tasks.jsonl --base-url URL --model M --out outputs.jsonl
                 [--api-key K | --api-key-file F] [--max-tokens N] [--timeout S]
                 [--delay S] [--temperature T] [--strip-thinking]
"""
import argparse
import json
import re
import sys
import time
import urllib.request

THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def chat(base, key, model, prompt, max_tokens, temperature, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {key}"} if key else {}),
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-key")
    ap.add_argument("--api-key-file")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--strip-thinking", action="store_true")
    args = ap.parse_args()

    key = args.api_key
    if not key and args.api_key_file:
        key = open(args.api_key_file).read().strip()

    tasks = [json.loads(l) for l in open(args.tasks) if l.strip()]
    done_ids = set()
    try:
        for line in open(args.out):
            if line.strip():
                done_ids.add(json.loads(line)["id"])
    except FileNotFoundError:
        pass

    with open(args.out, "a") as out:
        for t in tasks:
            if t["id"] in done_ids:
                continue
            t0 = time.time()
            try:
                content, reasoning = chat(
                    args.base_url, key, args.model, t["prompt"],
                    args.max_tokens, args.temperature, args.timeout,
                )
            except Exception as e:  # record the failure as an empty output
                content, reasoning = f"[error: {e}]", ""
            text = THINK.sub("", content).strip() if args.strip_thinking else content.strip()
            row = {"id": t["id"], "output": text}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            status = "ok" if not text.startswith("[error:") else "ERR"
            print(f"{t['id']} {status} {time.time()-t0:.1f}s out={len(text)}c reas={len(reasoning)}c", file=sys.stderr, flush=True)
            if args.delay:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()

"""standard-bench CLI.

  standard-bench backfill FILE... [--meta META.json] --out DIR
  standard-bench aggregate --meta META.json --run-id ID --out DIR \
      --suite case355=results.json --suite cyber_edge=score.json \
      --suite sabotage=results.jsonl --suite speed=speed.json \
      --suite efficiency=eff.json
  standard-bench render SCORECARD.json [-o OUT.md]
  standard-bench validate SCORECARD.json
  standard-bench export-hf CARD.json... [--repo-id org/name] --out DIR
      [--require-identity]
  standard-bench sync-hf [--scan DIR] [--out DIR] [--repo-id org/name]
      [--dry-run] [--card CARD.json]...
"""
import argparse
import json
import os
import sys

from . import backfill as bf
from .aggregate import aggregate
from .export_hf import export_hf, missing_identity
from .render import render_markdown
from .schema import dump, load, validate
from .sync_hf import DEFAULT_TOKEN_FILE, sync_hf


def _load(path):
    with open(path) as f:
        return json.load(f)


def _emit(card, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, card["run_id"])
    dump(card, base + ".json")
    with open(base + ".md", "w") as f:
        f.write(render_markdown(card))
    return base


def main(argv=None):
    p = argparse.ArgumentParser(prog="standard-bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backfill", help="convert legacy tok-eff JSONs")
    b.add_argument("files", nargs="+")
    b.add_argument("--meta", help="JSON map of model nick -> identity")
    b.add_argument("--out", required=True)

    a = sub.add_parser("aggregate", help="fold suite artifacts into a scorecard")
    a.add_argument("--meta", required=True, help="run identity JSON")
    a.add_argument("--suite", action="append", default=[],
                   metavar="NAME=PATH")
    a.add_argument("--run-id")
    a.add_argument("--out", required=True)

    r = sub.add_parser("render", help="scorecard JSON -> markdown")
    r.add_argument("card")
    r.add_argument("-o")

    v = sub.add_parser("validate", help="check a scorecard")
    v.add_argument("card")

    x = sub.add_parser("export-hf", help="emit a HuggingFace dataset bundle")
    x.add_argument("cards", nargs="+")
    x.add_argument("--repo-id", default="<user>/standard-bench-scorecards")
    x.add_argument("--out", required=True)
    x.add_argument("--require-identity", action="store_true",
                   help="fail if any card lacks repo/hf_url/engine/tier")

    s = sub.add_parser("sync-hf", help="idempotent HF dataset sync")
    s.add_argument("--scan",
                   default=os.path.expanduser("~/scratch/model-evals"))
    s.add_argument("--out",
                   default=os.path.expanduser(
                       "~/scratch/model-evals/standard-bench/hf-export"))
    s.add_argument("--repo-id",
                   default="joshuaswarren/standard-bench-scorecards")
    s.add_argument("--token-file", default=DEFAULT_TOKEN_FILE)
    s.add_argument("--card", action="append", default=[],
                   help="extra scorecard JSON to merge")
    s.add_argument("--dry-run", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "backfill":
        meta_map = _load(args.meta) if args.meta else {}
        bad = []
        for path in args.files:
            for nick, card in bf.backfill_file(path, meta_map):
                errs = validate(card)
                if errs:
                    bad.append((nick, errs))
                print(_emit(card, args.out) + ".*", nick)
        if bad:
            print("validation warnings:", file=sys.stderr)
            for nick, errs in bad:
                print("  %s: %s" % (nick, "; ".join(errs)), file=sys.stderr)
        return 0

    if args.cmd == "aggregate":
        artifacts = {}
        for s in args.suite:
            name, _, path = s.partition("=")
            artifacts[name] = path
        card = aggregate(_load(args.meta), artifacts, run_id=args.run_id)
        errs = validate(card)
        print(_emit(card, args.out) + ".*")
        for e in errs:
            print("validation warning: " + e, file=sys.stderr)
        return 0

    if args.cmd == "render":
        md = render_markdown(load(args.card))
        if args.o:
            with open(args.o, "w") as f:
                f.write(md)
        else:
            sys.stdout.write(md)
        return 0

    if args.cmd == "validate":
        errs = validate(load(args.card))
        if errs:
            for e in errs:
                print("FAIL: " + e)
            return 1
        print("OK")
        return 0

    if args.cmd == "export-hf":
        cards = [load(c) for c in args.cards]
        bad = []
        for c in cards:
            errs = validate(c)
            if errs:
                bad.append("%s: %s" % (c.get("run_id"), "; ".join(errs)))
        if args.require_identity:
            for c in cards:
                miss = missing_identity(c)
                if miss:
                    bad.append("%s: missing identity %s"
                               % (c.get("run_id"), ", ".join(miss)))
        if bad:
            for e in bad:
                print("FAIL: " + e, file=sys.stderr)
            return 1
        for p in export_hf(cards, args.out, repo_id=args.repo_id):
            print(p)
        return 0

    if args.cmd == "sync-hf":
        status, detail = sync_hf(
            args.scan, args.out, args.repo_id,
            token_file=args.token_file, extra_cards=args.card,
            dry_run=args.dry_run)
        print("%s: %s" % (status, detail))
        return 0 if status != "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())

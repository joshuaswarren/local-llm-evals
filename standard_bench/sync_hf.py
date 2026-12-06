"""sync_hf — idempotent HuggingFace dataset sync.

Collects every `standard-bench/1` scorecard under a scan root, merges them
with the cards already exported (dedupe by run_id, newest generated_at
wins), enforces schema validation + identity completeness, rebuilds the
dataset bundle in a temp dir, diffs it against the live export dir, and
uploads only when the validated diff is non-empty.

The scan skips the export dir itself, virtualenvs, and dot dirs.
"""
import filecmp
import json
import os
import shutil
import tempfile

from .export_hf import export_hf, missing_identity
from .schema import SCHEMA_VERSION, validate

# Standard HF CLI token location (huggingface-cli login writes here).
DEFAULT_TOKEN_FILE = os.path.expanduser(
    "~/.cache/huggingface/token")

_SKIP_DIRS = {".venv", "venv", "env", "__pycache__", "node_modules",
              ".git", "hf-export"}


def find_scorecards(root):
    """Paths under root that parse as standard-bench/1 scorecards."""
    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            if not name.endswith(".json"):
                continue
            p = os.path.join(dirpath, name)
            try:
                with open(p) as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and d.get("schema") == SCHEMA_VERSION:
                paths.append(p)
    return sorted(paths)


def collect_cards(scan_root, outdir=None, extra_cards=None):
    """Merge scanned + already-exported cards keyed by run_id.

    Returns (cards, problems). problems is a list of (path, errors).
    A card that fails validation or identity is a problem and is
    excluded from the merge.
    """
    merged = {}
    problems = []
    paths = find_scorecards(scan_root)
    runs_dir = os.path.join(outdir or "", "data", "runs")
    if outdir and os.path.isdir(runs_dir):
        paths = [os.path.join(runs_dir, n)
                 for n in sorted(os.listdir(runs_dir))
                 if n.endswith(".json")] + paths
    for p in paths + list(extra_cards or []):
        try:
            with open(p) as f:
                card = json.load(f)
        except (OSError, ValueError) as e:
            problems.append((p, ["unreadable: %s" % e]))
            continue
        errs = validate(card)
        if errs:
            problems.append((p, errs))
            continue
        miss = missing_identity(card)
        if miss:
            problems.append((p, ["missing identity %s"
                                 % ", ".join(miss)]))
            continue
        rid = card["run_id"]
        old = merged.get(rid)
        if old is None or (card.get("generated_at") or "") >= (
                old.get("generated_at") or ""):
            merged[rid] = card
    return [merged[k] for k in sorted(merged)], problems


def _tree_signature(root):
    """{relpath: (size, sha1ish)} for every file under root."""
    import hashlib
    sig = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            h = hashlib.sha1()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            sig[rel] = h.hexdigest()
    return sig


def diff_trees(a, b):
    """Repaths that differ between trees a and b (added/removed/changed)."""
    sa, sb = _tree_signature(a), _tree_signature(b)
    return sorted(set(sa) ^ set(sb) |
                  {k for k in set(sa) & set(sb) if sa[k] != sb[k]})


def sync_hf(scan_root, outdir, repo_id, token_file=DEFAULT_TOKEN_FILE,
            extra_cards=None, dry_run=False):
    """Returns (status, detail). status: 'pushed' | 'no-diff' | 'dry-run' |
    'blocked'. detail: human-readable summary."""
    cards, problems = collect_cards(scan_root, outdir, extra_cards)
    if not cards:
        return "blocked", "no valid scorecards found under %s" % scan_root
    notes = ["%d valid card(s)" % len(cards)]
    for p, errs in problems:
        notes.append("rejected %s: %s" % (p, "; ".join(errs)))

    tmp = tempfile.mkdtemp(prefix="sb-export-")
    try:
        export_hf(cards, tmp, repo_id=repo_id)
        if os.path.isdir(outdir):
            changed = diff_trees(tmp, outdir)
        else:
            changed = sorted(_tree_signature(tmp))
        if not changed:
            return "no-diff", "; ".join(notes)
        notes.append("changed: %s" % ", ".join(changed))
        if dry_run:
            return "dry-run", "; ".join(notes)
        if os.path.isdir(outdir):
            shutil.rmtree(outdir)
        shutil.move(tmp, outdir)
        tmp = None
        token = open(os.path.expanduser(token_file)).read().strip()
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=outdir, repo_id=repo_id,
                          repo_type="dataset",
                          commit_message="standard-bench sync: %d scorecards"
                                         % len(cards))
        return "pushed", "; ".join(notes)
    finally:
        if tmp and os.path.isdir(tmp):
            shutil.rmtree(tmp)

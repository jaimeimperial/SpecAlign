"""Collect results for batches that were submitted but never waited out.

A batch is billed from the moment it is created. When a run stops waiting --
the queue ran slow, the process was killed, the timeout fired -- the job keeps
running server-side and its results stay fetchable. config/batch_journal.py
records every submission, so this can go back and get them.

Collected responses land in the response cache. Re-running the original command
afterwards costs nothing for those requests: BatchQueue.submit() serves them
from the cache instead of calling the model.

  python tools/collect_batches.py                 # fetch whatever is ready
  python tools/collect_batches.py --status        # just report, fetch nothing
  python tools/collect_batches.py --wait 3600     # poll until ready or 1h

Nothing here calls a model, so it is always free to run.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from config.batch_journal import BatchJournal
import config.batch_provider as bp

BASE = "https://openrouter.ai/api/v1"
TERMINAL_BAD = ("failed", "expired", "cancelled", "canceled")


def api(path, key, timeout=120):
    req = urllib.request.Request(f"{BASE}{path}",
                                 headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read().decode("utf-8"))


def fetch_results(job, key):
    """Results inline, or behind a URL, depending on how the job reports them."""
    results = job.get("results")
    if isinstance(results, list):
        return results
    if isinstance(results, str) and results.startswith("http"):
        with urllib.request.urlopen(results, timeout=300) as fh:
            text = fh.read().decode("utf-8")
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    for field in ("results_url", "output_file_id"):
        ref = job.get(field)
        if isinstance(ref, str) and ref.startswith("http"):
            with urllib.request.urlopen(ref, timeout=300) as fh:
                text = fh.read().decode("utf-8")
            return [json.loads(l) for l in text.splitlines() if l.strip()]
    return []


def collect(journal, key, verbose=True):
    """-> (batches finished, responses newly cached, batches still waiting)."""
    pending = journal.pending()
    if not pending:
        return 0, 0, 0
    # _body_of is an instance method but touches no instance state; a bare
    # object is enough to borrow it without building a live queue.
    extract = bp.BatchQueue._body_of
    shim = type("_S", (), {})()
    done = cached = waiting = 0

    for row in pending:
        bid = row["batch_id"]
        missing = [q for q in row["requests"] if not journal.has(q["cache_key"])]
        try:
            job = api(f"/batches/{bid}", key)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if verbose:
                print(f"  {bid[:40]:42s} poll failed: {exc}")
            waiting += 1
            continue

        status = job.get("status")
        counts = job.get("request_counts") or {}
        if status in TERMINAL_BAD:
            if verbose:
                print(f"  {bid[:40]:42s} {status} - nothing to collect "
                      f"({job.get('error')})")
            journal.mark_collected(bid)
            continue
        if status not in ("completed", "ended"):
            age = (time.time() - row.get("created", time.time())) / 3600
            if verbose:
                print(f"  {bid[:40]:42s} {status:12s} "
                      f"{counts.get('completed', 0)}/{counts.get('total', 0)} "
                      f"waiting {age:.1f}h")
            waiting += 1
            continue

        by_custom = {q["custom_id"]: q["cache_key"] for q in missing}
        got = 0
        for item in fetch_results(job, key):
            ck = by_custom.get(item.get("custom_id"))
            if not ck:
                continue
            try:
                journal.put(ck, extract(shim, item))
                got += 1
            except Exception as exc:                        # noqa: BLE001
                if verbose:
                    print(f"      {item.get('custom_id')}: {exc}")
        cached += got
        done += 1
        journal.mark_collected(bid)
        if verbose:
            print(f"  {bid[:40]:42s} completed - cached {got}/{len(missing)} "
                  f"outstanding response(s)")
    return done, cached, waiting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true",
                    help="report what is outstanding and exit")
    ap.add_argument("--wait", type=float, default=0.0,
                    help="keep polling up to this many seconds")
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        print("no OPENROUTER_API_KEY in the environment")
        return 1

    journal = BatchJournal(Path(args.cache_dir) if args.cache_dir else None)
    rows = journal.rows()
    pending = journal.pending()
    cached_files = len(list(journal.responses.glob("*.json")))
    print(f"journal     : {journal.journal_path}")
    print(f"batches     : {len(rows)} recorded, {len(pending)} with outstanding results")
    print(f"cache       : {cached_files} response(s)\n")
    if not pending:
        print("nothing outstanding")
        return 0

    if args.status:
        for row in pending:
            miss = sum(1 for q in row["requests"] if not journal.has(q["cache_key"]))
            age = (time.time() - row.get("created", time.time())) / 3600
            print(f"  {row['batch_id'][:40]:42s} {miss}/{len(row['requests'])} "
                  f"outstanding, submitted {age:.1f}h ago")
        return 0

    deadline = time.time() + max(args.wait, 0.0)
    total_cached = 0
    while True:
        done, cached, waiting = collect(journal, key)
        total_cached += cached
        if not waiting:
            break
        if time.time() >= deadline:
            print(f"\n{waiting} batch(es) still running; re-run later to collect")
            break
        time.sleep(args.interval)

    print(f"\ncached {total_cached} response(s)")
    if total_cached:
        print("re-run the original command: those requests are now free")
    return 0


if __name__ == "__main__":
    sys.exit(main())

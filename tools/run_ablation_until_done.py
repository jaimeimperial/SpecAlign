"""Drive the batch ablation to completion, unattended, across a stalled queue.

A batch run against a queue that is not draining cannot finish in one pass: the
client waits, gives up, and the work sits server-side. The journal and response
cache make that recoverable, and this is the loop that uses them:

    collect anything the queue has finished   (free)
    run the ablation                          (cached requests cost nothing)
    if it did not finish, wait and repeat

Each cycle makes progress even when the queue is slow, because every response
collected is one the next attempt does not pay for or wait on again. A cycle
that collects nothing and completes nothing just costs a poll.

Stops for three reasons, and says which:
  done      every configuration has results
  credits   the key is exhausted -- retrying cannot help, so it stops at once
  deadline  --max-hours elapsed; progress so far is kept and collectable

Usage:
  python tools/run_ablation_until_done.py --design openmsp430 --paths 1,3,5
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

# Substrings that mean more money will not help. Retrying on these just burns
# wall clock and produces the same refusal.
#
# Each one has to be specific enough that it cannot occur in ordinary run
# output. A bare "402" is not: the ablation echoes every assertion with its
# line number, so "ID: 402 - @(posedge dbg_clk) ..." would trip the check and
# a run that had in fact finished would be reported as a credit stop.
# Match the HTTP status the way the provider sends
# it instead.
CREDIT_MARKERS = ("key limit exceeded", "insufficient credit", "quota exceeded",
                  '"code":402', "status 402", "402 from http",
                  "payment required", "exceeds your available balance")


def out_path(design, paths, batch=True, sample=None, cache=False):
    stem = f"ablation_paths_{design}" + ("_batch" if batch else "_interactive")
    if sample:
        stem += f"_n{sample}"
    if cache:
        stem += "_cached"
    stem += "_k" + "-".join(str(p) for p in paths)
    return ROOT / "analysis" / (stem + ".json")


def state(path, paths):
    """-> (configs with results, configs still missing)."""
    if not path.exists():
        return [], [str(p) for p in paths]
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return [], [str(p) for p in paths]
    cfg = d.get("configs", {})
    done = [k for k in map(str, paths)
            if k in cfg and "error" not in cfg[k] and "totals" in cfg[k]]
    return done, [k for k in map(str, paths) if k not in done]


def run(cmd, log, tag):
    log.write(f"\n===== {tag} :: {time.strftime('%H:%M:%S')} =====\n")
    log.flush()
    proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace")
    log.write(proc.stdout or "")
    log.flush()
    return proc.returncode, (proc.stdout or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="openmsp430")
    ap.add_argument("--paths", default="1,3,5")
    ap.add_argument("--model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--item-workers", type=int, default=512)
    ap.add_argument("--batch-timeout", type=float, default=7200,
                    help="per-batch wait before giving up and cycling back to "
                         "collect; the job stays journalled either way")
    ap.add_argument("--collect-wait", type=float, default=1800,
                    help="seconds to let the collector poll each cycle")
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    paths = [int(p) for p in args.paths.split(",") if p.strip()]
    target = out_path(args.design, paths)
    logpath = Path(args.log) if args.log else ROOT / "analysis" / "ablation_driver.log"
    deadline = time.time() + args.max_hours * 3600
    cycle = 0

    ablate = [PY, "-u", "tools/ablate_paths.py", "--design", args.design,
              "--paths", args.paths, "--batch", "--model", args.model,
              "--item-workers", str(args.item_workers),
              "--batch-timeout", str(args.batch_timeout)]
    collect = [PY, "-u", "tools/collect_batches.py",
               "--wait", str(args.collect_wait), "--interval", "120"]

    with open(logpath, "a", encoding="utf-8") as log:
        log.write(f"\n\n######## driver start {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"design={args.design} k={paths} ########\n")
        while True:
            cycle += 1
            done, missing = state(target, paths)
            print(f"[DRIVER] cycle {cycle}: have k={done or '-'}, "
                  f"need k={missing}", flush=True)
            log.write(f"[DRIVER] cycle {cycle}: have {done}, need {missing}\n")
            if not missing:
                print(f"[DRIVER] COMPLETE - all configs present in "
                      f"{target.name}", flush=True)
                log.write("[DRIVER] COMPLETE\n")
                return 0
            if time.time() > deadline:
                print(f"[DRIVER] DEADLINE after {args.max_hours}h; "
                      f"have k={done}, missing k={missing}", flush=True)
                log.write("[DRIVER] DEADLINE\n")
                return 2

            # Collect first: anything already finished server-side becomes a
            # cache hit in the attempt that follows, so the attempt is cheaper
            # and shorter than the one before it.
            run(collect, log, f"collect (cycle {cycle})")

            code, text = run(ablate, log, f"ablate (cycle {cycle})")
            low = text.lower()
            if any(m in low for m in CREDIT_MARKERS):
                print("[DRIVER] STOPPED - the key is out of credit. "
                      "Raise the limit, then re-run this driver; collected "
                      "responses are cached and will not be paid for twice.",
                      flush=True)
                log.write("[DRIVER] STOPPED on credits\n")
                return 3

            done_after, missing_after = state(target, paths)
            if not missing_after:
                print(f"[DRIVER] COMPLETE - all configs present in "
                      f"{target.name}", flush=True)
                log.write("[DRIVER] COMPLETE\n")
                return 0
            if done_after != done:
                print(f"[DRIVER] progress: now have k={done_after}", flush=True)
            # Nothing gained this cycle means the queue is still stuck; pause
            # before polling again rather than spinning on it.
            time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())

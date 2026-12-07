"""Ablation over REASONING_PATH_NUM: one spec pass, one RTL pass, no refinement.

Self-consistency votes over k reasoning paths. k=3 has been the default
throughout, never measured. This runs the same assertions at several k on
identical inputs so the only thing that varies is the vote width.

What runs, per k:
  1. SVA alignment checking against the specification
  2. RTL alignment checking, on the items the specification left UNKNOWN

Nothing else -- no spec refinement, no RTL refinement, no evidence extraction,
no signal validation, and exactly one turn of each stage. The stages are
invoked directly rather than through sva_alignment(), which would also run the
spec refiner.

Every k sees the SAME item list, so the configurations can be compared
pairwise per assertion, not just in aggregate. --sample draws a deterministic
subset (seeded) when the full set is too expensive; the subset is written to
the report so a later run can reuse it exactly.

Note on cost: majority early-exit means k is an upper bound on calls per item,
not the count. k=3 stops at 2 calls when the first two agree.

Usage:
  python tools/ablate_paths.py --design openmsp430 --paths 1,3,5 [--sample 300]
Writes: analysis/ablation_paths_<design>.json
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import config.providers as providers
import config.runs as runs
import config.settings as setgs
import config.svaclass as sc

LABEL = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN"}
PRICES = {"anthropic/claude-opus-5.5": (5e-6, 25e-6),
          "claude-opus-5.5": (5e-6, 25e-6), "claude-opus-5": (5e-6, 25e-6)}


def pricing(model, batch):
    for key, (a, b) in PRICES.items():
        if model.replace(":batch", "") == key:
            return (a / 2, b / 2) if batch else (a, b)
    return (0.0, 0.0)


def settings(paths, provider, model, strength, batch, item_workers,
             cache, cache_ttl, cache_scope, min_effort="low",
             batch_timeout=None):
    extra = {}
    if batch_timeout:
        # Giving up early is a scheduling choice, not a loss: the batch is
        # journalled and collectable (tools/collect_batches.py).
        extra["BATCH_TIMEOUT"] = float(batch_timeout)
    if model:
        extra["MODEL"] = model
    if min_effort:
        extra["REASONING_MIN_EFFORT"] = min_effort
    if batch:
        extra["BATCH_MODE"] = True
    if cache:
        extra["PROMPT_CACHING"] = True
        extra["PROMPT_CACHE_TTL"] = cache_ttl
        extra["PROMPT_CACHE_SCOPE"] = cache_scope
    if provider == "anthropic":
        extra["ANTHROPIC_MAX_TOKENS"] = 32000
    return setgs.RunConfig(
        PROVIDER=provider,
        REASONING_STRENGTH=strength,
        REASONING_PATH_NUM=paths,          # the variable under test
        SVA_ALIGNMENT=True,
        RTL_CHECKING=True,
        PROPERTY_ALIGNMENT=False,
        PROPERTY_BANK_ALIGNMENT=False,
        RTL_REFINEMENT=False,
        EVIDENCE=False,
        SIGNAL_VALIDATION=False,
        RTL_STRIP_ASSERTIONS=True,
        RAG_TOP_K=6,
        RTL_TOP_K=15,
        ITEM_WORKERS=item_workers or (64 if batch else 16),
        USAGE_STATS=False,
        **extra,
    )


usage = {"calls": 0, "input": 0, "output": 0}
lock = threading.Lock()


def meter():
    import config.batch_provider as bp
    targets = [providers._Responses, bp.BatchingResponses]
    originals = [(t, t.create) for t in targets]

    def make(orig):
        def metered(self, *a, **kw):
            r = orig(self, *a, **kw)
            with lock:
                usage["calls"] += 1
                usage["input"] += getattr(r.usage, "input_tokens", 0) or 0
                usage["output"] += getattr(r.usage, "output_tokens", 0) or 0
            return r
        return metered
    for t, o in originals:
        t.create = make(o)
    return lambda: [setattr(t, "create", o) for t, o in originals]


def load_svas(design, sample, seed):
    sva_file = sorted((ROOT / "designs" / design / "sva").glob("*.txt"))[0]
    lines = [l.strip() for l in open(sva_file, encoding="utf-8") if l.strip()]
    if sample and sample < len(lines):
        idx = sorted(random.Random(seed).sample(range(len(lines)), sample))
        return [(i, lines[i]) for i in idx], sva_file.name
    return list(enumerate(lines)), sva_file.name


def run_one(design, items, paths, args, price):
    before = dict(usage)
    t0 = time.time()
    tag = f"AblationPaths{paths}"
    if args.model:
        tag += "_" + args.model.split("/")[-1].replace(":", "-")
    if args.batch:
        tag += "_batch"

    manager = runs.RunManager()
    manager.create_run(design, settings=settings(
        paths, args.provider, args.model, args.reasoning_strength, args.batch,
        args.item_workers, args.cache, args.cache_ttl, args.cache_scope,
        batch_timeout=args.batch_timeout), run_tag=tag)
    state = manager.run_state
    run_dir = Path(state.context.run_dir)

    manifest = json.loads((run_dir / "rtl_assertion_strip.json").read_text(encoding="utf-8"))
    if manifest.get("remaining", 1) != 0:
        raise RuntimeError(f"{design}: assertions survived stripping: {manifest}")

    # Keyed by the ORIGINAL line number so every k scores the same assertion.
    state.svas = {src: sc.SVA(id=src, text=text, original_text=text)
                  for src, text in items}

    print(f"\n{'=' * 76}\n{design}: {len(items)} assertions, "
          f"REASONING_PATH_NUM={paths}\n{'=' * 76}", flush=True)
    manager.sva_stages[0].run(state)
    manager.rtl_alignment("sva")

    rows = []
    for src, text in items:
        it = state.svas[src]
        rows.append({"line": src, "sva": text,
                     "spec_verdict": LABEL.get(it.spec_verdict),
                     "verdict": LABEL.get(it.verdict),
                     "decided_by": it.verdict_level})
    spent = {k: usage[k] - before[k] for k in usage}
    return rows, {"run_dir": str(run_dir.relative_to(ROOT)), **spent,
                  "cost_usd": round(spent["input"] * price[0]
                                    + spent["output"] * price[1], 4),
                  "minutes": round((time.time() - t0) / 60, 1)}


def tally(rows):
    out = {"spec": {v: 0 for v in LABEL.values()},
           "final": {v: 0 for v in LABEL.values()},
           "decided_by": {}}
    for r in rows:
        if r["spec_verdict"]:
            out["spec"][r["spec_verdict"]] += 1
        if r["verdict"]:
            out["final"][r["verdict"]] += 1
        k = r["decided_by"] or "none"
        out["decided_by"][k] = out["decided_by"].get(k, 0) + 1
    n = len(rows)
    out["total"] = n
    if n:
        out["entails_rate"] = round(out["final"]["ENTAILS"] / n, 4)
        out["unknown_rate"] = round(out["final"]["UNKNOWN"] / n, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="openmsp430")
    ap.add_argument("--paths", default="1,3,5")
    ap.add_argument("--sample", type=int, default=None,
                    help="run a deterministic subset instead of every assertion")
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--reasoning-strength", default="medium")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--cache-ttl", default="5m", choices=["5m", "1h"])
    ap.add_argument("--cache-scope", default="system+context",
                    choices=["system", "system+context"])
    ap.add_argument("--item-workers", type=int, default=None)
    ap.add_argument("--batch-timeout", type=float, default=None,
                    help="seconds to wait on a batch before giving up; the job "
                         "is journalled either way (default: 24h, the window "
                         "the API promises)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the item count and planned configurations, "
                         "then exit without calling the model")
    args = ap.parse_args()

    paths = [int(p) for p in args.paths.split(",") if p.strip()]
    items, sva_file = load_svas(args.design, args.sample, args.seed)
    cfg = settings(paths[0], args.provider, args.model, args.reasoning_strength,
                   args.batch, args.item_workers, args.cache, args.cache_ttl,
                   args.cache_scope, batch_timeout=args.batch_timeout)
    price = pricing(cfg.model_id(), args.batch)

    print(f"[INFO] design={args.design} source={sva_file} items={len(items)}"
          f"{' (sampled, seed %d)' % args.seed if args.sample else ' (all)'}")
    print(f"[INFO] k = {paths}   model={cfg.model_id()} "
          f"strength={args.reasoning_strength} batch={args.batch} "
          f"cache={args.cache and args.cache_scope + '/' + args.cache_ttl}")
    print(f"[INFO] spec pass + RTL pass, one turn, no refinement, "
          f"no signal validation")
    if args.dry_run:
        print("[INFO] dry run; nothing called")
        return

    # The name carries what distinguishes the run. Without this a verification
    # run and the real one write to the same path, and whichever finishes last
    # silently replaces the other.
    stem = f"ablation_paths_{args.design}"
    stem += "_batch" if args.batch else "_interactive"
    if args.sample:
        stem += f"_n{args.sample}"
    if args.cache:
        stem += "_cached"
    stem += "_k" + "-".join(str(p) for p in paths)
    out_path = ROOT / "analysis" / (stem + ".json")
    report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "design": args.design, "sva_file": sva_file,
              "items": len(items),
              "sampled": bool(args.sample), "seed": args.seed if args.sample else None,
              "item_lines": [i for i, _ in items],
              "settings": {"model": cfg.model_id(),
                           "reasoning_strength": args.reasoning_strength,
                           "batch": args.batch, "prompt_caching": args.cache,
                           "refinement": False, "signal_validation": False,
                           "stages": ["SVA_Alignment_Checking",
                                      "SVA_RTL_Alignment_Checking"]},
              "configs": {}}
    restore = meter()
    try:
        for k in paths:
            try:
                rows, meta = run_one(args.design, items, k, args, price)
            except Exception:
                traceback.print_exc()
                report["configs"][str(k)] = {"error": traceback.format_exc(limit=3)}
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                continue
            report["configs"][str(k)] = {**meta, "totals": tally(rows), "items": rows}
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            t = report["configs"][str(k)]["totals"]
            print(f"[DONE] k={k}: E {t['final']['ENTAILS']} "
                  f"C {t['final']['CONTRADICTS']} U {t['final']['UNKNOWN']} "
                  f"| decided_by {t['decided_by']} "
                  f"| {meta['calls']} calls ${meta['cost_usd']} {meta['minutes']}min",
                  flush=True)
    finally:
        restore()

    report["usage"] = {**usage, "cost_usd": round(usage["input"] * price[0]
                                                  + usage["output"] * price[1], 4)}
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

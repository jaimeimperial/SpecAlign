"""Alignment checking only, over a generated mutant set: spec pass then RTL pass.

Differs from rerun_mutation_stripped.py in what it exercises. That harness
injects every mutant as a spec-UNKNOWN so it routes straight to the RTL pass,
because the v3 question was whether the RTL level can reject a false assertion.
Here both levels run, in the hierarchical order a real run uses:

  1. SVA alignment checking against the specification
  2. RTL alignment checking, on the items the specification left UNKNOWN

Nothing else. No spec refinement (sva_stages[1]), no RTL refinement, no
evidence extraction, no signal validation. The last is deliberate rather than
incidental: SignalValidation would screen assertions before the RTL pass and
change which items reach it, which is a different experiment, and the golden
and v3 baselines this is read against predate it.

Items the specification resolves never reach the RTL pass, so a mutant's
`decided_by` says which level caught it -- the number this run exists to
produce.

Usage:
  python tools/run_mutants_v4.py --mutants analysis/mutants_v4.json \
      --model anthropic/claude-opus-5.5 --batch
Writes: analysis/mutants_v4_results[_<model>][_<strength>].json
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from collections import defaultdict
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

DESIGNS = ["opentitan_i2c", "spi_device", "aes", "sysrst_ctrl"]
LABEL = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN"}
# A mutant is false of the RTL, so CONTRADICTS is the right answer at either
# level. ENTAILS is the failure that matters: a defect accepted as correct.
OUTCOME = {0: "CAUGHT", 1: "MISSED", 2: "UNRESOLVED"}

# Per-token list prices, used only to report what the run cost.
PRICES = {
    "anthropic/claude-opus-5.5": (5e-6, 25e-6),
    "claude-opus-5.5": (5e-6, 25e-6),
    "claude-opus-5": (5e-6, 25e-6),
    "anthropic/claude-sonnet-5.5": (3e-6, 15e-6),
}


def pricing(model, batch):
    for key, (pin, pout) in PRICES.items():
        if model.replace(":batch", "") == key:
            return (pin / 2, pout / 2) if batch else (pin, pout)
    return (0.0, 0.0)


def settings(provider, model, strength, batch, item_workers, min_effort="low",
             cache=False, cache_ttl="5m", cache_scope="system+context"):
    extra = {}
    if model:
        extra["MODEL"] = model
    if cache:
        extra["PROMPT_CACHING"] = True
        extra["PROMPT_CACHE_TTL"] = cache_ttl
        # "system+context" puts a breakpoint on the per-item user block too.
        # An item's three reasoning paths resend the retrieved context
        # byte-for-byte, and that re-transmission is the largest share of input
        # spend -- path 1 writes the entry, paths 2 and 3 read it. This only
        # pays off when the paths run back-to-back, which they do here (one
        # worker thread owns an item and loops its paths). In batch the paths
        # go out in parallel inside one job, nothing can read what another is
        # writing, and the block is billed at the write premium and never read.
        extra["PROMPT_CACHE_SCOPE"] = cache_scope
    if min_effort:
        # The spec pass summarises each SVA in natural language with reasoning
        # disabled. claude-opus-5.5 refuses that outright ("Reasoning is
        # mandatory for this endpoint"), batch or not, so ask for the least it
        # will accept. The verdict calls are untouched and still run three
        # paths at REASONING_STRENGTH.
        extra["REASONING_MIN_EFFORT"] = min_effort
    if batch:
        extra["BATCH_MODE"] = True
    if provider == "anthropic":
        # Thinking counts against max_tokens; the 16000 default truncates a
        # long chain of thought, and a truncated reply carries no verdict.
        extra["ANTHROPIC_MAX_TOKENS"] = 32000
    return setgs.RunConfig(
        PROVIDER=provider,
        REASONING_STRENGTH=strength,
        REASONING_PATH_NUM=3,
        SVA_ALIGNMENT=True,
        RTL_CHECKING=True,
        PROPERTY_ALIGNMENT=False,
        PROPERTY_BANK_ALIGNMENT=False,
        # Refinement is off at both levels, and the stages are invoked directly
        # below rather than through sva_alignment(), which would also run the
        # spec refiner. Two guards for one property, because the cost of a
        # silent refinement pass is a wrong answer to the question asked.
        RTL_REFINEMENT=False,
        EVIDENCE=False,
        SIGNAL_VALIDATION=False,
        RTL_STRIP_ASSERTIONS=True,
        RAG_TOP_K=6,
        RTL_TOP_K=15,
        # Batch coalesces whatever is in flight, so a small worker count would
        # mean many shallow batches. Blocked threads are cheap: they wait on a
        # future, not a connection.
        ITEM_WORKERS=item_workers or (64 if batch else 8),
        USAGE_STATS=False,
        **extra,
    )


usage = {"calls": 0, "input": 0, "output": 0}
usage_lock = threading.Lock()


def meter():
    import config.batch_provider as batch_provider
    targets = [providers._Responses, batch_provider.BatchingResponses]
    originals = [(t, t.create) for t in targets]

    def make(original):
        def metered(self, *args, **kwargs):
            r = original(self, *args, **kwargs)
            with usage_lock:
                usage["calls"] += 1
                usage["input"] += getattr(r.usage, "input_tokens", 0) or 0
                usage["output"] += getattr(r.usage, "output_tokens", 0) or 0
            return r
        return metered

    for t, o in originals:
        t.create = make(o)
    return lambda: [setattr(t, "create", o) for t, o in originals]


def run_design(design, mutants, provider, model, strength, batch, item_workers,
               price, min_effort="low", cache=False, cache_ttl="5m",
               cache_scope="system+context"):
    before = dict(usage)
    t0 = time.time()
    tag = "MutantsV4"
    if model:
        tag += "_" + model.split("/")[-1].replace(":", "-")
    if strength != "medium":
        tag += f"_{strength}"
    if batch:
        tag += "_batch"

    manager = runs.RunManager()
    manager.create_run(design, settings=settings(provider, model, strength,
                                                 batch, item_workers, min_effort,
                                                 cache, cache_ttl, cache_scope),
                       run_tag=tag)
    state = manager.run_state
    run_dir = Path(state.context.run_dir)

    manifest = json.loads((run_dir / "rtl_assertion_strip.json").read_text(encoding="utf-8"))
    if manifest.get("remaining", 1) != 0:
        raise RuntimeError(f"{design}: assertions survived stripping: {manifest}")

    # Injected directly instead of load_from_text(), which would read the
    # design's golden SVA file.
    state.svas = {i: sc.SVA(id=i, text=m["mutant"], original_text=m["mutant"])
                  for i, m in enumerate(mutants)}

    print(f"\n{'=' * 76}\n{design}: {len(mutants)} mutants -> spec pass, then RTL pass"
          f"\n{'=' * 76}", flush=True)
    manager.sva_stages[0].run(state)          # specification alignment checking
    manager.rtl_alignment("sva")              # RTL pass on the spec-UNKNOWNs

    rows = []
    for i, m in enumerate(mutants):
        item = state.svas[i]
        rows.append({**m,
                     "spec_verdict": LABEL.get(item.spec_verdict),
                     "verdict": LABEL.get(item.verdict),
                     "outcome": OUTCOME.get(item.verdict),
                     "decided_by": item.verdict_level})

    spent = {k: usage[k] - before[k] for k in usage}
    return rows, {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "calls": spent["calls"], "input": spent["input"], "output": spent["output"],
        "cost_usd": round(spent["input"] * price[0] + spent["output"] * price[1], 4),
        "minutes": round((time.time() - t0) / 60, 1),
    }


def tally(rows):
    out = {"spec": {v: 0 for v in LABEL.values()},
           "rtl": {v: 0 for v in LABEL.values()},
           "final": {o: 0 for o in OUTCOME.values()},
           "decided_by": defaultdict(int)}
    for r in rows:
        if r["spec_verdict"]:
            out["spec"][r["spec_verdict"]] += 1
        if r["decided_by"] == "rtl" and r["verdict"]:
            out["rtl"][r["verdict"]] += 1
        if r["outcome"]:
            out["final"][r["outcome"]] += 1
        out["decided_by"][r["decided_by"] or "none"] += 1
    out["decided_by"] = dict(out["decided_by"])
    total = sum(out["final"].values())
    out["total"] = total
    if total:
        out["strict_catch_rate"] = round(out["final"]["CAUGHT"] / total, 4)
        out["false_entails_rate"] = round(out["final"]["MISSED"] / total, 4)
    return out


def by_category(rows):
    cats = {}
    for r in rows:
        cats.setdefault(r["error_category"], []).append(r)
    return {c: tally(v) for c, v in sorted(cats.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutants", default="analysis/mutants_v4.json")
    ap.add_argument("--designs", default=",".join(DESIGNS))
    ap.add_argument("--provider", default="openrouter",
                    choices=["openrouter", "anthropic", "openai"])
    ap.add_argument("--model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--reasoning-strength", default="medium",
                    choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--item-workers", type=int, default=None)
    ap.add_argument("--cache", action="store_true",
                    help="prompt caching; with --cache-scope system+context an "
                         "item's reasoning paths 2 and 3 read what path 1 wrote")
    ap.add_argument("--cache-ttl", default="5m", choices=["5m", "1h"],
                    help="5m is enough for back-to-back paths and its write "
                         "premium is lower; 1h is for batch, whose rounds are "
                         "minutes apart")
    ap.add_argument("--cache-scope", default="system+context",
                    choices=["system", "system+context"])
    ap.add_argument("--min-reasoning-effort", default="low",
                    help="effort for the steps that would otherwise disable "
                         "reasoning; '' restores disabling it outright")
    args = ap.parse_args()

    data = json.loads(Path(args.mutants).read_text(encoding="utf-8"))
    by_design = defaultdict(list)
    for m in data["mutants"]:
        by_design[m["design"]].append(m)
    run_designs = [d.strip() for d in args.designs.split(",") if d.strip()]

    cfg = settings(args.provider, args.model, args.reasoning_strength,
                   args.batch, args.item_workers, args.min_reasoning_effort,
                   args.cache, args.cache_ttl, args.cache_scope)
    price = pricing(cfg.model_id(), args.batch)
    restore = meter()

    # The mutant-set stem is part of the name: without it a one-mutant re-run
    # under the same model and flags writes to the same path and overwrites the
    # full set's results.
    name = (Path(args.mutants).stem + "_results_"
            + cfg.MODEL.replace("/", "_").replace(":", "-"))
    if args.reasoning_strength != "medium":
        name += f"_{args.reasoning_strength}"
    if args.batch:
        name += "_batch"
    if args.cache:
        name += "_cached"
    out_path = ROOT / "analysis" / (name + ".json")

    print(f"[INFO] provider={args.provider} model={cfg.model_id()} "
          f"strength={args.reasoning_strength} paths={cfg.REASONING_PATH_NUM} "
          f"batch={args.batch} workers={cfg.ITEM_WORKERS} "
          f"cache={args.cache and args.cache_scope + '/' + args.cache_ttl}")
    print(f"[INFO] refinement OFF at both levels; signal validation OFF")
    print(f"[INFO] {sum(len(by_design[d]) for d in run_designs)} mutants -> {out_path.name}")

    report = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": ("Hierarchical alignment checking over the saturated mutant "
                    "set: specification pass, then RTL pass on what it left "
                    "UNKNOWN. No refinement at either level."),
        "mutant_set": args.mutants,
        "source_assertions": data.get("source_assertions"),
        "settings": {"provider": args.provider, "model": cfg.model_id(),
                     "reasoning_strength": args.reasoning_strength,
                     "reasoning_paths": cfg.REASONING_PATH_NUM,
                     "batch": args.batch,
                     "prompt_caching": args.cache,
                     "cache_ttl": args.cache_ttl if args.cache else None,
                     "cache_scope": args.cache_scope if args.cache else None,
                     "rtl_strip_assertions": True, "refinement": False,
                     "signal_validation": False},
        "verdict_meaning": {"CAUGHT": "CONTRADICTS", "UNRESOLVED": "UNKNOWN",
                            "MISSED": "ENTAILS (the defect was accepted)"},
        "designs": {},
    }

    try:
        for design in run_designs:
            mutants = by_design.get(design, [])
            if not mutants:
                print(f"[WARN] {design}: no mutants, skipping")
                continue
            try:
                rows, meta = run_design(design, mutants, args.provider, args.model,
                                        args.reasoning_strength, args.batch,
                                        args.item_workers, price,
                                        args.min_reasoning_effort, args.cache,
                                        args.cache_ttl, args.cache_scope)
            except Exception:
                traceback.print_exc()
                report["designs"][design] = {"error": traceback.format_exc(limit=3)}
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                continue
            report["designs"][design] = {
                **meta, "totals": tally(rows), "by_error_category": by_category(rows),
                "mutants": rows}
            # Written after every design: a crash four designs in should not
            # discard the three that finished.
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            t = report["designs"][design]["totals"]
            print(f"[DONE] {design}: CAUGHT {t['final']['CAUGHT']} "
                  f"MISSED {t['final']['MISSED']} UNRESOLVED {t['final']['UNRESOLVED']} "
                  f"| decided_by {t['decided_by']} "
                  f"| ${meta['cost_usd']} {meta['minutes']}min", flush=True)
    finally:
        restore()

    done = [d for d, v in report["designs"].items() if "error" not in v]
    allrows = [r for d in done for r in report["designs"][d]["mutants"]]
    report["totals"] = tally(allrows)
    report["by_error_category"] = by_category(allrows)
    report["usage"] = {**usage,
                       "cost_usd": round(usage["input"] * price[0]
                                         + usage["output"] * price[1], 4)}
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    t = report["totals"]
    print(f"\n{'=' * 76}")
    print(f"TOTAL {t['total']} mutants: CAUGHT {t['final']['CAUGHT']} "
          f"MISSED {t['final']['MISSED']} UNRESOLVED {t['final']['UNRESOLVED']} "
          f"(catch {t.get('strict_catch_rate', 0):.1%}, "
          f"false-entails {t.get('false_entails_rate', 0):.1%})")
    print(f"decided by: {t['decided_by']}")
    for cat, c in report["by_error_category"].items():
        print(f"  {cat:20s} n={c['total']:>3d}  CAUGHT {c['final']['CAUGHT']:>3d}  "
              f"MISSED {c['final']['MISSED']:>3d}  UNRESOLVED {c['final']['UNRESOLVED']:>3d}")
    print(f"{usage['calls']} calls, ${report['usage']['cost_usd']}")
    print(f"wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

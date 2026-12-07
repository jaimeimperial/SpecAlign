"""SVA alignment loop over the four full designs: APB, uart, sockit, openmsp430.

Property loop off, evidence off: this is the SVA loop only, with the
hierarchical RTL pass enabled, at the same settings as the golden-set runs
(tools/rerun_golden_stripped.py). Designs run sequentially; each one writes its own summary as
soon as it finishes, so an interruption never loses a completed design.

    python tools/run_sva_loop_all.py                 # all four
    python tools/run_sva_loop_all.py --designs APB   # one
    python tools/run_sva_loop_all.py --resume        # skip designs already summarised
    python tools/run_sva_loop_all.py --dry-run       # cost projection, no API calls
"""

import argparse
import json
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config.runs as runs
import config.settings as setgs
import config.providers as providers

DESIGNS = ["APB", "uart", "sockit", "openmsp430"]
LABEL = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN"}
OUT = ROOT / "analysis" / "sva_loop_all_designs.json"

# Claude list prices per token.
PRICES = {
    "claude-opus-5": (5e-6, 25e-6),
    "claude-sonnet-5": (2e-6, 10e-6),
    "claude-haiku-4-5": (1e-6, 5e-6),
}


def settings(model, reasoning_strength, rtl_refinement=False,
             signal_validation=True, rtl_iterations=3):
    return setgs.RunConfig(
        PROVIDER="anthropic",
        MODEL=model,
        ANTHROPIC_MODEL=model,
        # Thinking tokens count against max_tokens; the 16000 default truncates
        # a long chain of thought, and a truncated reply returns no verdict.
        ANTHROPIC_MAX_TOKENS=32000,
        REASONING_STRENGTH=reasoning_strength,
        # --- SVA loop only ---
        PROPERTY_ALIGNMENT=False,
        PROPERTY_BANK_ALIGNMENT=False,
        SVA_ALIGNMENT=True,
        SVA_ITERATIONS=2,
        EVIDENCE=False,
        # --- hierarchical RTL pass ---
        RTL_CHECKING=True,
        RTL_STRIP_ASSERTIONS=True,
        RTL_REFINEMENT=rtl_refinement,
        RTL_ITERATIONS=rtl_iterations,
        RTL_TOP_K=15,
        # Deterministic well-formedness check before the RTL pass; no API calls.
        SIGNAL_VALIDATION=signal_validation,
        # --- retrieval / self-consistency ---
        RAG_ENABLED=True,
        RAG_TOP_K=6,
        REASONING_PATH_NUM=3,
        ITEM_WORKERS=4,
        USAGE_STATS=False,
    )


usage = {"calls": 0, "input": 0, "output": 0}
usage_lock = threading.Lock()


def meter():
    """Count calls and tokens on the Anthropic adapter.

    _AnthropicResponses overrides create(), so patching providers._Responses
    would leave the run reporting zero calls and zero cost.
    """
    import config.anthropic_provider as anthropic_provider

    target = anthropic_provider._AnthropicResponses
    original = target.create

    def metered(self, *args, **kwargs):
        r = original(self, *args, **kwargs)
        with usage_lock:
            usage["calls"] += 1
            usage["input"] += getattr(r.usage, "input_tokens", 0) or 0
            usage["output"] += getattr(r.usage, "output_tokens", 0) or 0
        return r

    target.create = metered
    return lambda: setattr(target, "create", original)


def sva_count(design):
    sva_dir = ROOT / "designs" / design / "sva"
    files = sorted(p for p in sva_dir.glob("*.txt") if p.parent == sva_dir)
    if not files:
        raise FileNotFoundError(f"{design}: no .txt in {sva_dir}")
    if len(files) > 1:
        raise RuntimeError(f"{design}: expected one SVA file, found {[f.name for f in files]}")
    return sum(1 for line in open(files[0], encoding="utf-8") if line.strip())


def run_design(design, model, reasoning_strength):
    before = dict(usage)
    t0 = time.time()

    manager = runs.RunManager()
    manager.create_run(design, settings=settings(model, reasoning_strength),
                       run_tag="SVALoop")
    run_dir = Path(manager.run_state.context.run_dir)
    print(f"[{design}] run dir: {run_dir}", flush=True)

    manager.sva_alignment()
    state = manager.run_state

    items = []
    spec_counts = {"CONTRADICTS": 0, "ENTAILS": 0, "UNKNOWN": 0}
    final_counts = {"CONTRADICTS": 0, "ENTAILS": 0, "UNKNOWN": 0}
    rtl_decided = 0
    for sid, item in state.svas.items():
        spec = LABEL.get(item.spec_verdict)
        final = LABEL.get(item.verdict)
        if spec:
            spec_counts[spec] += 1
        if final:
            final_counts[final] += 1
        if item.verdict_level == "rtl":
            rtl_decided += 1
        items.append({"id": sid, "spec_verdict": spec, "final_verdict": final,
                      "decided_by": item.verdict_level})

    calls = usage["calls"] - before["calls"]
    tin = usage["input"] - before["input"]
    tout = usage["output"] - before["output"]
    pin, pout = PRICES.get(model, (None, None))
    cost = round(tin * pin + tout * pout, 4) if pin else None

    n = len(items)
    rec = {
        "design": design, "run_dir": str(run_dir), "model": model,
        "reasoning_strength": reasoning_strength, "svas": n,
        "spec_verdicts": spec_counts, "final_verdicts": final_counts,
        "escalated_to_rtl": rtl_decided,
        "alignment_score": round(final_counts["ENTAILS"] / n, 4) if n else None,
        "calls": calls, "input_tokens": tin, "output_tokens": tout,
        "cost_usd": cost, "minutes": round((time.time() - t0) / 60, 1),
        "items": items,
    }
    print(f"[{design}] done: {n} SVAs | {calls} calls | ${cost} | {rec['minutes']} min",
          flush=True)
    return rec


def save(results, model, reasoning_strength):
    done = [r for r in results.values()]
    payload = {
        "purpose": "SVA alignment loop over the four designs with full spec+RTL "
                   "coverage. Property loop and evidence extraction off.",
        "model": model,
        "reasoning_strength": reasoning_strength,
        "settings_note": "PROPERTY_ALIGNMENT=False, EVIDENCE=False, SVA_ITERATIONS=2, "
                         "REASONING_PATH_NUM=3, RTL_CHECKING=True, "
                         "RTL_STRIP_ASSERTIONS=True, ITEM_WORKERS=4.",
        # `or 0`: a carried-over record from an earlier run may not carry every
        # field (a rebuilt summary has no per-design token split).
        "totals": {
            "svas": sum(r.get("svas") or 0 for r in done),
            "calls": sum(r.get("calls") or 0 for r in done),
            "input_tokens": sum(r.get("input_tokens") or 0 for r in done),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in done),
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in done), 4),
            "minutes": round(sum(r.get("minutes") or 0 for r in done), 1),
        },
        "designs": results,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[saved] {OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--reasoning-strength", default="medium",
                    choices=["low", "medium", "high"])
    ap.add_argument("--resume", action="store_true",
                    help="skip designs already present in the output file")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cost projection and exit without calling the API")
    args = ap.parse_args()

    counts = {d: sva_count(d) for d in args.designs}
    total = sum(counts.values())
    # Rough per-item planning figures (USD, minutes, API calls) for the default
    # model and settings. They only feed the projection printed below; adjust
    # them for a different model, reasoning strength or design.
    per_item_cost, per_item_min, per_item_calls = 0.25, 0.2, 6
    print("SVA loop | model=%s | reasoning=%s" % (args.model, args.reasoning_strength))
    for d in args.designs:
        print(f"  {d:12} {counts[d]:5,} SVAs   ~${counts[d]*per_item_cost:7,.0f}"
              f"   ~{counts[d]*per_item_min/60:5.1f} h")
    print(f"  {'TOTAL':12} {total:5,} SVAs   ~${total*per_item_cost:7,.0f}"
          f"   ~{total*per_item_min/60:5.1f} h   (~{total*per_item_calls:,.0f} calls)")
    if args.dry_run:
        print("\n[dry-run] no API calls made.")
        return

    # Always load what is already there. The output file is keyed by design, so
    # a run over one design must not discard the others: starting from {} and
    # saving after the first design silently destroyed a completed four-design
    # summary once. --resume additionally skips designs already present.
    results = {}
    if OUT.exists():
        try:
            results = json.loads(OUT.read_text(encoding="utf-8")).get("designs", {})
        except (json.JSONDecodeError, OSError) as exc:
            backup = OUT.with_suffix(".corrupt.json")
            OUT.replace(backup)
            print(f"[warn] could not read {OUT.name} ({exc}); moved to {backup.name}")
        if results:
            kept = [d for d in results if d not in args.designs]
            print(f"[carry] keeping {len(kept)} design(s) already in {OUT.name}: "
                  f"{', '.join(kept) if kept else '(none)'}")
            if args.resume:
                print(f"[resume] already done: {', '.join(results)}")

    restore = meter()
    try:
        for d in args.designs:
            # Carried-over designs are kept in the file, but only --resume
            # treats "already present" as "do not run again".
            if args.resume and d in results:
                print(f"[{d}] skipped (already in {OUT.name})", flush=True)
                continue
            print(f"\n=== {d}: {counts[d]:,} SVAs ===", flush=True)
            try:
                results[d] = run_design(d, args.model, args.reasoning_strength)
            except Exception as exc:
                print(f"[{d}] FAILED: {type(exc).__name__}: {exc}", flush=True)
                results[d] = {"design": d, "error": f"{type(exc).__name__}: {exc}",
                              "svas": 0, "calls": 0, "input_tokens": 0,
                              "output_tokens": 0, "cost_usd": 0, "minutes": 0}
            save(results, args.model, args.reasoning_strength)
    finally:
        restore()
        print(f"\nTOTAL metered: {usage['calls']} calls | "
              f"{usage['input']:,} in | {usage['output']:,} out", flush=True)


if __name__ == "__main__":
    main()

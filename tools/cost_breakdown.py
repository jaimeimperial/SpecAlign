"""Where the tokens and the money go, broken down by pipeline step.

The reasoning-path ablation only ran two stages, so its cost figures say
nothing about the rest of the method. This runs the WHOLE SVA pipeline -- the
same sequence sva_alignment() executes -- on a small sample, labels every model
call with the stage and the method that issued it, and reports tokens and cost
per step.

What makes a step expensive is not obvious from the code: the replies are a
verdict digit plus reasoning, a couple of hundred tokens, while the prompts
carry retrieved spec and RTL context of several thousand. So the breakdown
reports input and output separately, and input is normally the whole story.

Steps that issue calls, and what each one is:
  AlignmentChecking.summarise          one NL summary per assertion, cached on
                                       disk between runs, reasoning disabled
  *.self_consistency                   the verdict, once per reasoning path
  *.generate_feedback                  why an item failed, for the refiner
  *.refine                             rewrite the assertion
  EvidenceExtraction.execute           cite the deciding lines
SignalValidation issues no model calls and so cannot appear.

  python tools/cost_breakdown.py --design openmsp430 --sample 8

Writes analysis/cost_breakdown_<design>_<model>_n<N>.json
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import config.providers as providers
import config.runs as runs
import config.settings as setgs
import config.stages as stages_mod
import config.svaclass as sc

# Interactive opus-5.5, per token. Batch bills half of each.
IN_PRICE, OUT_PRICE = 5e-6, 25e-6

records = []
lock = threading.Lock()
_phase = {"name": "spec"}

STAGES_FILE = Path(stages_mod.__file__).resolve()


def caller():
    """Label this call "<Stage class>.<method>", read off the stack.

    One stage issues several kinds of call that cost very different amounts, and
    the usage figures cannot tell them apart. The method that called prompt() is
    the honest label, so take the nearest stages.py frame that is not the shared
    transport, plus the nearest enclosing Stage instance.
    """
    step = cls = None
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if (step is None and code.co_name not in ("prompt", "create", "caller",
                                                  "patched", "capture")
                and Path(code.co_filename).resolve() == STAGES_FILE):
            step = code.co_name
        me = frame.f_locals.get("self")
        if cls is None and isinstance(me, stages_mod.Stage):
            cls = type(me).__name__
        if step and cls:
            break
        frame = frame.f_back
    return "%s.%s" % (cls or "?", step or "?")


def hook():
    original = providers._Responses.create

    def patched(self, model, input, instructions=None, reasoning=None, **kw):
        raw_create = self._client.raw.chat.completions.create
        where, phase = caller(), _phase["name"]

        def capture(**inner):
            completion = raw_create(**inner)
            try:
                usage = completion.usage
                d = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
                finish = None
                if getattr(completion, "choices", None):
                    finish = getattr(completion.choices[0], "finish_reason", None)
                with lock:
                    records.append({"step": where, "phase": phase,
                                    "finish_reason": finish,
                                    "prompt_tokens": d.get("prompt_tokens") or 0,
                                    "completion_tokens": d.get("completion_tokens") or 0,
                                    "reasoning_tokens": (
                                        (d.get("completion_tokens_details") or {})
                                        .get("reasoning_tokens") or 0),
                                    "cached_tokens": (
                                        (d.get("prompt_tokens_details") or {})
                                        .get("cached_tokens") or 0)})
            except Exception as exc:                                # noqa: BLE001
                with lock:
                    records.append({"step": where, "phase": phase,
                                    "error": repr(exc)})
            return completion

        self._client.raw.chat.completions.create = capture
        try:
            return original(self, model, input, instructions=instructions,
                            reasoning=reasoning, **kw)
        finally:
            self._client.raw.chat.completions.create = raw_create

    providers._Responses.create = patched
    return lambda: setattr(providers._Responses, "create", original)


def settings(args):
    """The full method, as sva_alignment() runs it."""
    return setgs.RunConfig(
        PROVIDER=args.provider, MODEL=args.model,
        REASONING_STRENGTH=args.reasoning_strength, REASONING_MIN_EFFORT="low",
        REASONING_PATH_NUM=args.paths,
        SVA_ALIGNMENT=True, SVA_ITERATIONS=args.sva_iterations,
        PROPERTY_ALIGNMENT=False, PROPERTY_BANK_ALIGNMENT=False,
        RTL_CHECKING=True, RTL_REFINEMENT=True, RTL_ITERATIONS=args.rtl_iterations,
        EVIDENCE=True, SIGNAL_VALIDATION=True,
        RTL_STRIP_ASSERTIONS=True, RAG_TOP_K=6, RTL_TOP_K=15,
        ITEM_WORKERS=args.item_workers, USAGE_STATS=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="openmsp430")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--reasoning-strength", default="medium")
    ap.add_argument("--paths", type=int, default=3)
    ap.add_argument("--sva-iterations", type=int, default=3)
    ap.add_argument("--rtl-iterations", type=int, default=3)
    ap.add_argument("--item-workers", type=int, default=8)
    ap.add_argument("--no-summary-cache", action="store_true",
                    help="measure summarisation too, instead of reusing the "
                         "on-disk summaries a previous run left behind")
    args = ap.parse_args()

    sva_file = sorted((ROOT / "designs" / args.design / "sva").glob("*.txt"))[0]
    lines = [l.strip() for l in open(sva_file, encoding="utf-8") if l.strip()]
    idx = sorted(random.Random(args.seed).sample(range(len(lines)),
                                                 min(args.sample, len(lines))))
    items = [(i, lines[i]) for i in idx]

    print("[INFO] %s: %d assertions, full pipeline, k=%d, %s"
          % (args.design, len(items), args.paths, args.model))
    print("[INFO] spec check + spec refine + RTL check + RTL refine + evidence")

    manager = runs.RunManager()
    manager.create_run(args.design, settings=settings(args), run_tag="CostBreakdown")
    state = manager.run_state
    state.svas = {src: sc.SVA(id=src, text=text, original_text=text)
                  for src, text in items}

    if args.no_summary_cache:
        # Summarisation is cached on disk, so a repeat run shows it as free.
        # Neutralise the cache to price the step itself.
        stages_mod.AlignmentChecking.load_summary_cache = lambda self, state: {}
        stages_mod.AlignmentChecking.save_summary_cache = lambda self, state, c: None

    restore = hook()
    t0 = time.time()
    try:
        # The sequence sva_alignment() runs, on the sampled items.
        for _ in range(args.sva_iterations):
            manager.sva_stages[0].run(state)
            if manager.sva_stages[0].score == 1.00:
                break
            _phase["name"] = "spec_refine"
            manager.sva_stages[1].run(state)
            _phase["name"] = "spec"
        if manager.sva_stages[0].score != 1.00:
            manager.sva_stages[0].run(state)
        _phase["name"] = "rtl"
        manager.rtl_alignment("sva")
        _phase["name"] = "evidence"
        manager.sva_stages[2].run(state)
    finally:
        restore()
    elapsed = time.time() - t0

    good = [r for r in records if "error" not in r]
    bad = [r for r in records if "error" in r]
    print("\ncalls: %d  (usage unreadable: %d)  elapsed %.0fs" % (len(good), len(bad), elapsed))
    if not good:
        return 1

    agg = {}
    for r in good:
        a = agg.setdefault(r["step"], {"calls": 0, "in": 0, "out": 0,
                                       "reason": 0, "trunc": 0})
        a["calls"] += 1
        a["in"] += r["prompt_tokens"]
        a["out"] += r["completion_tokens"]
        a["reason"] += r["reasoning_tokens"]
        a["trunc"] += 1 if r["finish_reason"] == "length" else 0

    def cost(a):
        return a["in"] * IN_PRICE + a["out"] * OUT_PRICE

    total = sum(cost(a) for a in agg.values())
    tin = sum(a["in"] for a in agg.values())
    tout = sum(a["out"] for a in agg.values())
    n = len(items)

    print("\n%-38s %5s %8s %9s %9s %8s %7s"
          % ("step", "calls", "in/call", "out/call", "tokens", "cost", "share"))
    print("-" * 92)
    for name, a in sorted(agg.items(), key=lambda kv: -cost(kv[1])):
        print("%-38s %5d %8d %9d %9d %8.4f %6.1f%%"
              % (name, a["calls"], a["in"] / a["calls"], a["out"] / a["calls"],
                 a["in"] + a["out"], cost(a), 100 * cost(a) / total))
    print("-" * 92)
    print("%-38s %5d %8s %9s %9d %8.4f" % ("TOTAL", len(good), "", "", tin + tout, total))
    print("\nper assertion: %d calls, %d tokens, $%.4f interactive "
          "($%.4f batch)" % (len(good) / n, (tin + tout) / n, total / n, total / n / 2))
    print("input is %.1f%% of total cost  (%d in / %d out tokens)"
          % (100 * tin * IN_PRICE / total, tin, tout))
    trunc = sum(a["trunc"] for a in agg.values())
    print("truncated replies (finish_reason=length): %d" % trunc)

    by_phase = {}
    for r in good:
        p = by_phase.setdefault(r["phase"], {"calls": 0, "in": 0, "out": 0})
        p["calls"] += 1
        p["in"] += r["prompt_tokens"]
        p["out"] += r["completion_tokens"]
    print("\nby pipeline phase")
    for name, p in sorted(by_phase.items(), key=lambda kv: -cost(kv[1])):
        print("  %-14s %5d calls  %8d tokens  $%7.4f  %5.1f%%"
              % (name, p["calls"], p["in"] + p["out"], cost(p),
                 100 * cost(p) / total))

    out = ROOT / "analysis" / ("cost_breakdown_%s_%s_n%d.json" % (
        args.design, args.model.split("/")[-1].replace(":", "-"), n))
    out.write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "design": args.design,
         "model": args.model, "strength": args.reasoning_strength,
         "paths": args.paths, "items": n, "item_lines": [i for i, _ in items],
         "summary_cache_disabled": args.no_summary_cache,
         "prices": {"input": IN_PRICE, "output": OUT_PRICE},
         "by_step": {k: {**v, "cost_usd": round(cost(v), 6)} for k, v in agg.items()},
         "by_phase": {k: {**v, "cost_usd": round(cost(v), 6)} for k, v in by_phase.items()},
         "total_cost_usd": round(total, 6), "calls": len(good),
         "records": good}, indent=2), encoding="utf-8")
    print("\nwrote %s" % out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

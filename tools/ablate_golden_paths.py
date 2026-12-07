"""Reasoning-path ablation on the golden set, where the right answer is known.

tools/ablate_paths.py varies REASONING_PATH_NUM over unlabelled, LLM-generated
assertions. That measures how often the different k agree with each other --
but agreement is not accuracy. Those assertions have no ground truth, so
"k=1 matches k=5" could equally mean all three are wrong on the same items.

The golden set does have ground truth. Every assertion in it is a real,
human-written OpenTitan `ASSERT that holds of the shipped RTL, so the correct
verdict is ENTAILS for all of them. That makes the scoreboard unambiguous:

  ENTAILS      correct
  CONTRADICTS  a false alarm, the expensive error -- it tells an engineer a
               sound assertion is broken
  UNKNOWN      an abstention, cheap but useless

Scored exactly as tools/compare_models_stripped.py scores it, so these arms are
comparable to its output: only assertions the spec pass
escalated to the RTL pass count, and the unscorable ones (deciding evidence
removed by RTL_STRIP_ASSERTIONS, genvar indices, malformed text) are excluded
per tools/golden_exclusions.py rather than charged against the method.

Everything except k is held at what rerun_golden_stripped.py already recorded
for the golden baseline -- same model, strength, retrieval, iterations -- so k
is the only moving part. k=3 reproduces that baseline rather than replacing it.

  python tools/ablate_golden_paths.py --paths 1,3,5 --model moonshotai/kimi-k2.6

Writes analysis/ablation_golden_paths_<model>_k<...>.json after every
(k, design), so a stop at any point leaves every finished arm intact and the
next invocation resumes from there.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import rerun_golden_stripped as golden
from golden_exclusions import all_exclusions
# Reuse the scoring rather than restate it: a second copy of this arithmetic
# would be free to drift from the numbers these arms are compared against.
from compare_models_stripped import VERDICTS, rtl_items

# Substrings that mean more money will not help, so the sweep should stop
# instead of failing the remaining arms one at a time. Specific enough that
# ordinary run output cannot trip them -- a bare "402" matches an assertion's
# own line number, which is how a completed openMSP430 run came to be reported
# as a credit stop.
CREDIT_MARKERS = ("key limit exceeded", "insufficient credit", "quota exceeded",
                  '"code":402', "status 402", "402 from http",
                  "payment required", "exceeds your available balance",
                  "would exceed your available credits")


def out_path(model, paths=None):
    """One file per model, holding every k arm.

    Deliberately NOT keyed by the k list. Keying it that way makes `--paths 1`
    and `--paths 1,3,5` write to different files, so a sweep cannot resume from
    an arm already paid for -- which is the one thing the per-arm writes exist
    to make possible. The arms live in a dict inside the file instead.
    """
    slug = model.replace("/", "_").replace(":", "-") if model else "default"
    return ROOT / "analysis" / ("ablation_golden_paths_%s.json" % slug)


def score(block, excluded_names):
    """Accuracy of one (k, design) arm against the known answer, ENTAILS."""
    judged = rtl_items(block)
    scored = [i for i in judged if i["assertion"] not in excluded_names]
    counts = {v: sum(1 for i in scored if i["final_verdict"] == v) for v in VERDICTS}
    n = len(scored)
    return {
        "escalated_to_rtl": block["escalated_to_rtl"],
        "escalated_scored": n,
        "unscorable_judged": sorted(i["assertion"] for i in judged
                                    if i["assertion"] in excluded_names),
        "rtl_verdicts": block["rtl_verdicts"],
        "rtl_verdicts_scored": counts,
        # The headline: how often the method confirms an assertion that is in
        # fact true of the RTL.
        "entails_rate_scored": round(counts["ENTAILS"] / n, 4) if n else None,
        # The error that costs an engineer time.
        "false_alarm_rate_scored": round(counts["CONTRADICTS"] / n, 4) if n else None,
        "wrong_names": sorted(i["assertion"] for i in scored
                              if i["final_verdict"] == "CONTRADICTS"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="1,3,5",
                    help="REASONING_PATH_NUM values to sweep")
    ap.add_argument("--designs", default=None,
                    help="comma-separated subset; default all four")
    ap.add_argument("--model", default="moonshotai/kimi-k2.6")
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--reasoning-strength", default="medium")
    ap.add_argument("--item-workers", type=int, default=None)
    ap.add_argument("--batch", action="store_true")
    args = ap.parse_args()

    paths = [int(p) for p in args.paths.split(",") if p.strip()]
    designs = ([d.strip() for d in args.designs.split(",")] if args.designs
               else list(golden.DESIGNS))
    path = out_path(args.model, paths)

    report = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": ("Reasoning-path ablation on the golden set, where every "
                    "assertion is true of the RTL so ENTAILS is the correct "
                    "verdict and accuracy -- not just agreement -- is "
                    "measurable."),
        "ground_truth": "every golden assertion ENTAILS the RTL",
        "metric": ("entails_rate_scored = ENTAILS / escalated_scored, over "
                   "golden assertions the spec pass escalated to the RTL pass, "
                   "excluding the unscorable ones. Same metric as "
                   "analysis/model_comparison_stripped.json."),
        "held_equal": ("rerun_golden_stripped.settings(): model, "
                       "REASONING_STRENGTH, SVA_ITERATIONS=2, RAG_TOP_K=6, "
                       "RTL_TOP_K=15, RTL_STRIP_ASSERTIONS=True, "
                       "RTL_REFINEMENT off, SIGNAL_VALIDATION off. Only "
                       "REASONING_PATH_NUM varies."),
        "model": args.model, "provider": args.provider,
        "reasoning_strength": args.reasoning_strength,
        "paths": paths, "designs": designs, "arms": {},
    }
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        report["arms"] = previous.get("arms", {})
        print("[INFO] resuming; already done: %s"
              % {k: sorted(v) for k, v in
                 ((k, [d for d in v if "error" not in v[d]])
                  for k, v in report["arms"].items())})

    exclusions = all_exclusions(designs)
    report["unscorable"] = {d: {n: {"kind": k, "reason": r}
                                for n, (k, r) in items.items()}
                            for d, items in exclusions.items() if items}
    n_unscorable = sum(len(v) for v in exclusions.values())

    cfg = golden.settings(args.provider, args.reasoning_strength, args.model,
                          args.batch, args.item_workers)
    price_in, price_out = golden.pricing(cfg.model_id(), args.provider)
    print("[INFO] model=%s k=%s designs=%s" % (cfg.model_id(), paths, designs))
    print("[INFO] %d golden assertion(s) unscorable and excluded" % n_unscorable)
    print("[INFO] -> %s" % path.name)

    restore = golden.meter(args.provider)
    stopped = None
    try:
        for k in paths:
            arm = report["arms"].setdefault(str(k), {})
            for design in designs:
                if design in arm and "error" not in arm[design]:
                    print("[SKIP] k=%d %s already done" % (k, design))
                    continue
                print("\n%s\nGOLDEN k=%d: %s\n%s" % ("=" * 76, k, design, "=" * 76),
                      flush=True)
                try:
                    block = golden.run_design(
                        design, args.provider, price_in, price_out,
                        args.reasoning_strength, args.model, args.batch,
                        args.item_workers, k)
                except Exception as exc:                            # noqa: BLE001
                    msg = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                    arm[design] = {"error": msg}
                    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    if any(m in msg.lower() for m in CREDIT_MARKERS):
                        stopped = msg
                        break
                    continue
                entry = dict(block)
                entry["scored"] = score(block, exclusions.get(design, {}))
                arm[design] = entry
                path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                s = entry["scored"]
                print("[k=%d %s] scored %d/%d  ENTAILS %d (%.1f%%)  "
                      "CONTRADICTS %d  UNKNOWN %d | %d calls, %.1f min, $%s"
                      % (k, design, s["escalated_scored"], block["golden"],
                         s["rtl_verdicts_scored"]["ENTAILS"],
                         100 * (s["entails_rate_scored"] or 0),
                         s["rtl_verdicts_scored"]["CONTRADICTS"],
                         s["rtl_verdicts_scored"]["UNKNOWN"],
                         block["calls"], block["minutes"] or 0,
                         block["cost_usd"]), flush=True)
            if stopped:
                break
    finally:
        restore()

    # Per-k totals, pooled over designs.
    for k, arm in report["arms"].items():
        good = [e for e in arm.values() if "error" not in e]
        if not good:
            continue
        tot = {v: sum(e["scored"]["rtl_verdicts_scored"][v] for e in good)
               for v in VERDICTS}
        n = sum(e["scored"]["escalated_scored"] for e in good)
        report.setdefault("totals", {})[k] = {
            "designs": len(good), "golden": sum(e["golden"] for e in good),
            "escalated_scored": n, "verdicts_scored": tot,
            "entails_rate_scored": round(tot["ENTAILS"] / n, 4) if n else None,
            "false_alarm_rate_scored": round(tot["CONTRADICTS"] / n, 4) if n else None,
            "calls": sum(e["calls"] for e in good),
            "cost_usd": round(sum(e["cost_usd"] or 0 for e in good), 4),
            "minutes": round(sum(e["minutes"] or 0 for e in good), 1),
        }
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print("%-4s %8s %9s %8s %8s %8s %9s %8s"
          % ("k", "designs", "scored", "ENTAILS", "CONTRA", "UNKNOWN", "accuracy", "cost"))
    for k in sorted(report.get("totals", {}), key=int):
        t = report["totals"][k]
        v = t["verdicts_scored"]
        print("%-4s %8d %9d %8d %8d %8d %8.1f%% %8.2f"
              % (k, t["designs"], t["escalated_scored"], v["ENTAILS"],
                 v["CONTRADICTS"], v["UNKNOWN"],
                 100 * (t["entails_rate_scored"] or 0), t["cost_usd"]))
    print("\naccuracy = ENTAILS / scored; every golden assertion is true of the "
          "RTL, so\nENTAILS is correct, CONTRADICTS is a false alarm and UNKNOWN "
          "is an abstention.")
    if stopped:
        print("\n[STOPPED] out of credit; finished arms are saved. Re-run to resume.")
        print("  %s" % stopped[:200])
    print("\n-> %s" % path.relative_to(ROOT))
    return 3 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())

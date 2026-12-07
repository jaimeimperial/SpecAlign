"""Compare models on identical stripped-RTL inputs. No API calls.

Pairs the kimi-k2.6 and claude-opus-5 re-runs, both with RTL_STRIP_ASSERTIONS=True
and otherwise identical settings, so the only variable is the model.

This is a model comparison, not a leak measurement: there is no leaked Opus 5
condition. The leak result lives in analysis/leak_study_summary.json.

Inputs:
  analysis/golden_assertions_stripped.json                  kimi golden
  analysis/golden_assertions_stripped_claude-opus-5.json    opus golden
  analysis/mutation_testing_stripped.json                   kimi mutation (stripped)
  analysis/mutation_testing_stripped_claude-opus-5.json     opus mutation (stripped)

Only designs that BOTH models completed are compared; kimi's aes and sysrst_ctrl
golden runs failed on OpenRouter credit exhaustion, so they are reported as
opus-only rather than silently dropped or compared against nothing.

Golden assertions that cannot be scored on verdict correctness -- the deciding
signal was removed with the verification code, a genvar index is meaningless out
of its loop, or the assertion text is malformed -- are listed and reported
separately, the same way EQUIVALENT is handled on the mutation side. See
tools/golden_exclusions.py for the list and the reason attached to each.

Writes analysis/model_comparison_stripped.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from golden_exclusions import all_exclusions

DESIGNS = ["opentitan_i2c", "spi_device", "aes", "sysrst_ctrl"]
CATEGORIES = ["polarity_inversion", "temporal_shift", "vacuity", "wrong_signal"]
VERDICTS = ("ENTAILS", "CONTRADICTS", "UNKNOWN")
MODELS = {"kimi-k2.6": "", "claude-opus-5": "_claude-opus-5"}

# Mutation whose mutant is still true of the RTL, so CONTRADICTS is the wrong
# target. Kept out of the headline catch rates for both models.
EQUIVALENT = {("spi_device", "SramReadOnly_A", "temporal_shift")}


def load(name):
    path = ROOT / "analysis" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def rtl_items(block):
    """Per-item RTL-pass verdicts, validated against the block's own counts.

    Exclusions are applied per assertion, so the per-item list has to describe
    exactly the population the aggregate counts describe. If it ever stops doing
    so, subtracting an excluded item from the aggregate would be subtracting from
    a different set -- fail loudly rather than report a quietly wrong rate.
    """
    items = [i for i in block["items"] if i["decided_by"] == "rtl"]
    derived = {v: sum(1 for i in items if i["final_verdict"] == v) for v in VERDICTS}
    assert derived == {v: block["rtl_verdicts"][v] for v in VERDICTS}, (
        f"per-item verdicts {derived} do not reproduce rtl_verdicts "
        f"{block['rtl_verdicts']}; per-assertion exclusion is not valid here")
    return items


def golden_section():
    reports = {m: load(f"golden_assertions_stripped{sfx}.json") for m, sfx in MODELS.items()}
    out = {"per_design": {}, "totals": {}, "missing": {}}
    for model, report in reports.items():
        if report is None:
            out["missing"][model] = "results file not found"
    totals = {m: {"golden": 0, "escalated": 0, "escalated_scored": 0, "calls": 0,
                  "cost": 0.0, "minutes": 0.0, **{v: 0 for v in VERDICTS},
                  **{f"scored_{v}": 0 for v in VERDICTS}} for m in MODELS}
    exclusions = all_exclusions(DESIGNS)
    out["unscorable"] = {d: {n: {"kind": k, "reason": r} for n, (k, r) in items.items()}
                         for d, items in exclusions.items() if items}
    both = []
    for design in DESIGNS:
        entry = {}
        excluded_names = exclusions.get(design, {})
        for model, report in reports.items():
            block = ((report or {}).get("designs", {}).get(design) or {}).get("stripped")
            if not block:
                entry[model] = {"error": ((report or {}).get("designs", {}).get(design) or {})
                                .get("error", "not run")[:120]}
                continue
            audit = block.get("rtl_context_audit", {})
            judged = rtl_items(block)
            scored = [i for i in judged if i["assertion"] not in excluded_names]
            scored_verdicts = {v: sum(1 for i in scored if i["final_verdict"] == v)
                               for v in VERDICTS}
            entry[model] = {
                "golden": block["golden"],
                "escalated_to_rtl": block["escalated_to_rtl"],
                "rtl_verdicts": block["rtl_verdicts"],
                "rtl_entails_rate": (round(block["rtl_verdicts"]["ENTAILS"] / block["escalated_to_rtl"], 4)
                                     if block["escalated_to_rtl"] else None),
                "unscorable_judged": sorted(i["assertion"] for i in judged
                                            if i["assertion"] in excluded_names),
                "escalated_scored": len(scored),
                "rtl_verdicts_scored": scored_verdicts,
                "rtl_entails_rate_scored": (round(scored_verdicts["ENTAILS"] / len(scored), 4)
                                            if scored else None),
                "calls": block["calls"], "cost_usd": block["cost_usd"],
                "minutes": block["minutes"],
                "output_tokens": block.get("output_tokens"),
                "context_live_assertions": audit.get("live_assertions"),
                "context_golden_name": audit.get("golden_name"),
            }
            t = totals[model]
            t["golden"] += block["golden"]
            t["escalated"] += block["escalated_to_rtl"]
            t["calls"] += block["calls"]
            t["cost"] += block["cost_usd"] or 0
            t["minutes"] += block["minutes"] or 0
            t["escalated_scored"] += len(scored)
            for v in VERDICTS:
                t[v] += block["rtl_verdicts"][v]
                t[f"scored_{v}"] += scored_verdicts[v]
        if all("error" not in entry[m] for m in MODELS):
            both.append(design)
        out["per_design"][design] = entry
    out["totals"] = totals
    out["designs_both_models_completed"] = both
    return out


def mutation_section():
    reports = {m: load(f"mutation_testing_stripped{sfx}.json") for m, sfx in MODELS.items()}
    rows = {}
    missing = {}
    for model, report in reports.items():
        if report is None:
            missing[model] = "results file not found"
            continue
        designs = report.get("conditions", {}).get("stripped", {}).get("designs", {})
        for design, entry in designs.items():
            for i, m in enumerate(entry.get("mutants", [])):
                key = (design, i)
                rows.setdefault(key, {"design": design, "assertion": m["assertion"],
                                      "category": m["error_category"],
                                      "mutant": m["mutant"], "v3_verdict": m.get("v3_verdict")})
                # Mutants are paired by position. Both runs build the list from the
                # same loader, but if that ever changed, pairing would compare
                # verdicts for different mutants -- fail loudly instead.
                assert rows[key]["mutant"] == m["mutant"], (
                    f"{design}#{i}: mutant text differs between models; pairing by "
                    f"position is invalid")
                rows[key][model] = m["verdict"]
                rows[key]["equivalent"] = (design, m["assertion"], m["error_category"]) in EQUIVALENT

    paired = [r for r in rows.values() if all(m in r for m in MODELS)]
    genuine = [r for r in paired if not r["equivalent"]]

    def table(items):
        by_cat = {c: {m: {v: 0 for v in VERDICTS} for m in MODELS} for c in CATEGORIES}
        for r in items:
            for m in MODELS:
                by_cat[r["category"]][m][r[m]] += 1
        total = {m: {v: sum(by_cat[c][m][v] for c in CATEGORIES) for v in VERDICTS} for m in MODELS}
        return {"n": len(items), "by_category": by_cat, "total": total}

    disagreements = [r for r in paired if len({r[m] for m in MODELS}) > 1]
    return {
        "missing": missing,
        "mutants_compared": len(paired),
        "all_mutants": table(paired),
        "excluding_equivalent_mutants": table(genuine),
        "agreements": len(paired) - len(disagreements),
        "disagreements": [{k: r[k] for k in ("design", "assertion", "category", "equivalent",
                                             "v3_verdict", *MODELS)} for r in disagreements],
        "false_entails": {m: [f"{r['design']}/{r['assertion']} ({r['category']})"
                              for r in genuine if r[m] == "ENTAILS"] for m in MODELS},
    }


def main():
    summary = {
        "purpose": ("kimi-k2.6 vs claude-opus-5 on identical stripped-RTL inputs and "
                    "identical settings. Model comparison only; the assertion-leak "
                    "result is in leak_study_summary.json."),
        "golden": golden_section(),
        "mutation": mutation_section(),
    }
    out = ROOT / "analysis" / "model_comparison_stripped.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    g = summary["golden"]
    print("GOLDEN (stripped RTL): RTL-pass verdicts per model")
    print(f"{'design':14s} {'model':16s} {'escalated':>10s} {'ENT':>4s} {'CON':>4s} {'UNK':>4s} "
          f"{'ENT rate':>9s} {'calls':>6s} {'out tok':>9s} {'cost':>8s} {'min':>6s}")
    for design in DESIGNS:
        for model in MODELS:
            e = g["per_design"][design][model]
            if "error" in e:
                print(f"{design:14s} {model:16s} {e['error'][:60]}")
                continue
            v = e["rtl_verdicts"]
            print(f"{design:14s} {model:16s} {e['escalated_to_rtl']:>4d}/{e['golden']:<5d} "
                  f"{v['ENTAILS']:>4d} {v['CONTRADICTS']:>4d} {v['UNKNOWN']:>4d} "
                  f"{(e['rtl_entails_rate'] or 0):>9.0%} {e['calls']:>6d} "
                  f"{(e['output_tokens'] or 0):>9d} ${e['cost_usd'] or 0:>7.2f} {e['minutes']:>6.1f}")
    print(f"  designs both models completed: {g['designs_both_models_completed']}")
    for model, t in g["totals"].items():
        if t["golden"]:
            print(f"  TOTAL {model:16s} {t['escalated']}/{t['golden']} escalated, "
                  f"ENT {t['ENTAILS']} CON {t['CONTRADICTS']} UNK {t['UNKNOWN']}, "
                  f"{t['calls']} calls, ${t['cost']:.2f}, {t['minutes']:.0f} min")

    n_unscorable = sum(len(items) for items in g["unscorable"].values())
    if n_unscorable:
        print(f"\n  {n_unscorable} golden assertions are not scorable on verdict "
              f"correctness and are excluded below:")
        for design, items in g["unscorable"].items():
            for name, info in sorted(items.items()):
                print(f"    {design:14s} {name:44s} [{info['kind']}]")
        for model, t in g["totals"].items():
            if t["escalated_scored"]:
                rate = t["scored_ENTAILS"] / t["escalated_scored"]
                print(f"  SCORED {model:16s} {t['escalated_scored']} judged, "
                      f"ENT {t['scored_ENTAILS']} CON {t['scored_CONTRADICTS']} "
                      f"UNK {t['scored_UNKNOWN']}, ENT rate {rate:.0%}")

    m = summary["mutation"]
    print(f"\nMUTATION (stripped RTL): {m['mutants_compared']} mutants compared")
    if m["missing"]:
        print("  missing:", m["missing"])
    for label in ("all_mutants", "excluding_equivalent_mutants"):
        t = m[label]
        print(f"  {label} (n={t['n']})")
        for c in CATEGORIES + ["TOTAL"]:
            cells = []
            for model in MODELS:
                row = t["total"][model] if c == "TOTAL" else t["by_category"][c][model]
                cells.append(f"{model} C/E/U {row['CONTRADICTS']}/{row['ENTAILS']}/{row['UNKNOWN']}")
            print(f"    {c:20s} " + "   ".join(cells))
    print(f"  models agree on {m['agreements']}/{m['mutants_compared']} mutants")
    for r in m["disagreements"]:
        eq = "  [equivalent mutant]" if r["equivalent"] else ""
        verdicts = "  ".join(f"{k}={r[k]}" for k in MODELS)
        print(f"    {r['design']:14s} {r['assertion']:32s} {r['category']:20s} {verdicts}{eq}")
    for model, items in m["false_entails"].items():
        print(f"  false ENTAILS ({model}): {items or 'none'}")
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Summarise the RTL assertion-leak study from the saved re-run artifacts. No API calls.

Inputs (written by the re-run scripts):
  analysis/golden_assertions_stripped.json   tools/rerun_golden_stripped.py
  analysis/mutation_testing_stripped.json    tools/rerun_mutation_stripped.py

Everything is recomputed from the per-run results.csv files rather than trusted
from the running scripts' own summaries. In particular the golden context audit
is redone here: the golden re-run process loaded an earlier audit that counted
`ASSERT text inside comments as a surviving assertion.

Produces analysis/leak_study_summary.json with:
  golden   - per design, RTL-pass verdicts for the original (assertions leaked)
             run and the stripped re-run, plus an audit of what the stripped
             run's RTL context actually contained
  mutation - stripped vs the same-code leaked control: verdicts per category,
             with and without known equivalent mutants; every verdict flip; and
             how often the model's reasoning reproduced the ORIGINAL (unmutated)
             assertion, which it can only read from leaked RTL

Usage:  python tools/summarize_leak_study.py
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config.providers as providers

csv.field_size_limit(10 ** 9)

DESIGNS = ["opentitan_i2c", "spi_device", "aes", "sysrst_ctrl"]
CATEGORIES = ["polarity_inversion", "temporal_shift", "vacuity", "wrong_signal"]
MACRO = re.compile(r"`(?:ASSERT|ASSUME|COVER)\w*\s*\(")
NAME = re.compile(r"`ASSERT\w*\(\s*(\w+)")

# Mutants whose mutation does not make the assertion false of the RTL. Scoring
# them as "should be CONTRADICTS" rewards the wrong answer, so they are reported
# separately and excluded from the headline numbers.
EQUIVALENT_MUTANTS = {
    ("spi_device", "SramReadOnly_A", "temporal_shift"): (
        "sram_l2m_o.we is tied to 1'b0 in spid_readsram, so `req |-> !we` and "
        "`req |=> !we` are both true of the RTL. The mutant is equivalent to the "
        "original; ENTAILS is the correct verdict."),
}


def norm(s):
    return re.sub(r"\s+", "", s or "")


def strip_annotation(s):
    return re.sub(r"\s*//.*$", "", s or "")


def assertion_body(s):
    s = strip_annotation(s)
    m = re.match(r"\s*`ASSERT\w*\(\s*\w+\s*,\s*", s)
    return s[m.end():] if m else s


def fuzzy(s):
    return re.compile(r"\s*".join(re.escape(ch) for ch in norm(s)))


def rtl_rows(run_dir):
    path = ROOT / run_dir / "SVA_RTL_Alignment_Checking_0" / "results.csv"
    if not path.exists():
        return {}
    return {int(r["item_id"]): r for r in csv.DictReader(open(path, encoding="utf-8", errors="replace"))}


def golden_lines(design):
    sva_file = next((ROOT / "designs" / design / "sva").glob("*.txt"))
    return [l.strip() for l in open(sva_file, encoding="utf-8") if l.strip()]


# --------------------------------------------------------------------------- #
def summarise_golden():
    path = ROOT / "analysis" / "golden_assertions_stripped.json"
    if not path.exists():
        return {"error": f"{path.name} not found"}
    report = json.loads(path.read_text(encoding="utf-8"))
    out, totals = {}, defaultdict(int)

    for design in DESIGNS:
        entry = report["designs"].get(design, {})
        stripped = entry.get("stripped")
        leaked = entry.get("leaked_original")
        if not stripped:
            out[design] = {"error": entry.get("error", "not run")}
            continue

        gold = golden_lines(design)
        names = {m.group(1) for m in (NAME.search(g) for g in gold) if m}
        bodies = [norm(strip_annotation(g)) for g in gold]

        audit = {"rows": 0, "live_assertions": 0, "golden_name": 0,
                 "golden_body": 0, "commented_assertion_macros": 0}
        for row in rtl_rows(stripped["run_dir"]).values():
            ctx = row.get("retrieved_context") or ""
            flat = norm(ctx)
            live = providers.count_assertions(ctx)
            audit["rows"] += 1
            audit["live_assertions"] += bool(live)
            audit["golden_name"] += any(re.search(r"\b" + re.escape(n) + r"\b", ctx) for n in names)
            audit["golden_body"] += any(b and b in flat for b in bodies)
            audit["commented_assertion_macros"] += bool(MACRO.search(ctx)) and not live

        def rate(block):
            esc = block["escalated_to_rtl"]
            return round(block["rtl_verdicts"]["ENTAILS"] / esc, 4) if esc else None

        unknown_after = [i["assertion"] for i in stripped["items"]
                         if i["decided_by"] == "rtl" and i["final_verdict"] == "UNKNOWN"]
        contradicts_after = [i["assertion"] for i in stripped["items"]
                             if i["decided_by"] == "rtl" and i["final_verdict"] == "CONTRADICTS"]

        out[design] = {
            "golden": stripped["golden"],
            "leaked_original": {"escalated_to_rtl": leaked["escalated_to_rtl"],
                                "rtl_verdicts": leaked["rtl_verdicts"],
                                "rtl_entails_rate": rate(leaked)},
            "stripped": {"escalated_to_rtl": stripped["escalated_to_rtl"],
                         "rtl_verdicts": stripped["rtl_verdicts"],
                         "rtl_entails_rate": rate(stripped),
                         "rtl_unknown": unknown_after,
                         "rtl_contradicts_on_true_assertions": contradicts_after,
                         "calls": stripped["calls"], "cost_usd": stripped["cost_usd"],
                         "minutes": stripped["minutes"]},
            "stripped_context_audit": audit,
        }
        for tag, block in (("leaked", leaked), ("stripped", stripped)):
            totals[f"{tag}_escalated"] += block["escalated_to_rtl"]
            for v, n in block["rtl_verdicts"].items():
                totals[f"{tag}_{v}"] += n
        totals["golden"] += stripped["golden"]
        totals["cost_usd"] += stripped["cost_usd"] or 0

    out["TOTAL"] = dict(totals)
    return out


# --------------------------------------------------------------------------- #
def summarise_mutation():
    path = ROOT / "analysis" / "mutation_testing_stripped.json"
    if not path.exists():
        return {"error": f"{path.name} not found"}
    report = json.loads(path.read_text(encoding="utf-8"))
    conditions = report.get("conditions", {})
    S = conditions.get("stripped", {}).get("designs", {})
    L = conditions.get("leaked", {}).get("designs", {})

    paired, errors = [], {}
    for design in DESIGNS:
        s, l = S.get(design, {}), L.get(design, {})
        if "mutants" not in s or "mutants" not in l:
            errors[design] = s.get("error") or l.get("error") or "incomplete"
            continue
        s_rows, l_rows = rtl_rows(s["run_dir"]), rtl_rows(l["run_dir"])
        for i, (ms, ml) in enumerate(zip(s["mutants"], l["mutants"])):
            assert ms["mutant"] == ml["mutant"], f"{design}#{i}: mutant sets differ between conditions"
            orig_body = assertion_body(ms["original"])
            distinct = norm(orig_body) != norm(assertion_body(ms["mutant"])) and len(norm(orig_body)) >= 8
            pattern = fuzzy(orig_body) if distinct else None

            def quoted(rows):
                text = (rows.get(i) or {}).get("reasoning") or ""
                return bool(pattern and pattern.search(text))

            key = (design, ms["assertion"], ms["error_category"])
            paired.append({
                "design": design,
                "assertion": ms["assertion"],
                "category": ms["error_category"],
                "equivalent_mutant": key in EQUIVALENT_MUTANTS,
                "v3_verdict": ms.get("v3_verdict"),
                "stripped": ms["verdict"],
                "leaked": ml["verdict"],
                "original_in_context": {"stripped": ms["original_in_rtl_context"],
                                        "leaked": ml["original_in_rtl_context"]},
                "original_in_reasoning": {"stripped": quoted(s_rows), "leaked": quoted(l_rows)},
            })

    def table(rows):
        by_cat = {c: {cond: {"CONTRADICTS": 0, "ENTAILS": 0, "UNKNOWN": 0}
                      for cond in ("stripped", "leaked")} for c in CATEGORIES}
        for r in rows:
            for cond in ("stripped", "leaked"):
                by_cat[r["category"]][cond][r[cond]] += 1
        total = {cond: {v: sum(by_cat[c][cond][v] for c in CATEGORIES)
                        for v in ("CONTRADICTS", "ENTAILS", "UNKNOWN")}
                 for cond in ("stripped", "leaked")}
        return {"n": len(rows), "by_category": by_cat, "total": total}

    genuine = [r for r in paired if not r["equivalent_mutant"]]
    flips = [r for r in paired if r["stripped"] != r["leaked"]]
    return {
        "designs_compared": sorted({r["design"] for r in paired}),
        "incomplete": errors,
        "equivalent_mutants": {f"{d}/{a} ({c})": why for (d, a, c), why in EQUIVALENT_MUTANTS.items()},
        "all_mutants": table(paired),
        "excluding_equivalent_mutants": table(genuine),
        "verdict_flips": flips,
        "verdicts_identical": len(paired) - len(flips),
        "original_in_context": {cond: sum(r["original_in_context"][cond] for r in paired)
                                for cond in ("stripped", "leaked")},
        "original_in_reasoning": {cond: sum(r["original_in_reasoning"][cond] for r in paired)
                                  for cond in ("stripped", "leaked")},
        "mutants": paired,
        "run_cost_usd": report.get("usage", {}).get("cost_usd"),
    }


# --------------------------------------------------------------------------- #
def main():
    summary = {"golden": summarise_golden(), "mutation": summarise_mutation()}
    out = ROOT / "analysis" / "leak_study_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    g = summary["golden"]
    print("GOLDEN: RTL-pass verdicts, original run (assertions leaked) vs stripped re-run")
    print(f"{'design':14s} {'leaked ENT/CON/UNK of esc':>28s} {'stripped ENT/CON/UNK of esc':>30s} "
          f"{'live':>5s} {'gold':>5s} {'cmt':>4s}")
    for design in DESIGNS:
        e = g.get(design, {})
        if "error" in e:
            print(f"{design:14s} {e['error']}")
            continue
        lv, sv, a = e["leaked_original"], e["stripped"], e["stripped_context_audit"]
        fmt = lambda b: (f"{b['rtl_verdicts']['ENTAILS']}/{b['rtl_verdicts']['CONTRADICTS']}/"
                         f"{b['rtl_verdicts']['UNKNOWN']} of {b['escalated_to_rtl']}")
        print(f"{design:14s} {fmt(lv):>28s} {fmt(sv):>30s} "
              f"{a['live_assertions']:>5d} {a['golden_name']:>5d} {a['commented_assertion_macros']:>4d}")
    print("  (live = context rows with a live assertion; gold = rows naming any golden "
          "assertion; cmt = rows with only a commented-out macro)")

    m = summary["mutation"]
    if "error" in m:
        print("\nMUTATION:", m["error"])
    else:
        print(f"\nMUTATION: stripped vs same-code leaked control, designs {m['designs_compared']}")
        if m["incomplete"]:
            print("  incomplete:", m["incomplete"])
        for label in ("all_mutants", "excluding_equivalent_mutants"):
            t = m[label]
            print(f"  {label} (n={t['n']})")
            for c in CATEGORIES + ["TOTAL"]:
                row = t["total"] if c == "TOTAL" else t["by_category"][c]
                cell = lambda v: f"{v['CONTRADICTS']}/{v['ENTAILS']}/{v['UNKNOWN']}"
                print(f"    {c:20s} leaked C/E/U {cell(row['leaked']):>9s}   stripped C/E/U {cell(row['stripped']):>9s}")
        print(f"  identical verdicts: {m['verdicts_identical']}/{len(m['mutants'])}")
        for r in m["verdict_flips"]:
            eq = "  [equivalent mutant]" if r["equivalent_mutant"] else ""
            print(f"    flip {r['design']:14s} {r['assertion']:30s} {r['category']:20s} "
                  f"leaked {r['leaked']:11s} -> stripped {r['stripped']}{eq}")
        print(f"  original assertion in RTL context: {m['original_in_context']}")
        print(f"  original assertion reproduced in reasoning: {m['original_in_reasoning']}")
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""One row per original SVA: SpecAlign's final label next to JasperGold's result.

For every item in designs/<d>/sva/all_svas.txt:

  specalign_label  ENTAILS | CONTRADICTS | UNKNOWN
  decided_by       spec | rtl | signal_validation
  status           accepted / repaired (ENTAILS), withheld / rtl_undecided (UNKNOWN)
  jg_original      JasperGold on the original text   (baseline run)
  jg_final         JasperGold on SpecAlign's final text, from the run that
                   checked that label: refined bank (ENTAILS), contradicts,
                   withheld, or undecided

JasperGold classes: valid (proven, non-vacuous), vacuous, cex, syntax_error,
indeterminate (inconclusive, or X-valued checks FPV cannot run).

    python tools/specalign_vs_jg.py
      -> analysis/specalign_vs_jg_items.csv
      -> analysis/specalign_vs_jg_summary.json   (label x jg_final, per design)

Needs the pipeline's Python (imports config/ through tools/resume_rtl.py).
"""

import csv
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import audit_vs_jg as av                       # noqa: E402  norm, refinements, align_bank, jg_class
import resume_rtl                              # noqa: E402  read_previous

# Final CONTRADICTS items, filled in by hand for your own run. A run ends with
# only a handful of them, so they are checked from a hand-written file:
# put their final text in analysis/contradicts/<design>.txt (one SVA per line),
# run  tools/jg_metrics.py --tag contradicts --sva-file <design>=analysis/contradicts/<design>.txt
# and record here, per design, line number -> (item id, "spec" or "rtl"), e.g.
#   "APB": {1: (12, "rtl")},
CONTRADICTS = {}
CLASSES = ["valid", "vacuous", "cex", "syntax_error", "indeterminate", "not_checked", "missing"]


def load(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_line(rows, design):
    return {int(r["line"]): r for r in rows if r["design"] == design}


def main():
    refined_meta = json.load(open(ROOT / "analysis/jg_metrics.json", encoding="utf-8"))["designs"]
    jg = {tag: load(f"analysis/jg_metrics_svas{suffix}.csv") for tag, suffix in
          (("refined", ""), ("baseline", "_baseline"), ("contradicts", "_contradicts"),
           ("withheld", "_withheld"), ("undecided", "_undecided"))}

    out_rows, summary = [], OrderedDict()
    for d, meta in refined_meta.items():
        runs = ROOT / "designs" / d / "runs"
        resume = runs / meta["run"]
        inp = [l.strip() for l in open(ROOT / "designs" / d / "sva" / "all_svas.txt",
                                       encoding="utf-8") if l.strip()]
        rewrites = av.refinements(runs / av.source_run(d), rtl=False)
        rewrites.update(av.refinements(resume, rtl=True))
        final_text = {i: rewrites.get(i, o) for i, o in enumerate(inp)}

        prev = resume_rtl.read_previous(d)
        spec_final = dict(prev["passes"][0][1])
        for _, v in prev["passes"][1:]:
            spec_final.update(v)

        base = by_line(jg["baseline"], d)
        refined_by_text = {}
        for r in jg["refined"]:
            if r["design"] == d:
                refined_by_text.setdefault(av.norm(r["sva"]), r)

        # UNKNOWN / CONTRADICTS sets and where their JasperGold rows live.
        label_of, jg_row = {}, {}
        for tag, status in (("withheld", "withheld"), ("undecided", "rtl_undecided")):
            rows = by_line(jg[tag], d)
            for m in load(f"analysis/{tag}/{d}.csv"):
                i = int(m["item_id"])
                label_of[i] = ("UNKNOWN", "signal_validation" if tag == "withheld" else "rtl", status)
                jg_row[i] = rows.get(int(m["line"]))
        rows = by_line(jg["contradicts"], d)
        for line, (i, level) in CONTRADICTS.get(d, {}).items():
            label_of[i] = ("CONTRADICTS", level, "")
            jg_row[i] = rows.get(line)

        # The UNKNOWN/CONTRADICTS lists are authoritative, so those items are kept
        # out of the bank alignment: an UNKNOWN item whose final text equals an
        # accepted item's would otherwise claim that item's bank line.
        bank, _ = av.jm.read_bank(resume / "SVA_Evidence_Extraction" / "sva_bank.txt")
        entails, unmatched = av.align_bank(
            [av.norm(l) for l in bank],
            [None if i in label_of else av.norm(final_text[i]) for i in range(len(inp))])

        # ENTAILS items whose refinement returned the SVA plus prose ("Wait, ...
        # here is the replacement"): the bank splits them over several lines, so
        # they cannot be aligned. They are exactly the shortfall against the
        # run's final ENTAILS count, which is checked here.
        summary_rows = re.findall(r"^\s*\d+\s+SVA_\S+\s+.*?\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+",
                                  (resume / "iteration_summary.txt").read_text(encoding="utf-8"), re.M)
        final_entails = int(summary_rows[-1][1])
        leftover = [i for i in range(len(inp)) if i not in entails and i not in label_of]
        if len(entails) + len(leftover) == final_entails:
            for i in leftover:
                label_of[i] = ("ENTAILS", "rtl" if spec_final.get(i) != 1 else "spec",
                               "repaired_multiline")
                jg_row[i] = None
        else:
            print(f"   [warn] {d}: {len(leftover)} item(s) unmapped; ENTAILS aligned "
                  f"{len(entails)} of {final_entails}")

        cross = Counter()
        for i, orig in enumerate(inp):
            if i in entails:
                label = ("ENTAILS", "spec" if spec_final.get(i) == 1 else "rtl",
                         "repaired" if i in rewrites else "accepted")
                row = refined_by_text.get(av.norm(final_text[i]))
            elif i in label_of:
                label, row = label_of[i], jg_row[i]
            else:
                label, row = ("UNMAPPED", "", ""), None
            jg_final = av.jg_class(row) if row else (
                "not_checked" if label[2] == "repaired_multiline" else "missing")
            jg_orig = av.jg_class(base.get(i + 1))
            cross[(label[0], label[2], jg_final)] += 1
            out_rows.append({"design": d, "item_id": i, "specalign_label": label[0],
                             "decided_by": label[1], "status": label[2],
                             "rewritten": i in rewrites, "jg_original": jg_orig,
                             "jg_final": jg_final, "original_sva": orig,
                             "final_sva": final_text[i]})

        labels = Counter((r["specalign_label"], r["status"]) for r in out_rows if r["design"] == d)
        summary[d] = OrderedDict(
            (f"{lab}{'/' + st if st else ''}",
             OrderedDict([("n", n)] + [(c, cross[(lab, st, c)]) for c in CLASSES]))
            for (lab, st), n in sorted(labels.items()))
        print(f"== {d}: {len(inp)} items")
        for k, v in summary[d].items():
            print(f"   {k:28} " + "  ".join(f"{c}={v[c]}" for c in ["n"] + CLASSES if v[c]))

    with open(ROOT / "analysis/specalign_vs_jg_items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    (ROOT / "analysis/specalign_vs_jg_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("[saved] analysis/specalign_vs_jg_items.csv, analysis/specalign_vs_jg_summary.json")


if __name__ == "__main__":
    main()

"""SpecAlign's audit decisions on the original SVAs, scored against JasperGold.

For every original SVA (designs/<d>/sva/all_svas.txt, item id = line index)
this recovers what SpecAlign did with it, from the run artifacts:

  accepted   never rewritten, and in the final bank (ENTAILS as written)
  repaired   rewritten by a refinement stage, and the rewrite is in the bank
  rejected   not in the bank as written or rewritten: CONTRADICTS or
             UNKNOWN at the end, or withheld as malformed

and crosses it with JasperGold's verdict on the *original* text, from the
baseline run of tools/jg_metrics.py --baseline:

  valid         compiles, proven, antecedent reachable (or no antecedent)
  vacuous       proven only because the antecedent never occurs
  cex           counterexample
  syntax_error  rejected by JasperGold (incl. undeclared signals)
  indeterminate inconclusive proof, or X-valued checks FPV cannot run

The repaired SVAs are scored on their rewritten text, from the refined run.

    python tools/audit_vs_jg.py            # writes analysis/audit_vs_jg.json

Inputs: analysis/jg_metrics_svas.csv, analysis/jg_metrics_svas_baseline.csv,
analysis/jg_metrics.json (which refined run each design used), and the run
directories. Rewrites are recovered from the refinement logs
(`ID N - Original: ... REFINED: ...`), spec-level from the source SVALoop run
and RTL-level from the resume run, as in tools/resume_rtl.py.
"""

import csv
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import jg_metrics as jm                          # noqa: E402  (read_bank, unwrap, macros)

# Optional pins: design -> name of the run whose spec-pass results the resume
# run reused. Keep in step with SOURCE_RUNS in tools/resume_rtl.py; a design
# that is not listed uses its newest SVALoop_* run, the same rule as there.
SOURCE_RUNS = {}


def source_run(design):
    """Directory name of the spec-pass run for `design` (pinned, else newest)."""
    if design in SOURCE_RUNS:
        return SOURCE_RUNS[design]
    runs_dir = ROOT / "designs" / design / "runs"
    candidates = sorted(p.name for p in runs_dir.glob("SVALoop*")
                        if p.is_dir() and not p.name.startswith("SVALoopResume"))
    if not candidates:
        raise SystemExit(f"{design}: no SVALoop_* run in {runs_dir}")
    return candidates[-1]


OUT = ROOT / "analysis" / "audit_vs_jg.json"
REFINE_RE = re.compile(r"^ID (\d+) - Original:\n(.*?)\nREFINED:\n(.*?)\n\nRETRIEVED CONTEXT:",
                       re.S | re.M)


def norm(s):
    """Whitespace- and case-insensitive: signal validation case-repairs names.

    Markdown the model wrapped around a rewrite (``` fences, `inline code`)
    is dropped, as jg_metrics.read_bank drops it from the bank.
    """
    s = re.sub(r"```\w*", " ", s)
    s = s.strip().strip("`")
    return re.sub(r"\s+", " ", jm.unwrap_assertion(s)).strip().lower()


def align_bank(bank, finals):
    """Item ids behind the bank lines.

    EvidenceExtraction writes one line per ENTAILS item in id order, so the
    bank is a subsequence of the items' final texts. Matching in order keeps
    two items that converged on the same text from claiming each other's line.
    Returns (accepted ids, bank lines that matched no item).
    """
    ids, unmatched, j = [], 0, 0
    for line in bank:
        k = j
        while k < len(finals) and finals[k] != line:
            k += 1
        if k == len(finals):
            unmatched += 1          # e.g. a stray prose line; keep the cursor
            continue
        ids.append(k)
        j = k + 1
    return set(ids), unmatched


def refinements(run_dir, rtl):
    """{item id: last rewrite} from one run's refinement stages, in order."""
    pat = "SVA_RTL_Inconsistency_Analysis_*" if rtl else "SVA_Inconsistency_Analysis_*"
    out = {}
    for st in sorted(run_dir.glob(pat), key=lambda p: int(p.name.rsplit("_", 1)[1])):
        for f in sorted(st.glob("results_*.txt")):
            for m in REFINE_RE.finditer(f.read_text(encoding="utf-8", errors="replace")):
                out[int(m.group(1))] = m.group(3)
    return out


def jg_class(row):
    if row is None:
        return "missing"
    if row["syntax"] == "unsupported":
        return "indeterminate"
    if row["syntax"] != "ok":
        return "syntax_error"
    if row["fpv"] == "proven":
        return "vacuous" if row["vacuous"] == "True" else "valid"
    if row["fpv"] == "cex":
        return "cex"
    return "indeterminate"


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    refined_meta = json.load(open(ROOT / "analysis/jg_metrics.json", encoding="utf-8"))["designs"]
    base_rows = load_csv(ROOT / "analysis/jg_metrics_svas_baseline.csv")
    ref_rows = load_csv(ROOT / "analysis/jg_metrics_svas.csv")

    report = OrderedDict()
    for d, meta in refined_meta.items():
        runs = ROOT / "designs" / d / "runs"
        resume = runs / meta["run"]
        inp = [l.strip() for l in open(ROOT / "designs" / d / "sva" / "all_svas.txt",
                                       encoding="utf-8") if l.strip()]
        rewrites = refinements(runs / source_run(d), rtl=False)
        rewrites.update(refinements(resume, rtl=True))

        bank, _ = jm.read_bank(resume / "SVA_Evidence_Extraction" / "sva_bank.txt")
        finals = [norm(rewrites.get(i, orig)) for i, orig in enumerate(inp)]
        entails, unmatched = align_bank([norm(l) for l in bank], finals)

        base = {int(r["line"]) - 1: r for r in base_rows if r["design"] == d}
        ref_by_text = {}
        for r in ref_rows:
            if r["design"] == d:
                ref_by_text.setdefault(norm(r["sva"]), r)

        items = []
        for i, orig in enumerate(inp):
            final = rewrites.get(i, orig)
            if i not in entails:
                decision = "rejected"
            else:
                decision = "repaired" if i in rewrites else "accepted"
            items.append({
                "id": i, "decision": decision, "rewritten": i in rewrites,
                "jg_original": jg_class(base.get(i)),
                "jg_final": jg_class(ref_by_text.get(norm(final))) if decision == "repaired" else None,
            })

        n = len(items)
        cross = OrderedDict((dec, Counter(it["jg_original"] for it in items if it["decision"] == dec))
                            for dec in ("accepted", "repaired", "rejected"))
        orig_all = Counter(it["jg_original"] for it in items)
        acc = cross["accepted"]
        n_acc = sum(acc.values())
        broken = orig_all["cex"] + orig_all["syntax_error"]
        broken_acc = acc["cex"] + acc["syntax_error"]
        valid_all = orig_all["valid"]
        rep_final = Counter(it["jg_final"] for it in items if it["decision"] == "repaired")
        n_rep = sum(rep_final.values())

        report[d] = OrderedDict([
            ("refined_run", meta["run"]), ("source_run", source_run(d)), ("originals", n),
            ("bank_lines", len(bank)), ("bank_lines_unmatched", unmatched),
            ("decisions", {k: sum(v.values()) for k, v in cross.items()}),
            ("cross_tab", {k: dict(v) for k, v in cross.items()}),
            ("jg_original", dict(orig_all)),
            ("repaired_final_jg", dict(rep_final)),
            ("metrics", OrderedDict([
                # How often an unaudited original is formally valid.
                ("base_valid_rate", round(valid_all / n, 4) if n else None),
                # Of what SpecAlign accepted as written, how much is valid.
                ("accepted_valid_rate", round(acc["valid"] / n_acc, 4) if n_acc else None),
                ("accepted_broken_rate", round(broken_acc / n_acc, 4) if n_acc else None),
                # Of the formally broken originals, how many it did not accept.
                ("broken_caught_rate", round((broken - broken_acc) / broken, 4) if broken else None),
                # Of the formally valid originals, how many it kept as written.
                ("valid_kept_rate", round(acc["valid"] / valid_all, 4) if valid_all else None),
                # Rewrites that land in the bank, scored on the rewritten text.
                ("repaired_valid_rate", round(rep_final["valid"] / n_rep, 4) if n_rep else None),
            ])),
        ])
        m = report[d]["metrics"]
        print(f"{d:11} n={n:5} accepted={n_acc:4} repaired={n_rep:4} "
              f"rejected={report[d]['decisions']['rejected']:5} | base valid {m['base_valid_rate']} "
              f"accepted valid {m['accepted_valid_rate']} broken caught {m['broken_caught_rate']} "
              f"valid kept {m['valid_kept_rate']} repaired valid {m['repaired_valid_rate']}")

    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

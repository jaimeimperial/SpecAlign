"""The SVAs signal validation withheld from the RTL pass, one file per design.

Signal validation (config/stages.py SignalValidation) is deterministic, so the
withheld set can be recomputed offline: rebuild each design's post-spec state
the way tools/resume_rtl.py does (spec verdicts and spec rewrites from the
source run), take the items still UNKNOWN, and classify them with the same
code, against the same stripped RTL copy the refined run indexed. The counts
are checked against the refined run's iteration_summary.txt.

    python tools/withheld_svas.py
      -> analysis/withheld/<design>.txt   one SVA per line (line N = sva_N)
      -> analysis/withheld/<design>.csv   line, item id, status, missing names

Then check them with JasperGold:
    python tools/jg_metrics.py --designs ... --no-coverage --tag withheld \
        --sva-file <design>=analysis/withheld/<design>.txt ...
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config.providers as providers          # noqa: E402
import resume_rtl                              # noqa: E402

OUT = ROOT / "analysis" / "withheld"


def rtl_files(run_dir, design):
    """The RTL the refined run's signal validation saw: its stripped copy."""
    stripped = run_dir / "knowledge_base_sources" / "rtl_stripped"
    base = stripped if stripped.is_dir() else ROOT / "designs" / design / "rtl"
    return sorted(p for p in base.rglob("*")
                  if p.is_file() and p.suffix.lower() in providers.CODE_SUFFIXES)


def expected_withheld(run_dir):
    text = (run_dir / "iteration_summary.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"malformed, withheld from the RTL pass:\s*(\d+)", text)
    return int(m.group(1)) if m else None


def classify(names, manifest):
    """SignalValidation.classify, minus the spec-only split (all were invented)."""
    unresolved, repaired = [], False
    for name in sorted(names):
        if name in manifest["names"]:
            continue
        if manifest["by_lower"].get(name.lower()):
            repaired = True
        else:
            unresolved.append(name)
    if unresolved:
        return "malformed", unresolved
    return ("repaired" if repaired else "ok"), []


def main():
    refined = json.load(open(ROOT / "analysis" / "jg_metrics.json", encoding="utf-8"))["designs"]
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for design, meta in refined.items():
        run_dir = ROOT / "designs" / design / "runs" / meta["run"]
        inp = [l.strip() for l in open(ROOT / "designs" / design / "sva" / "all_svas.txt",
                                       encoding="utf-8") if l.strip()]
        prev = resume_rtl.read_previous(design)
        final = dict(prev["passes"][0][1])
        for _, verdicts in prev["passes"][1:]:
            final.update(verdicts)
        text = dict(enumerate(inp))
        for _, rewrites in prev["refines"]:
            text.update(rewrites)

        manifest = providers.signal_manifest(rtl_files(run_dir, design))
        rows = []
        for i in sorted(text):
            if final.get(i) != 2:                     # only spec-UNKNOWNs go to the RTL pass
                continue
            names = providers.assertion_identifiers(text[i])
            if not names:
                continue
            status, missing = classify(names, manifest)
            if status == "malformed":
                rows.append((i, missing, text[i]))

        want = expected_withheld(run_dir)
        match = "OK" if want == len(rows) else f"MISMATCH (summary says {want})"
        ok &= want == len(rows)
        print(f"{design:11} withheld {len(rows):4}  {match}")

        (OUT / f"{design}.txt").write_text(
            "".join(re.sub(r"\s+", " ", t).strip() + "\n" for _, _, t in rows), encoding="utf-8")
        with open(OUT / f"{design}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["line", "item_id", "missing_signals", "sva"])
            for n, (i, missing, t) in enumerate(rows, 1):
                w.writerow([n, i, " ".join(missing), re.sub(r"\s+", " ", t).strip()])
    if not ok:
        sys.exit("counts differ from the run summaries; do not use these files")


if __name__ == "__main__":
    main()

"""The well-formed SVAs the RTL pass left UNKNOWN, one file per design.

A final UNKNOWN is either withheld by signal validation (tools/withheld_svas.py)
or checked by the RTL pass without a verdict. The second group is written to
rtl_manual_review.txt by the refined run, with each item's final text under
CURRENT:. The count is checked against the run's iteration_summary.txt:
final UNKNOWN minus withheld.

    python tools/undecided_svas.py
      -> analysis/undecided/<design>.txt   one SVA per line (line N = sva_N)
      -> analysis/undecided/<design>.csv   line, item id, original, current
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "undecided"
# CURRENT: is present only when the text changed; otherwise ORIGINAL is final.
ENTRY_RE = re.compile(r"^ID (\d+)\nORIGINAL:\n(.*?)\n(?:CURRENT:\n(.*?)\n)?(?:SPEC VERDICT|REASONING|={10,})",
                      re.S | re.M)


def summary_counts(run_dir):
    text = (run_dir / "iteration_summary.txt").read_text(encoding="utf-8", errors="replace")
    rows = re.findall(r"^\s*\d+\s+SVA_\S+\s+.*?\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+", text, re.M)
    final_unknown = int(rows[-1][3])
    m = re.search(r"malformed, withheld from the RTL pass:\s*(\d+)", text)
    return final_unknown, int(m.group(1)) if m else 0


def main():
    refined = json.load(open(ROOT / "analysis" / "jg_metrics.json", encoding="utf-8"))["designs"]
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for design, meta in refined.items():
        run_dir = ROOT / "designs" / design / "runs" / meta["run"]
        review = (run_dir / "rtl_manual_review.txt").read_text(encoding="utf-8", errors="replace")
        items = [(int(i), o.strip(), (c or o).strip()) for i, o, c in ENTRY_RE.findall(review)]
        final_unknown, withheld = summary_counts(run_dir)
        want = final_unknown - withheld
        match = "OK" if want == len(items) else f"MISMATCH (summary: {final_unknown} - {withheld} = {want})"
        ok &= want == len(items)
        print(f"{design:11} undecided {len(items):4}  {match}")

        one_line = lambda s: re.sub(r"\s+", " ", s).strip()
        (OUT / f"{design}.txt").write_text("".join(one_line(c) + "\n" for _, _, c in items),
                                           encoding="utf-8")
        with open(OUT / f"{design}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["line", "item_id", "original", "current"])
            for n, (i, o, c) in enumerate(items, 1):
                w.writerow([n, i, one_line(o), one_line(c)])
    if not ok:
        sys.exit("counts differ from the run summaries; do not use these files")


if __name__ == "__main__":
    main()

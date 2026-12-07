"""Bar charts: JasperGold outcomes of the SVAs SpecAlign labels CONTRADICTS / UNKNOWN.

Every number is counted from analysis/specalign_vs_jg_items.csv (written by
tools/specalign_vs_jg.py from the JasperGold result files) and cross-checked
against analysis/specalign_vs_jg_summary.json before anything is drawn.

    python tools/plot_contra_unknown.py
      -> analysis/figures/contra_unknown_breakdown.{png,pdf}     all three groups
      -> analysis/figures/contradicts_breakdown.{png,pdf}        one group each
      -> analysis/figures/unknown_withheld_breakdown.{png,pdf}
      -> analysis/figures/unknown_rtl_undecided_breakdown.{png,pdf}
      -> analysis/figures/unknown_by_design.{png,pdf}
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.ticker import MaxNLocator            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "figures"

# JasperGold outcome classes, in a fixed order; colors are the reference
# categorical palette's first five slots (validated: light mode, adjacent pairs).
OUTCOMES = [
    ("valid", "Proven (non-vacuous)", "#2a78d6"),
    ("vacuous", "Proven vacuously", "#eb6834"),
    ("cex", "Counterexample", "#1baf7a"),
    ("syntax_error", "Syntax error", "#eda100"),
    ("indeterminate", "Inconclusive / X-check", "#e87ba4"),
]
GROUPS = [
    ("CONTRADICTS", "", "CONTRADICTS"),
    ("UNKNOWN", "withheld", "UNKNOWN: withheld by\nsignal validation"),
    ("UNKNOWN", "rtl_undecided", "UNKNOWN: undecided by\nthe RTL pass"),
]
DESIGNS = [("APB", "APB"), ("uart", "UART"), ("sockit", "SoCKit"), ("openmsp430", "OpenMSP430")]

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


def load():
    with open(ROOT / "analysis/specalign_vs_jg_items.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_against_summary(rows):
    """Recount per design and label; fail loudly if it disagrees with the summary."""
    summary = json.load(open(ROOT / "analysis/specalign_vs_jg_summary.json", encoding="utf-8"))
    for d, _ in DESIGNS:
        for lab, st, _ in GROUPS:
            key = f"{lab}/{st}" if st else lab
            want = summary.get(d, {}).get(key)
            got = Counter(r["jg_final"] for r in rows
                          if r["design"] == d and r["specalign_label"] == lab and r["status"] == st)
            if want is None:
                assert not got, f"{d} {key}: rows present but not in summary"
                continue
            assert sum(got.values()) == want["n"], f"{d} {key}: n {sum(got.values())} != {want['n']}"
            for k, _, _ in OUTCOMES:
                assert got[k] == want[k], f"{d} {key} {k}: {got[k]} != {want[k]}"


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def breakdown(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), facecolor=SURFACE)
    labels = [name for _, name, _ in OUTCOMES]
    colors = [c for _, _, c in OUTCOMES]
    for ax, (lab, st, title) in zip(axes, GROUPS):
        sel = [r for r in rows if r["specalign_label"] == lab and r["status"] == st]
        n = len(sel)
        counts = Counter(r["jg_final"] for r in sel)
        vals = [counts[k] for k, _, _ in OUTCOMES]
        print(f"{title.replace(chr(10), ' ')} (n={n}): " +
              ", ".join(f"{k}={counts[k]}" for k, _, _ in OUTCOMES))
        style(ax)
        y = range(len(OUTCOMES))
        ax.barh(y, vals, color=colors, height=0.62, edgecolor=SURFACE, linewidth=2)
        ax.set_yticks(list(y), labels if ax is axes[0] else [""] * len(labels))
        ax.invert_yaxis()
        top = max(vals) or 1
        ax.set_xlim(0, top * 1.38)
        for yi, v in zip(y, vals):
            ax.text(v + top * 0.02, yi, f"{v} ({100 * v / n:.1f}%)" if n else "0",
                    va="center", ha="left", fontsize=9, color=INK)
        ax.set_title(f"{title}  (n={n})", loc="left", fontsize=10.5, color=INK, pad=8)
        ax.set_xlabel("SVAs", color=INK2, fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("JasperGold outcome of SVAs SpecAlign did not accept (final SVA text)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def single_breakdown(rows, lab, st, title):
    """One group on its own figure: a bar per JasperGold outcome, count + share."""
    sel = [r for r in rows if r["specalign_label"] == lab and r["status"] == st]
    n = len(sel)
    counts = Counter(r["jg_final"] for r in sel)
    vals = [counts[k] for k, _, _ in OUTCOMES]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), facecolor=SURFACE)
    style(ax)
    y = range(len(OUTCOMES))
    ax.barh(y, vals, color=[c for _, _, c in OUTCOMES], height=0.62,
            edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), [name for _, name, _ in OUTCOMES])
    ax.invert_yaxis()
    top = max(vals) or 1
    ax.set_xlim(0, top * 1.38)
    for yi, v in zip(y, vals):
        ax.text(v + top * 0.02, yi, f"{v} ({100 * v / n:.1f}%)" if n else "0",
                va="center", ha="left", fontsize=9, color=INK)
    ax.set_title(f"{title.replace(chr(10), ' ')}  (n={n})", loc="left", fontsize=11,
                 color=INK, pad=8)
    ax.set_xlabel("SVAs", color=INK2, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # counts, never 0.5 SVAs
    fig.tight_layout()
    return fig


def by_design(rows):
    bars = []
    for d, dname in DESIGNS:
        for lab, st, title in GROUPS[1:]:
            sel = [r for r in rows if r["design"] == d and r["specalign_label"] == lab
                   and r["status"] == st]
            if not sel:
                continue
            kind = "withheld" if st == "withheld" else "RTL-undecided"
            bars.append((f"{dname} · {kind}  (n={len(sel)})", Counter(r["jg_final"] for r in sel),
                         len(sel)))
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor=SURFACE)
    style(ax)
    for yi, (label, counts, n) in enumerate(bars):
        left = 0.0
        for k, name, color in OUTCOMES:
            share = 100 * counts[k] / n
            if share == 0:
                continue
            ax.barh(yi, share, left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2,
                    label=name if yi == 0 else None)
            if share >= 7:   # label only segments wide enough to hold it
                ax.text(left + share / 2, yi, f"{counts[k]}", ha="center", va="center",
                        fontsize=8.5, color=INK)
            left += share
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the group's SVAs (%)  ·  segment labels are SVA counts",
                  color=INK2, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in OUTCOMES]
    ax.legend(handles, [name for _, name, _ in OUTCOMES], ncol=5, loc="lower left",
              bbox_to_anchor=(0, 1.02), frameon=False, fontsize=9, labelcolor=INK2,
              handlelength=1.0, columnspacing=1.4)
    ax.set_title("UNKNOWN SVAs by design: JasperGold outcome (final SVA text)", loc="left",
                 fontsize=12, color=INK, pad=34)
    fig.tight_layout()
    return fig


def main():
    rows = load()
    check_against_summary(rows)
    print("counts match analysis/specalign_vs_jg_summary.json")
    OUT.mkdir(parents=True, exist_ok=True)
    figures = [("contra_unknown_breakdown", breakdown(rows)),
               ("unknown_by_design", by_design(rows))]
    for (lab, st, title), name in zip(GROUPS, ("contradicts_breakdown",
                                               "unknown_withheld_breakdown",
                                               "unknown_rtl_undecided_breakdown")):
        figures.append((name, single_breakdown(rows, lab, st, title)))
    for name, fig in figures:
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"[saved] analysis/figures/{name}.png/.pdf")


if __name__ == "__main__":
    main()

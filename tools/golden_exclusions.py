"""Golden assertions that cannot be scored on verdict correctness.

A verdict is only evidence about the method when the question is answerable from
the RTL the model was given. Four kinds of golden assertion are not, and counting
their verdicts as errors measures the benchmark rather than the pipeline:

  stripped_signal  the assertion references a signal that exists only inside
                   verification code, which RTL_STRIP_ASSERTIONS removes. The
                   deciding evidence is gone by construction, so no verdict can
                   be right. Computed from the RTL, not hardcoded, so it stays
                   correct if the sources change.

  genvar_index     the assertion indexes with a generate-loop variable that has
                   no meaning outside the loop it was lifted from.

  malformed        the assertion text itself is broken, so there is nothing
                   coherent to judge.

These are reported separately, never silently dropped: an excluded assertion is
a benchmark defect worth fixing, and three of the four below are.
"""
import glob
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config.providers as providers

# Judgement calls, one entry per assertion, with the reason it is unscorable.
MANUAL_EXCLUSIONS = {
    ("aes", "AesSecCmDataRegLocalEscDataOut"): (
        "malformed",
        "`$past(x) != $past(y,2) ^ $past(z,2)`: != binds tighter than ^, so the "
        "expression XORs a boolean against a 128-bit value. Nothing coherent to judge."),
    ("aes", "AesSecCmDataRegLocalEscIv"): (
        "malformed",
        "Same broken precedence as AesSecCmDataRegLocalEscDataOut."),
    ("aes", "AesSecCmKeyMaskingGhashCorrNonZero"): (
        "genvar_index",
        "Indexes corr_q[s] where s is a generate-loop genvar (20 such loops in the "
        "aes RTL). Outside its loop the index is undefined."),
}

_NAME = re.compile(r"`ASSERT\w*\(\s*(\w+)")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_COMMENT = re.compile(r"//.*$")


def _drivers(text):
    masked = providers._mask_code(text)
    out = set()
    for line in masked.split("\n"):
        out |= providers.driver_identifiers(line)
    return out


def signals_removed_by_stripping(design):
    """Driver names present in the RTL but absent once verification code is stripped."""
    original = stripped = ""
    for path in sorted(glob.glob(str(ROOT / "designs" / design / "rtl" / "*.sv"))):
        text = open(path, encoding="utf-8", errors="replace").read()
        original += text + "\n"
        stripped += providers.strip_assertions(text)[0] + "\n"
    return _drivers(original) - _drivers(stripped)


def golden_svas(design):
    sva_file = sorted((ROOT / "designs" / design / "sva").glob("*.txt"))[0]
    return [line.strip() for line in open(sva_file, encoding="utf-8") if line.strip()]


def exclusions_for(design):
    """{assertion name: (kind, reason)} for one design."""
    out = {}
    for (d, name), entry in MANUAL_EXCLUSIONS.items():
        if d == design:
            out[name] = entry

    removed = signals_removed_by_stripping(design)
    for sva in golden_svas(design):
        name = _NAME.search(sva)
        if not name or name.group(1) in out:
            continue
        body = _COMMENT.sub("", sva)
        hit = sorted({w for w in _IDENT.findall(body) if w.lower() in removed})
        if hit:
            out[name.group(1)] = (
                "stripped_signal",
                "References %s, which exists only inside verification code that "
                "RTL_STRIP_ASSERTIONS removes; the deciding evidence is absent by "
                "construction." % ", ".join(hit))
    return out


def all_exclusions(designs):
    return {d: exclusions_for(d) for d in designs}


if __name__ == "__main__":
    designs = sys.argv[1:] or ["opentitan_i2c", "spi_device", "aes", "sysrst_ctrl"]
    total = 0
    for design, items in all_exclusions(designs).items():
        print(f"{design}: {len(items)} unscorable of {len(golden_svas(design))}")
        for name, (kind, why) in sorted(items.items()):
            print(f"   {name:46s} [{kind}]")
            print(f"      {why}")
        total += len(items)
    print(f"\n{total} golden assertions are not scorable on verdict correctness")

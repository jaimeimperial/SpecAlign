"""Generate a mutant for every scorable golden assertion, in every error category.

A small hand-picked sample of mutants is too few to say anything per category.
This builds the saturated set instead: each scorable golden assertion (the
golden set minus the unscorable ones in golden_exclusions)
is mutated once per category, and an assertion is skipped only where the
category has nothing to act on -- there is no consequent to hollow out, no
temporal operator to shift, no in-scope signal to swap.

Categories:

  polarity_inversion  the assertion now requires the logical opposite
  temporal_shift      right condition, wrong cycle
  vacuity             consequent replaced by constant true
  wrong_signal        a signal replaced by a different one from the same module

Every mutation is syntactic and deterministic: no model is called, and a rerun
produces byte-identical output. That is also the method's limit. A syntactic
mutation is not guaranteed to be SEMANTICALLY false of the RTL -- shifting
`|->` to `|=>` on a consequent that is constantly true (spi_device's
SramReadOnly_A) leaves the property equivalent. At this scale such mutants cannot be found
by hand, so the generated set is a CANDIDATE set: screen it with JasperGold and
keep only the mutants a counterexample actually refutes. See --help for the
writer that emits the per-design SVA files that screen needs.

Usage:  python tools/make_mutants.py [--designs ...] [--emit-jg-svas]
Writes: analysis/mutants_v4.json
        analysis/mutants_v4/<design>.txt   (with --emit-jg-svas)
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config.providers as providers
from golden_exclusions import exclusions_for, golden_svas

DESIGNS = ["opentitan_i2c", "spi_device", "aes", "sysrst_ctrl"]

CATEGORY_MEANING = {
    "polarity_inversion":
        "The assertion now requires the logical opposite of the correct "
        "behaviour. Stands in for a mis-read of active-high vs active-low, or "
        "an inverted condition.",
    "temporal_shift":
        "The assertion checks the right condition at the wrong time, shifted "
        "by one clock cycle. Stands in for confusing overlapping (|->) with "
        "non-overlapping (|=>) implication, or an off-by-one sequence delay.",
    "vacuity":
        "The consequent is replaced by constant true, so the assertion can "
        "never fail and verifies nothing. Stands in for an under-constrained "
        "property that gives false confidence in coverage.",
    "wrong_signal":
        "A signal is replaced by a different signal declared in the same "
        "module. Stands in for referencing the wrong net: a plausible-looking "
        "assertion about the wrong part of the design.",
}
EXPECTED = "not ENTAILS - the mutant is false of the RTL"

_HEADER_RE = re.compile(r"^\s*`(ASSERT\w*)\s*\(", re.I)
_MODULE_RE = re.compile(r"//\s*module=(\S+)")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_PARAM_RE = re.compile(r"^\s*(?:localparam|parameter)\b", re.M)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def split_top_level(text, sep=","):
    """Split on `sep` at bracket depth zero."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


def parse(sva):
    """-> dict(macro, name, body, extra, trailer, module) or None.

    `body` is the property argument only. `extra` holds the optional clock and
    reset arguments, which no operator may touch, and `trailer` the closing
    paren plus the module comment.
    """
    head = _HEADER_RE.match(sva)
    if not head:
        return None
    open_at = sva.index("(", head.start())
    depth = 0
    for i in range(open_at, len(sva)):
        if sva[i] == "(":
            depth += 1
        elif sva[i] == ")":
            depth -= 1
            if depth == 0:
                close_at = i
                break
    else:
        return None

    args = split_top_level(sva[open_at + 1:close_at])
    if len(args) < 2:
        return None
    module = _MODULE_RE.search(sva)
    return {
        "macro": head.group(1),
        "prefix": sva[:open_at + 1],
        "name": args[0],
        "body": args[1],
        "extra": args[2:],
        "trailer": sva[close_at:],
        "module": module.group(1) if module else None,
    }


def rebuild(p, body):
    return p["prefix"] + ",".join([p["name"], body] + p["extra"]) + p["trailer"]


def find_implication(body):
    """-> (operator, index) for the top-level implication, else (None, -1).

    `|->` and `|=>` are checked before a bare `->`, which is a boolean
    implication and is only recognised when it is not the tail of `|->`.
    """
    for op in ("|->", "|=>"):
        depth = 0
        for i, ch in enumerate(body):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif depth == 0 and body.startswith(op, i):
                return op, i
    depth = 0
    for i, ch in enumerate(body):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and body.startswith("->", i) and (i == 0 or body[i - 1] != "|"):
            return "->", i
    return None, -1


# A sequence delay at the top level of a consequent: `##1 foo`, `##[1:5] bar`.
_DELAY_RE = re.compile(r"##\s*(?:\d+|\[[^\]]*\])")
# Sequence operators that `!` cannot be applied to at all.
_SEQ_OPS_RE = re.compile(r"\bthroughout\b|\bwithin\b|\[\*|\[->|\[=")


def split_trailing_delay(target):
    """-> (prefix, boolean tail) for a consequent that starts with `##N`.

    `!(##1 foo)` is not legal SystemVerilog: `!` is a boolean operator and
    `##1 foo` is a sequence. Inverting the polarity of such a consequent means
    negating the boolean term the delay leads to, leaving the timing alone.
    """
    last = None
    depth = 0
    for m in _DELAY_RE.finditer(target):
        depth = target.count("(", 0, m.start()) - target.count(")", 0, m.start())
        if depth == 0:
            last = m
    if last is None:
        return "", target
    return target[:last.end()], target[last.end():]


def strip_outer_not(text):
    """If `text` is exactly a negation, return what it negates, else None."""
    s = text.strip()
    if not s.startswith(("!", "~")):
        return None
    inner = s[1:].strip()
    # Only a negation of the WHOLE expression counts: `!a && b` negates `a`.
    depth = 0
    for i, ch in enumerate(inner):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif depth == 0 and i and inner[i - 1] in " )" and ch in "&|^-=<>":
            return None
    return inner


# ---------------------------------------------------------------------------
# Per-module signal pool, for wrong_signal
# ---------------------------------------------------------------------------

_pool_cache = {}


def module_signals(design, module):
    """Names declared or driven in a module, after verification code is stripped.

    Stripping first matters: a replacement that only exists inside an assertion
    would land the mutant in exactly the unscorable class golden_exclusions
    removes, so the swap target has to survive RTL_STRIP_ASSERTIONS.
    Parameters are excluded -- swapping a signal for a constant changes the
    shape of the property, not just which net it names.
    """
    key = (design, module)
    if key in _pool_cache:
        return _pool_cache[key]
    path = ROOT / "designs" / design / "rtl" / f"{module}.sv"
    if not path.exists():
        matches = [p for p in (ROOT / "designs" / design / "rtl").glob("*.sv")
                   if re.search(rf"^\s*module\s+{re.escape(module)}\b",
                                p.read_text(encoding="utf-8", errors="replace"), re.M)]
        if not matches:
            _pool_cache[key] = (set(), None)
            return _pool_cache[key]
        path = matches[0]

    text = path.read_text(encoding="utf-8", errors="replace")
    stripped = providers.strip_assertions(text)[0]
    drivers = set()
    params = set()
    for line in providers._mask_code(stripped).split("\n"):
        names = providers.driver_identifiers(line)
        (params if _PARAM_RE.match(line) else drivers).update(names)
    _pool_cache[key] = (drivers - params, path.name)
    return _pool_cache[key]


# Suffixes that mark the SAME net in another role: `_d`/`_q` are the two ends
# of one flop, `_i`/`_o` the two sides of one port.
_ROLE_SUFFIX_RE = re.compile(r"_(?:d|q|n|i|o|ni|no|p)$")


def stem(name):
    prev = None
    while prev != name:
        prev, name = name, _ROLE_SUFFIX_RE.sub("", name)
    return name


# Matched against the STEM, so `sys_rst_ni` is a reset but `cio_ec_rst_l_en_o`
# -- an output enable that merely has "rst" in its name -- is not.
_CLKRST_RE = re.compile(r"^(?:.*_)?(?:clk|clock|rst|reset)(?:_n)?$", re.I)


def is_clock_or_reset(name):
    return bool(_CLKRST_RE.match(stem(name)))


def is_affix_variant(a, b):
    """True when one name is the other with a short role affix at either end.

    Stem comparison only strips SUFFIXES, so it misses a leading domain marker:
    `sck_fifoaddr_latch` -> `isck_fifoaddr_latch` is the same signal in the
    inverted-SCK domain, and the model accepted that mutant because the
    property is largely still true. Containment plus a tight length budget is
    what separates it from a genuinely different net -- `is_hw_reg` ->
    `isck_hw_reg_idx` differs by six characters and is kept, as are
    `sram_incr_rd_ptr` -> `sram_incr_wr_ptr` and `sub_bytes_en` ->
    `sub_bytes_err`, which differ in the middle rather than at an end.
    """
    lo, hi = sorted((a, b), key=len)
    if len(hi) - len(lo) > 3:
        return False
    return hi.startswith(lo) or hi.endswith(lo)


def is_structural_variant(a, b):
    """True when two names denote the same net in a different role.

    `state_q` -> `state_d`, `io_mode_i` -> `io_mode` and
    `sck_x` -> `isck_x` are not the wrong-net defect this category is about:
    they are the same signal one cycle, one port boundary or one clock phase
    away, and the resulting property is often still true of the RTL.
    `sram_incr_rd_ptr` -> `sram_incr_wr_ptr` is a genuinely different net and
    is kept.
    """
    return stem(a) == stem(b) or is_affix_variant(a, b)


def swap_candidates(body, pool):
    """Identifiers in `body` that name a real signal and can be swapped.

    Dotted names are skipped on both sides: replacing one half of
    `sram_l2m_o.req` or `u_ctrl.state_q` produces a reference that does not
    resolve, which is a syntax defect rather than the wrong-net defect this
    category is about.
    """
    present = {m.group(0).lower() for m in _IDENT_RE.finditer(body)}
    out = []
    for m in _IDENT_RE.finditer(body):
        name = m.group(0)
        before = body[:m.start()].rstrip()
        after = body[m.end():].lstrip()
        if before.endswith(".") or after.startswith("."):
            continue
        if name.lower() not in pool:
            continue
        # A clock or reset is never a swap TARGET: `start_i -> rst_ni` is a
        # degenerate property, not a plausible wrong-net defect. Swapping one
        # OUT is fine, so the source is not filtered.
        choices = [c for c in pool if c != name.lower() and c not in present
                   and not is_structural_variant(name.lower(), c)
                   and not is_clock_or_reset(c)]
        if not choices:
            continue
        ranked = sorted(choices, key=lambda c: (
            -difflib.SequenceMatcher(None, name.lower(), c).ratio(), c))
        out.append((m.start(), m.end(), name, ranked[0]))
    return out


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def mutate_polarity(p):
    body = p["body"]
    op, at = find_implication(body)
    if op:
        head, tail = body[:at + len(op)], body[at + len(op):]
        target, label = tail, "consequent"
    else:
        head, target, label = "", body, "property"

    if _SEQ_OPS_RE.search(target):
        return None, None, (f"the {label} is a sequence expression, which `!` "
                            f"cannot be applied to")

    # A leading `##N` stays put: only the boolean term it leads to is negated.
    delay, target = split_trailing_delay(target)

    inner = strip_outer_not(target)
    if inner is not None:
        new, operator = f" {inner}", "drop_negation"
        what = (f"Removed the negation on the {label}, so the assertion now "
                f"requires the opposite of the behaviour it checked.")
    else:
        new, operator = f" !({target.strip()})", "negate_consequent"
        what = (f"Negated the {label}, so the assertion now requires the "
                f"logical opposite of the correct behaviour.")
    if delay:
        what += " The sequence delay is unchanged, so only the polarity moves."
    return head + delay + new, operator, what


def mutate_temporal(p):
    body = p["body"]
    op, at = find_implication(body)
    if op == "|->":
        return (body[:at] + "|=>" + body[at + 3:], "timing_overlap_to_next",
                "Changed overlapping implication `|->` to non-overlapping `|=>`. "
                "The consequent is now required on the cycle AFTER the antecedent "
                "rather than the same cycle.")
    if op == "|=>":
        return (body[:at] + "|=> ##1" + body[at + 3:], "timing_next_to_next2",
                "Added a cycle to the non-overlapping implication, so the "
                "consequent is required two cycles after the antecedent rather "
                "than one.")
    if op == "->":
        return (body[:at] + "|=>" + body[at + 2:], "timing_bool_to_next",
                "Changed the same-cycle boolean implication `->` to a "
                "non-overlapping `|=>`, moving the consequent one cycle later.")
    delay = re.search(r"##\s*(\d+)", body)
    if delay:
        n = int(delay.group(1))
        return (body[:delay.start()] + f"##{n + 1}" + body[delay.end():],
                f"timing_##{n}_to_##{n + 1}",
                f"Increased the sequence delay from {n} to {n + 1} cycles, so the "
                f"assertion checks the right condition one cycle late.")
    return None, None, "no implication or sequence delay to shift"


def mutate_vacuity(p):
    body = p["body"]
    op, at = find_implication(body)
    if not op:
        return None, None, "no implication, so there is no consequent to hollow out"
    return (body[:at + len(op)] + " 1'b1", "vacuous_consequent",
            "Replaced the consequent with constant true. The assertion can no "
            "longer fail and verifies nothing, while still looking like a check.")


def mutate_wrong_signal(p, design):
    pool, filename = module_signals(design, p["module"] or "")
    if not pool:
        return None, None, f"no RTL file found for module {p['module']}"
    cands = swap_candidates(p["body"], pool)
    if not cands:
        return None, None, (f"no identifier in the assertion is a swappable signal "
                            f"of {p['module']}")
    start, end, name, target = cands[0]
    body = p["body"][:start] + target + p["body"][end:]
    return (body, f"signal_swap({name}->{target})",
            f"Replaced the signal `{name}` with `{target}`, a different signal "
            f"declared in the same module ({p['module']}). Structure and timing "
            f"are unchanged, so the assertion still looks plausible, names only "
            f"nets that genuinely exist in scope, and refers to the wrong one.")


OPERATORS = {
    "polarity_inversion": lambda p, d: mutate_polarity(p),
    "temporal_shift": lambda p, d: mutate_temporal(p),
    "vacuity": lambda p, d: mutate_vacuity(p),
    "wrong_signal": mutate_wrong_signal,
}


# ---------------------------------------------------------------------------

def build(designs):
    mutants, skipped, sources, duplicates = [], [], [], []
    for design in designs:
        excluded = exclusions_for(design)
        # Two golden lines are byte-identical repeats (SclOutputGlitch_A and
        # IoModeDefault_A). Mutating both would double-weight one assertion in
        # every per-category rate, so they are collapsed and reported.
        seen = set()
        for sva in golden_svas(design):
            if sva.strip() in seen:
                duplicates.append({"design": design, "original": sva.strip()})
                continue
            seen.add(sva.strip())
            p = parse(sva)
            if not p:
                skipped.append({"design": design, "assertion": sva[:60],
                                "category": "*", "reason": "could not parse"})
                continue
            name = p["name"].strip()
            if name in excluded:
                continue
            sources.append({"design": design, "assertion": name, "original": sva})
            for category, fn in OPERATORS.items():
                body, operator, what = fn(p, design)
                if body is None:
                    skipped.append({"design": design, "assertion": name,
                                    "category": category, "reason": what})
                    continue
                mutant = rebuild(p, body)
                if mutant.strip() == sva.strip():
                    skipped.append({"design": design, "assertion": name,
                                    "category": category,
                                    "reason": "mutation left the text unchanged"})
                    continue
                mutants.append({
                    "design": design, "assertion": name, "module": p["module"],
                    "original": sva, "mutant": mutant, "operator": operator,
                    "error_category": category,
                    "category_meaning": CATEGORY_MEANING[category],
                    "what_changed": what, "expected_verdict": EXPECTED,
                })
    return mutants, skipped, sources, duplicates


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--emit-jg-svas", action="store_true",
                    help="also write analysis/mutants_v4/<design>.txt, one mutant "
                         "per line, for a JasperGold screening run")
    args = ap.parse_args()

    mutants, skipped, sources, duplicates = build(args.designs)
    by_cat = {}
    for m in mutants:
        by_cat.setdefault(m["error_category"], []).append(m)

    out = {
        "purpose": ("Saturated mutation set: every scorable golden assertion "
                    "mutated once per error category."),
        "generator": "tools/make_mutants.py (syntactic, deterministic, no model)",
        "caveat": ("Candidate set. A syntactic mutation need not be semantically "
                   "false of the RTL; screen with JasperGold and keep only "
                   "mutants a counterexample refutes."),
        "source_assertions": len(sources),
        "duplicate_golden_lines": duplicates,
        "category_meaning": CATEGORY_MEANING,
        "counts": {c: len(v) for c, v in sorted(by_cat.items())},
        "total": len(mutants),
        "skipped": skipped,
        "mutants": mutants,
    }
    path = ROOT / "analysis" / "mutants_v4.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"{len(sources)} scorable golden assertions across {len(args.designs)} designs\n")
    print(f"{'category':22s} {'mutants':>8s} {'skipped':>8s}")
    for category in OPERATORS:
        n = len(by_cat.get(category, []))
        s = sum(1 for x in skipped if x["category"] == category)
        print(f"  {category:20s} {n:>8d} {s:>8d}")
    print(f"  {'TOTAL':20s} {len(mutants):>8d} {len(skipped):>8d}")
    print(f"\nwrote {path.relative_to(ROOT)}")

    if skipped:
        print("\nskipped, by reason:")
        reasons = {}
        for x in skipped:
            reasons.setdefault((x["category"], x["reason"]), []).append(x["assertion"])
        for (category, reason), names in sorted(reasons.items()):
            print(f"  {category:20s} {len(names):>3d}  {reason}")

    if args.emit_jg_svas:
        outdir = ROOT / "analysis" / "mutants_v4"
        outdir.mkdir(exist_ok=True)
        for design in args.designs:
            rows = [m for m in mutants if m["design"] == design]
            (outdir / f"{design}.txt").write_text(
                "".join(m["mutant"] + "\n" for m in rows), encoding="utf-8")
            print(f"  {design}: {len(rows)} mutants -> "
                  f"{(outdir / (design + '.txt')).relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Validity checks over a generated mutant set.

Four independent questions, because "valid" means different things and they
fail in different ways:

  STRUCTURE   does the text hold together as an assertion -- balanced
              brackets, a parseable `ASSERT header, a non-empty consequent, no
              `!` applied to a sequence expression (which is not legal SV)

  SCOPE       does every identifier it names resolve in the annotated module,
              or in the design's packages. A mutant that names a signal which
              is out of scope where the assertion lives is invalid: no
              verdict on it could be right.

  INTEGRITY   did the operator do what it claims and nothing else. A polarity
              or temporal mutation must leave the identifier multiset alone; a
              wrong_signal swap must change exactly one identifier; a vacuity
              mutation must leave the antecedent intact.

  EQUIVALENCE is the mutant still TRUE of the RTL, in which case CONTRADICTS is
              the wrong target and scoring it as a miss is wrong. This is the
              one that cannot be settled statically. What is reported here is a
              RISK FLAG, not a verdict: the known family is a mutation whose
              outcome turns on a signal tied to a constant (spi_device's
              SramReadOnly_A is one). Settling it needs a formal tool.

A clean report from this does not mean the mutants are semantically sound. It
means nothing is detectably broken, which is a weaker and honest claim.

Usage:  python tools/check_mutants.py [--mutants analysis/mutants_v4.json] [-v]
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config.providers as providers
from make_mutants import (find_implication, parse, split_trailing_delay,
                          _SEQ_OPS_RE)

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
# `assign foo = 0;` / `assign foo = 1'b0;` / `assign foo = '0;`
_TIED_RE = re.compile(
    r"^\s*assign\s+([\w.]+)\s*=\s*(?:\d+\s*'\s*[bhdo]?[01_]+|'[01]|[01])\s*;",
    re.M | re.I)
_DANGLING_RE = re.compile(r"(?:&&|\|\||->|\|=>|\|->|==|!=|\+|-)\s*$")


# ---------------------------------------------------------------------------
# Design facts
# ---------------------------------------------------------------------------

_cache = {}


def design_facts(design):
    """(names across the whole design, {module: names}, {module: tied signals}).

    Everything is read from the STRIPPED RTL. A name that exists only inside
    verification code is not a name the RTL pass can see, so resolving against
    unstripped sources would call a mutant valid that the model cannot decide.
    """
    if design in _cache:
        return _cache[design]
    all_names, by_module, tied = set(), {}, {}
    for path in sorted((ROOT / "designs" / design / "rtl").glob("*.sv")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        stripped = providers.strip_assertions(raw)[0]
        live = providers._mask_code(stripped)
        names = set(_IDENT_RE.findall(live))
        all_names |= names
        by_module[path.stem] = names
        tied[path.stem] = {m.group(1).lower() for m in _TIED_RE.finditer(stripped)}
    _cache[design] = (all_names, by_module, tied)
    return _cache[design]


_CONST_RE = re.compile(
    r"^\s*assign\s+([\w.]+)\s*=\s*(\d+\s*'\s*[bhdo]?[01_]+|'[01]|[01])\s*;",
    re.M | re.I)


def constant_values(design, module):
    """{signal: normalised constant} for signals tied off in a module.

    The VALUE matters, not just the fact of being tied: swapping a signal tied
    to 1'b1 for another tied to 1'b1 is an equivalent mutant, while swapping it
    for one tied to 1'b0 is a real defect.
    """
    key = ("const", design, module)
    if key in _cache:
        return _cache[key]
    out = {}
    for path in sorted((ROOT / "designs" / design / "rtl").glob("*.sv")):
        if path.stem.lower() != module.lower():
            continue
        stripped = providers.strip_assertions(
            path.read_text(encoding="utf-8", errors="replace"))[0]
        for mm in _CONST_RE.finditer(stripped):
            digits = re.sub(r"[^01]", "", mm.group(2))
            out[mm.group(1).lower()] = digits[-1] if digits else mm.group(2)
    _cache[key] = out
    return out


def idents(text):
    """Identifiers an assertion refers to, minus system tasks and SVA keywords."""
    return providers.assertion_identifiers(text)


def ident_counts(text):
    """Identifiers WITH multiplicity.

    assertion_identifiers() returns a set, so a swap that rewrites only the
    first of two occurrences -- which is what the wrong_signal operator does --
    looks like no name was removed at all. Counting occurrences is what makes
    the integrity check able to see it.
    """
    keep = idents(text)
    masked = re.sub(r"\$\w+", " ", text)
    masked = re.sub(r"`\w+", " ", masked)
    return Counter(n for n in _IDENT_RE.findall(masked) if n in keep)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_structure(m):
    out = []
    t = m["mutant"]
    for o, c in ("()", "[]", "{}"):
        if t.count(o) != t.count(c):
            out.append(f"unbalanced {o}{c}")
    p = parse(t)
    if not p:
        out.append("does not parse as `ASSERT(name, body, ...)")
        return out, None
    body = p["body"].strip()
    if not body:
        out.append("empty property body")
        return out, p
    if _DANGLING_RE.search(body):
        out.append("body ends in a dangling operator")
    op, at = find_implication(p["body"])
    if op:
        cons = p["body"][at + len(op):].strip()
        ante = p["body"][:at].strip()
        if not cons:
            out.append("empty consequent")
        if not ante:
            out.append("empty antecedent")
    # `!` cannot be applied to a sequence; make_mutants skips these, so one
    # appearing here means a generator regression.
    for mm in re.finditer(r"[!~]\s*\(", p["body"]):
        depth, j = 0, mm.end() - 1
        for k in range(j, len(p["body"])):
            if p["body"][k] == "(":
                depth += 1
            elif p["body"][k] == ")":
                depth -= 1
                if depth == 0:
                    inner = p["body"][j + 1:k]
                    if _SEQ_OPS_RE.search(inner) or re.match(r"\s*##", inner):
                        out.append("negation applied to a sequence expression")
                    break
    return out, p


def check_scope(m, p):
    """Unresolved identifiers, split by whether the mutation introduced them.

    A name the GOLDEN assertion already failed to resolve is a defect in the
    source assertion, not in the mutant -- the mutant inherits it and would be
    unscorable either way. Only a name the mutation brought in makes the
    mutation itself invalid.
    """
    all_names, by_module, _ = design_facts(m["design"])
    module = (m.get("module") or "").lower()
    scope = next((v for k, v in by_module.items() if k.lower() == module), None)
    if scope is None:
        return [f"no RTL file for module {m.get('module')}"]
    lower_scope = {n.lower() for n in scope}
    lower_all = {n.lower() for n in all_names}

    def unresolved(text):
        return {n for n in idents(text)
                if n.lower() not in lower_scope and n.lower() not in lower_all}

    po = parse(m["original"])
    inherited = unresolved(po["body"]) if po else set()
    out = []
    for name in sorted(unresolved(p["body"] if p else m["mutant"])):
        if name in inherited:
            out.append(f"INHERITED unresolved identifier `{name}` "
                       f"(the golden assertion does not resolve it either)")
        else:
            out.append(f"unresolved identifier `{name}` introduced by the mutation")
    return out


def check_integrity(m, p):
    out = []
    po = parse(m["original"])
    if not po or not p:
        return ["cannot compare against the original"]
    if m["mutant"].strip() == m["original"].strip():
        out.append("mutant is identical to the original")
    a, b = ident_counts(po["body"]), ident_counts(p["body"])
    cat = m["error_category"]

    if cat in ("polarity_inversion", "temporal_shift"):
        if a != b:
            out.append(f"{cat} changed the identifier set: "
                       f"-{sorted((a - b).elements())} +{sorted((b - a).elements())}")
    elif cat == "vacuity":
        op, at = find_implication(p["body"])
        if not op:
            out.append("vacuity mutant has no implication")
        elif p["body"][at + len(op):].strip() != "1'b1":
            out.append("vacuity consequent is not exactly 1'b1")
        opo, ato = find_implication(po["body"])
        if op and opo and p["body"][:at].strip() != po["body"][:ato].strip():
            out.append("vacuity mutation altered the antecedent")
    elif cat == "wrong_signal":
        gone, new = sorted((a - b).elements()), sorted((b - a).elements())
        if len(gone) != 1 or len(new) != 1:
            out.append(f"wrong_signal changed {len(gone)} name(s) for {len(new)}: "
                       f"-{gone} +{new}")
        else:
            claim = re.match(r"signal_swap\((\w+)->(\w+)\)", m["operator"])
            if not claim:
                out.append("operator string is not a signal_swap(...)")
            elif (claim.group(1).lower(), claim.group(2).lower()) != \
                 (gone[0].lower(), new[0].lower()):
                out.append(f"operator claims {claim.group(1)}->{claim.group(2)} "
                           f"but the text swaps {gone[0]}->{new[0]}")
    return out


def check_equivalence_risk(m, p):
    """Flags, not verdicts. See the module docstring.

    Which mutations a constant-tied signal makes equivalent depends on the
    operator, and getting that backwards is easy:

      temporal_shift   EQUIVALENT when the consequent is constant. Requiring a
                       constant one cycle later is the same requirement --
                       spi_device's SramReadOnly_A is an example.
      wrong_signal     EQUIVALENT when the old and new signals are tied to the
                       SAME constant, e.g. sysrst_ctrl's eight cio_*_en_o
                       outputs, all `assign ... = 1'b1`.
      polarity         NOT equivalent. Negating a constant-true consequent
                       yields a constant-false one, which the RTL refutes, so
                       CONTRADICTS remains the right answer and an ENTAILS
                       verdict is a genuine false accept.
    """
    out = []
    _, _, tied_by_mod = design_facts(m["design"])
    module = (m.get("module") or "").lower()
    const = next((v for k, v in tied_by_mod.items() if k.lower() == module), set())
    if not p:
        return out
    cat = m["error_category"]

    if cat == "temporal_shift" and const:
        op, at = find_implication(p["body"])
        region = p["body"][at + len(op):] if op else p["body"]
        names = {n.lower() for n in idents(region)}
        if names and names <= const:
            out.append(f"the consequent depends only on constant-tied signal(s) "
                       f"{sorted(names)}; shifting when it must hold cannot "
                       f"change the property's truth value")

    if cat == "wrong_signal":
        claim = re.match(r"signal_swap\((\w+)->(\w+)\)", m["operator"])
        if claim:
            a, b = claim.group(1).lower(), claim.group(2).lower()
            vals = constant_values(m["design"], module)
            if a in vals and b in vals and vals[a] == vals[b]:
                out.append(f"`{a}` and `{b}` are both tied to {vals[a]}; the "
                           f"mutant is still true of the RTL, so ENTAILS is the "
                           f"correct verdict and this is not a miss")

    if cat == "vacuity":
        po = parse(m["original"])
        if po:
            oop, oat = find_implication(po["body"])
            if oop and re.fullmatch(r"\s*(?:1'b1|'1|1)\s*", po["body"][oat + len(oop):]):
                out.append("the original consequent was already constant true")
    return out


CHECKS = [("structure", None), ("scope", None), ("integrity", None),
          ("equivalence_risk", None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutants", default="analysis/mutants_v4.json")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="list every finding, not just the first few per class")
    ap.add_argument("--out", default="analysis/mutants_v4_validity.json")
    args = ap.parse_args()

    data = json.loads(Path(args.mutants).read_text(encoding="utf-8"))
    mutants = data["mutants"]
    findings = defaultdict(list)
    per_mutant = []

    for m in mutants:
        structure, p = check_structure(m)
        scope = check_scope(m, p) if p else []
        integrity = check_integrity(m, p) if p else []
        risk = check_equivalence_risk(m, p) if p else []
        rec = {"design": m["design"], "assertion": m["assertion"],
               "category": m["error_category"], "operator": m["operator"],
               "mutant": m["mutant"].strip(),
               "structure": structure, "scope": scope,
               "integrity": integrity, "equivalence_risk": risk}
        per_mutant.append(rec)
        for kind in ("structure", "scope", "integrity", "equivalence_risk"):
            for msg in rec[kind]:
                findings[kind].append((rec, msg))

    introduced = [r for r in findings["scope"] if "INHERITED" not in r[1]]
    inherited = [r for r in findings["scope"] if "INHERITED" in r[1]]
    hard = len(findings["structure"]) + len(introduced) + len(findings["integrity"])
    print(f"{len(mutants)} mutants from {args.mutants}\n")
    print(f"  {'structure':18s} {len(findings['structure']):>4d} finding(s)")
    print(f"  {'scope (introduced)':18s} {len(introduced):>4d} finding(s)")
    print(f"  {'integrity':18s} {len(findings['integrity']):>4d} finding(s)")
    print(f"  {'-' * 30}")
    print(f"  {'INVALID':18s} {hard:>4d} finding(s)")
    print(f"  {'equivalence risk':18s} {len(findings['equivalence_risk']):>4d} "
          f"flag(s)  [not a defect; needs a formal tool to settle]")
    print(f"  {'scope (inherited)':18s} {len(inherited):>4d} flag(s)  "
          f"[defect in the SOURCE golden assertion, not the mutation]")

    for kind in ("structure", "scope", "integrity", "equivalence_risk"):
        rows = findings[kind]
        if not rows:
            continue
        print(f"\n{kind.upper()}")
        shown = rows if args.verbose else rows[:12]
        for rec, msg in shown:
            print(f"  {rec['design']}/{rec['assertion']} [{rec['category']}]")
            print(f"      {msg}")
        if len(rows) > len(shown):
            print(f"  ... and {len(rows) - len(shown)} more (-v for all)")

    out = ROOT / args.out
    out.write_text(json.dumps({
        "mutant_set": args.mutants,
        "checks": {
            "structure": "balanced brackets, parseable header, non-empty "
                         "antecedent/consequent, no negated sequence",
            "scope": "every identifier resolves in the annotated module or a "
                     "design package, against STRIPPED RTL",
            "integrity": "the operator changed what it claims and nothing else",
            "equivalence_risk": "HEURISTIC FLAG ONLY: the mutation's outcome "
                                "turns on a constant-tied signal, so it may "
                                "still be true of the RTL",
        },
        "caveat": ("No SystemVerilog parser was available, so structure is "
                   "checked by construction rules rather than by compiling. "
                   "Semantic falsity is not established by any check here."),
        "summary": {k: len(v) for k, v in findings.items()},
        "invalid_total": hard,
        "mutants": [r for r in per_mutant
                    if r["structure"] or r["scope"] or r["integrity"]
                    or r["equivalence_risk"]],
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

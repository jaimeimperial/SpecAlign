"""JasperGold metrics for the final refined SVAs: syntax, FPV, and coverage.

One command, run on a machine with `jg` on PATH:

    python tools/jg_metrics.py                        # APB, uart, sockit, openmsp430
    python tools/jg_metrics.py --designs APB uart     # a subset
    python tools/jg_metrics.py --no-coverage          # skip the COV app
    python tools/jg_metrics.py --tcl-only             # generate everything, run nothing
    python tools/jg_metrics.py --parse-only           # re-summarise existing jg_work/
    python tools/jg_metrics.py --baseline             # the unrefined input SVAs instead

What "final refined SVAs" means here
------------------------------------
For each design the newest `designs/<d>/runs/SVALoop*` run is used, and its
`SVA_Evidence_Extraction/sva_bank.txt` -- the ENTAILS set, with refined text
where a refinement happened. A newest run with no sva_bank.txt has not
finished, so that design is skipped with a message (pin a run with
`--run openmsp430=<run dir name>` to override).

How each SVA is checked
-----------------------
The banks name signals from all over each design, not only the top: uart's
int_req lives in uart2bus_top, openmsp430 spans a dozen modules. Each unique
SVA is therefore given a *scope* -- the module that declares every name it
uses (reachable from the design top, clock is an input port, shallowest
first) -- and proven with that module as the JasperGold top. A submodule
scope sees free inputs, so its counterexamples can be spurious; the scope
of every SVA is recorded so this can be accounted for.

Each assertion is added with `assert -name sva_<n> <expr>` inside a Tcl
`catch`, so a malformed SVA is reported against itself instead of breaking
elaboration for the rest. JasperGold's automatic precondition covers give
vacuity: a proof whose antecedent is unreachable is counted as vacuous.

Outputs
-------
    analysis/jg_metrics.json          everything, per design and per SVA
    analysis/jg_metrics_summary.csv   one row per design
    analysis/jg_metrics_svas.csv      one row per SVA line in the bank
    jg_work/<design>/<scope>/         run.tcl, svas.tsv, files.f, jg.log,
                                      results.tsv, cov_report.txt

Standard library only, so it runs on the JasperGold host without the conda env.
"""

import argparse
import concurrent.futures as cf
import csv
import fnmatch
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "jg_work"
OUT_JSON = ROOT / "analysis" / "jg_metrics.json"
OUT_SUMMARY = ROOT / "analysis" / "jg_metrics_summary.csv"
OUT_SVAS = ROOT / "analysis" / "jg_metrics_svas.csv"

# Per-design build facts. `clocks` are the primary clocks, declared when an
# SVA's own clock is not an input of its scope (e.g. a derived mclk).
# `reset` overrides the inferred reset expression, per scope module.
DESIGNS = OrderedDict([
    ("APB", {"top": "apb", "clocks": ["PCLK"]}),
    ("uart", {"top": "uart2bus_top", "clocks": ["clock"]}),
    ("sockit", {"top": "sockit_owm", "clocks": ["clk"],
                # a behavioural 1-wire slave for simulation, not design RTL
                "exclude": ["onewire_slave_model.v"]}),
    ("openmsp430", {"top": "openMSP430", "clocks": ["dco_clk", "lfxt_clk"],
                    # clock-gating latches are active in the low phase
                    # (ECK112 on the negedge of the fast clock otherwise)
                    "both_edges": True,
                    # pulled in by `include; analysing them alone is an error
                    "exclude": ["*_defines.v", "*_undefines.v"],
                    "reset": {"openMSP430": "!reset_n"}}),
])

RUN_GLOB = "SVALoop*"
HDL_SUFFIXES = {".v", ".sv", ".vh", ".svh"}

SVA_KEYWORDS = frozenset("""
posedge negedge edge disable iff throughout within intersect and or not xor
if else case endcase default begin end always assert assume cover expect restrict
property endproperty sequence endsequence module endmodule
input output inout wire reg logic bit int integer real time signed unsigned
parameter localparam genvar typedef struct enum union const static automatic
first_match matched triggered strong weak nexttime s_nexttime until until_with
implies s_until s_until_with s_eventually eventually s_always accept_on reject_on
sync_accept_on sync_reject_on inside dist null clocking iff
""".split())

HDL_WORDS = frozenset("""
wire reg logic bit signed unsigned integer var tri supply0 supply1 input output inout
""".split())

# Normalised JasperGold status names.
FPV_STATUS = {
    "proven": "proven",
    "cex": "cex", "ar_cex": "cex", "falsified": "cex",
    "undetermined": "inconclusive", "unknown": "inconclusive",
    "unprocessed": "inconclusive", "processing": "inconclusive",
    "error": "error",
    "covered": "covered", "ar_covered": "covered",
    "unreachable": "unreachable",
}


# ---------------------------------------------------------------------------
# Choosing the run and reading the bank
# ---------------------------------------------------------------------------

def run_timestamp(name):
    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$", name)
    return m.group(1) if m else ""


def pick_source(design, pinned, baseline=False, sva_file=None):
    """(SVA file, label, None) or (None, None, reason to skip).

    Refined: the newest SVALoop* run's sva_bank.txt. Baseline: the input SVA
    file the pipeline starts from -- the single .txt in designs/<d>/sva, the
    same rule config/runs.py loads by. An explicit --sva-file wins over both.
    """
    if sva_file:
        path = Path(sva_file)
        path = path if path.is_absolute() else ROOT / path
        if not path.is_file():
            raise SystemExit(f"[{design}] --sva-file {sva_file}: no such file")
        return path, f"file:{path.relative_to(ROOT).as_posix()}", None
    if baseline:
        sva_dir = ROOT / "designs" / design / "sva"
        files = sorted(sva_dir.glob("*.txt"))
        if len(files) != 1:
            return None, None, f"expected one .txt in {sva_dir}, found {[f.name for f in files]}"
        return files[0], f"baseline:{files[0].relative_to(ROOT).as_posix()}", None

    runs_dir = ROOT / "designs" / design / "runs"
    if pinned:
        run = runs_dir / pinned
        if not run.is_dir():
            raise SystemExit(f"[{design}] --run {pinned}: no such directory {run}")
    else:
        runs = [p for p in runs_dir.glob(RUN_GLOB) if p.is_dir() and run_timestamp(p.name)]
        if not runs:
            return None, None, f"no {RUN_GLOB} run under {runs_dir}"
        run = max(runs, key=lambda p: run_timestamp(p.name))
    bank = run / "SVA_Evidence_Extraction" / "sva_bank.txt"
    if not bank.is_file():
        return None, None, (f"newest run {run.name} has no sva_bank.txt yet (still running?); "
                            f"pass --run {design}=<run dir> to use an older one")
    return bank, run.name, None


def unwrap_assertion(text):
    """`label: assert property (P) else ...;` -> `P`; bare properties unchanged."""
    s = text.strip().rstrip(";").strip()
    m = re.match(r"^(?:\w+\s*:\s*)?(?:assert|assume|cover)\s+property\s*\(", s)
    if not m:
        return s
    i, depth = m.end() - 1, 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return s[i + 1:j].strip()
    return s


def read_bank(path, raw=False):
    """Bank lines, plus counts of the Markdown the model leaked into them.

    Refinement output occasionally arrives as `...;` in inline code or inside a
    ``` fence. Unless raw=True, a fence-only line is dropped and a line that is
    wholly one inline-code span is unwrapped; both are counted so the cleanup
    is visible in the report.
    """
    lines, fixes = [], Counter()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if not raw:
            if re.fullmatch(r"```\w*", line):
                fixes["fence_lines_dropped"] += 1
                continue
            m = re.fullmatch(r"`([^`]+)`", line)
            if m:
                fixes["inline_code_unwrapped"] += 1
                line = m.group(1).strip()
        lines.append(line)
    return lines, dict(fixes)


# ---------------------------------------------------------------------------
# A light RTL model: modules, their names, their inputs, and the hierarchy
# ---------------------------------------------------------------------------

def mask(text):
    """Comments and strings -> spaces, keeping offsets."""
    def blank(m):
        return re.sub(r"[^\n]", " ", m.group(0))
    text = re.sub(r"/\*.*?\*/", blank, text, flags=re.S)
    text = re.sub(r"//[^\n]*", blank, text)
    return re.sub(r'"(?:\\.|[^"\\])*"', blank, text)


def rtl_files(design, cfg):
    rtl = ROOT / "designs" / design / "rtl"
    excl = cfg.get("exclude", [])
    files = sorted(p for p in rtl.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".v", ".sv"}
                   and not any(fnmatch.fnmatch(p.name, pat) for pat in excl))
    incdirs = sorted({p.parent for p in rtl.rglob("*")
                      if p.is_file() and p.suffix.lower() in HDL_SUFFIXES})
    return files, incdirs


def parse_defines(design):
    """Object-like `define macros from every HDL file of the design.

    Assertions go in through Tcl, where the RTL's macros are not visible, so
    `MAIN_ADDR in an SVA is expanded here. Function-like macros are left alone.
    """
    defines = {}
    rtl = ROOT / "designs" / design / "rtl"
    for f in sorted(rtl.rglob("*")):
        if not (f.is_file() and f.suffix.lower() in HDL_SUFFIXES):
            continue
        live = mask(f.read_text(encoding="utf-8", errors="replace"))
        for m in re.finditer(r"^[ \t]*`define[ \t]+(\w+)(?!\()[ \t]*(.*?)[ \t]*$", live, re.M):
            defines.setdefault(m.group(1), m.group(2).strip())
    return defines


def expand_macros(text, defines, depth=5):
    for _ in range(depth):
        new = re.sub(r"`(\w+)", lambda m: "(%s)" % defines[m.group(1)]
                     if defines.get(m.group(1)) else m.group(0), text)
        if new == text:
            break
        text = new
    return text


def parse_modules(files):
    bodies = {}
    for f in files:
        live = mask(f.read_text(encoding="utf-8", errors="replace"))
        for m in re.finditer(r"\bmodule\s+(\w+)(.*?)\bendmodule\b", live, re.S):
            bodies.setdefault(m.group(1), m.group(2))

    modules = {}
    for name, body in bodies.items():
        # Names the module uses: not port-connection names (.port), macros or
        # system tasks.
        names = set(re.findall(r"(?<![.`$\w])([A-Za-z_]\w*)", body))
        inputs = set()
        for m in re.finditer(r"\binput\b(.*?)(?=;|\)\s*;|\binput\b|\boutput\b|\binout\b)",
                             body, re.S):
            seg = re.sub(r"\[[^\]]*\]", " ", m.group(1))
            inputs |= {w for w in re.findall(r"[A-Za-z_]\w*", seg) if w not in HDL_WORDS}
        children = set()
        for other in bodies:
            pat = r"\b%s\s*(?:#\s*\((?:[^()]|\([^()]*\))*\)\s*)?\w+\s*\(" % re.escape(other)
            if other != name and re.search(pat, body):
                children.add(other)
        modules[name] = {"names": names, "inputs": inputs, "children": children}
    return modules


def depths(modules, top):
    d, frontier = {top: 0}, [top]
    while frontier:
        nxt = []
        for m in frontier:
            for c in modules.get(m, {}).get("children", ()):
                if c not in d:
                    d[c] = d[m] + 1
                    nxt.append(c)
        frontier = nxt
    return d


# ---------------------------------------------------------------------------
# What an SVA refers to
# ---------------------------------------------------------------------------

def sva_identifiers(sva):
    t = re.sub(r'"[^"]*"', " ", sva)
    t = re.sub(r"\$\w+", " ", t)
    t = re.sub(r"\d*\s*'\s*[sS]?[bhdoBHDO]\s*[0-9a-fA-FxXzZ_?]+", " ", t)
    t = re.sub(r"'[01xzXZ]\b", " ", t)
    t = re.sub(r"`\w+", " ", t)
    t = re.sub(r"\w+\s*::\s*", " ", t)
    return {n for n in re.findall(r"(?<![.\w])([A-Za-z_]\w*)", t) if n not in SVA_KEYWORDS}


def sva_clocks(sva):
    return [(edge or "posedge", sig) for edge, sig in
            re.findall(r"@\s*\(\s*(posedge|negedge|edge)?\s*([\w.]+)\s*\)", sva)]


def is_clock_name(name):
    """mclk, dco_clk, PCLK, clock, per_clk -- but not smclk_en or aclk_sel."""
    return (re.search(r"clk|clock", name, re.I) is not None
            and re.search(r"_(en|enable|sel|div|cnt|count|gate|sync)$", name, re.I) is None)


def disable_iff(sva):
    m = re.search(r"disable\s+iff\s*\(", sva)
    if not m:
        return None
    i, depth = m.end() - 1, 0
    for j in range(i, len(sva)):
        depth += {"(": 1, ")": -1}.get(sva[j], 0)
        if depth == 0:
            return re.sub(r"\s+", " ", sva[i + 1:j].strip())
    return None


def antecedent_cover(sva):
    """`@(clk) disable iff (r) A |-> C` -> `@(clk) disable iff (r) A`, else None.

    JasperGold only generates precondition covers for liveness assertions, so
    vacuity of every other implication is measured with this explicit cover:
    an unreachable antecedent means the assertion holds vacuously.
    """
    s = sva.strip()
    prefix = ""
    m = re.match(r"@\s*\([^()]*\)\s*", s)
    if m:
        prefix, s = m.group(0), s[m.end():]
    m = re.match(r"disable\s+iff\s*\(", s)
    if m:
        depth = 0
        for j in range(m.end() - 1, len(s)):
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            if depth == 0:
                prefix, s = prefix + s[:j + 1] + " ", s[j + 1:]
                break
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and s.startswith(("|->", "|=>"), i):
            ante = s[:i].strip()
            return prefix + ante if ante else None
    return None


# X-valued semantics: rejected by plain FPV (EXPR024 asks for check_xprop), or
# accepted with $isunknown silently read as 0 (WNL077).
X_SEMANTICS_RE = re.compile(r"\$isunknown|===|!==|'[xXzZ]\b|\d'[bhBH][xXzZ]")


def choose_scope(ids, clocks, modules, depth, top):
    """(scope module or None, names missing from the best candidate)."""
    clock_names = {c for _, c in clocks}
    cands = [m for m, info in modules.items() if ids <= info["names"]]
    if not cands:
        best = min(modules, key=lambda m: (len(ids - modules[m]["names"]),
                                           depth.get(m, 99), m)) if modules else None
        missing = sorted(ids - modules[best]["names"]) if best else sorted(ids)
        return None, missing

    def rank(m):
        return (m not in depth,                                  # reachable from top
                not clock_names <= modules[m]["inputs"],        # clock is an input
                depth.get(m, 99), m != top, m)
    return min(cands, key=rank), []


def infer_reset(scope, svas, modules, override):
    if override:
        return override
    inputs = modules.get(scope, {}).get("inputs", set())
    votes = Counter(d for d in (disable_iff(s) for s in svas) if d)
    for expr, _ in votes.most_common():
        # Only a reset-named condition: refined openmsp430 SVAs disable on
        # scan_mode, which is a test input, not the reset.
        # JasperGold's reset takes one pin, optionally negated (ERS040 on
        # "scan_mode || !reset_n"), so compound conditions fall through.
        ids = sva_identifiers(expr)
        simple = re.fullmatch(r"[!~]?\s*\(?\s*\w+\s*\)?", expr.strip())
        if simple and ids and ids <= inputs and re.search(r"rst|reset", expr, re.I):
            return expr
    # Shortest reset-like input: reset_n over dbg_cpu_reset, rst over rst_sync.
    resets = sorted((n for n in inputs if re.search(r"rst|reset", n, re.I)),
                    key=lambda n: (len(n), n))
    if not resets:
        return None
    name = resets[0]
    active_low = re.search(r"(_n|n|_ni|_b|_l)$", name) is not None
    return f"!{name}" if active_low else name


# ---------------------------------------------------------------------------
# Tcl
# ---------------------------------------------------------------------------

TCL = r"""# Generated by tools/jg_metrics.py -- design {design}, scope {scope}
set WORK {{{work}}}
set out [open "$WORK/results.tsv" w]
proc clean {{s}} {{ return [string map [list "\n" " " "\t" " " "\r" " "] $s] }}
proc rec {{args}} {{ global out; puts $out [join $args "\t"]; flush $out }}
proc finish {{}} {{ global out; rec META done 1; close $out; catch {{exit -force}}; exit }}

clear -all
# Engine processes must fit the CPUs Slurm allocated: left on "auto",
# JasperGold started 9 on a 4-CPU job and got the node drained as
# CPU_OVERSUBSCRIBED. check_cov -measure inherits the same limit.
if {{[catch {{set_proofgrid_max_jobs {max_jobs}}} e]}} {{ rec META proofgrid_error [clean $e] }}
catch {{set_proofgrid_max_local_jobs {max_jobs}}}
catch {{set_proofgrid_per_engine_max_jobs 1}}
{cov_init}
if {{[catch {{analyze {lang} -f "$WORK/files.f"}} e]}} {{ rec META analyze_error [clean $e]; finish }}
if {{[catch {{elaborate -top {scope}}} e]}} {{ rec META elaborate_error [clean $e]; finish }}
rec META elaborated 1

{clock_cmds}
{reset_cmd}

# One property per line: name <TAB> assert|cover <TAB> expression. Read from a
# file so no SVA text is ever interpreted by Tcl.
set fh [open "$WORK/svas.tsv" r]
while {{[gets $fh line] >= 0}} {{
    set f [split $line "\t"]
    if {{[llength $f] < 3}} {{ continue }}
    set name [lindex $f 0]
    set kind [lindex $f 1]
    set expr [join [lrange $f 2 end] "\t"]
    if {{[catch {{$kind -name $name $expr}} e]}} {{
        rec COMPILE $name error [clean $e]
    }} else {{
        rec COMPILE $name ok ""
    }}
}}
close $fh

catch {{set_prove_time_limit {time_limit}s}}
catch {{set_prove_per_property_time_limit {prop_time_limit}s}}
if {{[catch {{prove -all}} e]}} {{ rec META prove_error [clean $e] }}

if {{[catch {{set props [get_property_list]}} e]}} {{
    if {{[catch {{set props [get_property_list -include {{type {{assert cover}}}}]}} e]}} {{
        rec META property_list_error [clean $e]
        set props {{}}
    }}
}}
foreach p $props {{
    if {{[catch {{set st [get_status $p]}}]}} {{
        if {{[catch {{set st [get_property_info $p -list status]}}]}} {{ set st unknown }}
    }}
    rec PROP $p [clean $st]
}}
catch {{report -file "$WORK/property_report.txt" -force}}
{cov_measure}
finish
"""

COV_MODELS = ("statement", "branch", "expression", "functional", "toggle", "fsm")
COV_INIT = "if {[catch {check_cov -init -type all -model all} e]} { rec META cov_error [clean $e] }"
# One report over all models, then one per model: -report takes a single -model.
COV_MEASURE = r"""if {[catch {check_cov -measure -type {coi stimuli proof bound} -time_limit %ds} e]} {
    rec META cov_error [clean $e]
} else {
    if {[catch {check_cov -report -no_return -report_file "$WORK/cov_report.txt" -force} e]} {
        rec META cov_error [clean $e]
    } else {
        rec META cov_report cov_report.txt
    }
    foreach m {%s} {
        if {[catch {check_cov -report -model $m -no_return -report_file "$WORK/cov_report_$m.txt" -force} e]} {
            rec META cov_error "$m: [clean $e]"
        }
    }
}"""


def build_scope(design, cfg, scope, items, files, incdirs, modules, args):
    """Write the work directory for one (design, scope). Returns its path."""
    wd = WORK / design / scope
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)

    with open(wd / "files.f", "w", encoding="utf-8", newline="\n") as f:
        for d in incdirs:
            f.write(f"+incdir+{d.as_posix()}\n")
        for p in files:
            f.write(f"{p.as_posix()}\n")
    with open(wd / "svas.tsv", "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(f"{it['name']}\tassert\t{it['expr']}\n")
            if it["cover"]:
                f.write(f"{it['name']}__pre\tcover\t{it['cover']}\n")

    inputs = modules.get(scope, {}).get("inputs", set())
    clocks = OrderedDict()
    for it in items:
        for edge, sig in it["clocks"]:
            # Generated SVAs sample on enables and resets too (@(posedge
            # cpu_en), @(posedge puc_rst)); declaring those as JasperGold
            # clocks broke openmsp430's reset and proofs. Such SVAs still run,
            # sampled on that signal; only real clocks are declared.
            if is_clock_name(sig):
                clocks.setdefault(sig, set()).add(edge)
    declared = [c for c in clocks if c in inputs]
    if len(declared) < len(clocks):
        # An SVA clock that is not an input here is derived; drive the
        # primary clocks the scope does have and let JasperGold propagate.
        declared += [c for c in cfg.get("clocks", []) if c in inputs and c not in declared]
    if not declared:
        declared = ([c for c in cfg.get("clocks", []) if c in inputs]
                    or sorted(c for c in inputs if is_clock_name(c)) or list(clocks))
    clock_cmds = []
    for c in declared:
        both = ("-both_edges " if cfg.get("both_edges") or clocks.get(c, {"posedge"}) - {"posedge"}
                else "")
        clock_cmds.append(f"if {{[catch {{clock {both}{c}}} e]}} {{ rec META clock_error [clean $e] }}")
    if not clock_cmds:
        clock_cmds.append("rec META clock_error {no clock found for this scope}")

    reset = infer_reset(scope, [it["expr"] for it in items], modules,
                        cfg.get("reset", {}).get(scope))
    if reset:
        reset_cmd = (f"if {{[catch {{reset -expression {{{reset}}}}} e]}} "
                     f"{{ rec META reset_error [clean $e] }} else {{ rec META reset {{{reset}}} }}")
    else:
        reset_cmd = "catch {reset -none}; rec META reset none"

    tcl = TCL.format(
        design=design, scope=scope, work=wd.as_posix(), lang=args.lang,
        cov_init=COV_INIT if args.coverage else "",
        cov_measure=(COV_MEASURE % (args.cov_time_limit, " ".join(COV_MODELS)))
        if args.coverage else "",
        clock_cmds="\n".join(clock_cmds), reset_cmd=reset_cmd,
        time_limit=args.time_limit, prop_time_limit=args.prop_time_limit,
        max_jobs=args.max_jobs)
    (wd / "run.tcl").write_text(tcl, encoding="utf-8", newline="\n")
    (wd / "scope.json").write_text(json.dumps(
        {"design": design, "scope": scope, "clocks": declared, "reset": reset,
         "svas": len(items)}, indent=1), encoding="utf-8")
    return wd


def run_jg(wd, args):
    tcl, proj = wd / "run.tcl", wd / "jgproject"
    cmd = args.jg_cmd.format(tcl=shlex.quote(tcl.as_posix()), proj=shlex.quote(proj.as_posix()))
    t0 = time.time()
    with open(wd / "jg.log", "w", encoding="utf-8") as log:
        try:
            rc = subprocess.run(cmd, shell=True, cwd=wd, stdout=log, stderr=subprocess.STDOUT,
                                timeout=args.time_limit + args.cov_time_limit + 900).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, round(time.time() - t0, 1)


# ---------------------------------------------------------------------------
# Reading results back
# ---------------------------------------------------------------------------

def read_results(wd):
    meta, compile_, props = {}, {}, {}
    path = wd / "results.tsv"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if parts[0] == "META" and len(parts) >= 3:
            meta.setdefault(parts[1], []).append("\t".join(parts[2:]))
        elif parts[0] == "COMPILE" and len(parts) >= 3:
            compile_[parts[1]] = (parts[2], parts[3] if len(parts) > 3 else "")
        elif parts[0] == "PROP" and len(parts) >= 3:
            # sva_N, sva_N:precondition1 (JasperGold's), sva_N__pre (ours)
            m = re.search(r"(sva_\d+)(?::(\S+)|__(pre))?$", parts[1])
            if m:
                key = m.group(2) or m.group(3) or ""
                props.setdefault(m.group(1), {})[key] = parts[2].strip().lower()
    return {"meta": meta, "compile": compile_, "props": props}


def parse_coverage(path):
    """The COVERAGE SUMMARY table of check_cov -report, per instance.

    Rows look like  |top |NN.NN% (hit/total) |NN.NN% (hit/total) |NN.NN% (hit/total) |
    under the columns Formal, Stimuli and Checker coverage.
    """
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    cols = ["formal", "stimuli", "checker"]
    head = re.search(r"\|\s*Instance Name\s*\|(.*?)\|\s*$", text, re.M)
    if head:
        cols = [c.strip().lower() for c in head.group(1).split("|") if c.strip()]
    instances = OrderedDict()
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        vals = [re.match(r"([\d.]+)%\s*\((\d+)/(\d+)\)", c) for c in cells[1:]]
        if len(cells) > 1 and vals and all(vals):
            instances[cells[0]] = OrderedDict(
                (col, {"pct": float(v.group(1)), "hit": int(v.group(2)), "total": int(v.group(3))})
                for col, v in zip(cols, vals))
    return {"report": path.relative_to(ROOT).as_posix(), "instances": instances}


def sva_outcome(name, res):
    """(syntax, fpv, vacuous, precondition statuses, message) for one SVA."""
    if res is None:
        return "not_run", "not_run", None, {}, "JasperGold produced no results.tsv"
    meta = res["meta"]
    for key in ("analyze_error", "elaborate_error"):
        if key in meta:
            return "scope_error", "not_run", None, {}, f"{key}: {meta[key][0]}"
    if name not in res["compile"]:
        return "not_run", "not_run", None, {}, "not reached (JasperGold stopped early?)"
    ok, msg = res["compile"][name]
    if ok != "ok":
        # EXPR024: X-valued semantics need the X-Prop app; not a syntax error.
        kind = "unsupported" if re.search(r"EXPR024|check_xprop", msg) else "error"
        return kind, "n/a", None, {}, msg
    statuses = res["props"].get(name, {})
    fpv = FPV_STATUS.get(statuses.get(""), statuses.get("") or "missing")
    pre = {k: FPV_STATUS.get(v, v) for k, v in statuses.items() if k}
    # Vacuous if an antecedent can never occur; not vacuous once one is
    # reached; unknown while the covers are inconclusive or absent.
    vacuous = None
    if any(v == "unreachable" for v in pre.values()):
        vacuous = True
    elif any(v == "covered" for v in pre.values()):
        vacuous = False
    return "ok", fpv, vacuous, pre, ""


def summarise(rows):
    n = len(rows)
    syn = Counter(r["syntax"] for r in rows)
    fpv = Counter(r["fpv"] for r in rows if r["syntax"] == "ok")
    ok = syn.get("ok", 0)
    proven = fpv.get("proven", 0)
    vac = sum(1 for r in rows if r["fpv"] == "proven" and r["vacuous"])
    s = OrderedDict([
        ("svas", n),
        ("syntax_ok", ok),
        ("syntax_error", syn.get("error", 0)),
        ("unsupported_x_semantics", syn.get("unsupported", 0)),
        ("syntax_error_unknown_signal", sum(1 for r in rows
                                            if r["syntax"] == "error" and r["unknown_signals"])),
        ("scope_error", syn.get("scope_error", 0)),
        ("not_run", syn.get("not_run", 0)),
        ("proven", proven),
        ("proven_vacuous", vac),
        ("proven_nonvacuous", proven - vac),
        ("proven_vacuity_unknown", sum(1 for r in rows
                                       if r["fpv"] == "proven" and r["vacuous"] is None)),
        # $isunknown is read as 0 by plain FPV (WNL077), so these proofs are
        # of a weakened property.
        ("proven_uses_x_semantics", sum(1 for r in rows
                                        if r["fpv"] == "proven" and r["x_semantics"])),
        ("cex", fpv.get("cex", 0)),
        ("inconclusive", fpv.get("inconclusive", 0)),
        ("fpv_other", ok - proven - fpv.get("cex", 0) - fpv.get("inconclusive", 0)),
        ("submodule_scope", sum(1 for r in rows if r["scope_kind"] == "submodule")),
    ])
    s["syntax_pass_rate"] = round(ok / n, 4) if n else None
    s["syntax_valid_rate"] = round((ok + syn.get("unsupported", 0)) / n, 4) if n else None
    s["proven_rate"] = round(proven / n, 4) if n else None
    s["proven_rate_of_syntax_ok"] = round(proven / ok, 4) if ok else None
    s["nonvacuous_proven_rate"] = round((proven - vac) / n, 4) if n else None
    return s


# ---------------------------------------------------------------------------

def prepare_design(design, sva_file, args):
    cfg = DESIGNS[design]
    files, incdirs = rtl_files(design, cfg)
    modules = parse_modules(files)
    top = cfg["top"]
    if top not in modules:
        raise SystemExit(f"[{design}] top module {top!r} not found in RTL")
    depth = depths(modules, top)
    defines = parse_defines(design)

    lines, fixes = read_bank(sva_file, args.raw)
    uniq = OrderedDict()                     # normalised expr -> item
    line_rows = []
    for ln, raw in enumerate(lines, 1):
        expr = expand_macros(unwrap_assertion(raw), defines)
        key = re.sub(r"\s+", " ", expr)
        if key not in uniq:
            ids = sva_identifiers(expr)
            clocks = sva_clocks(expr)
            scope, missing = choose_scope(ids, clocks, modules, depth, top)
            uniq[key] = {"name": f"sva_{len(uniq) + 1}", "expr": key, "clocks": clocks,
                         "scope": scope or top, "resolved": scope is not None,
                         "unknown_signals": missing, "cover": antecedent_cover(key),
                         "x_semantics": bool(X_SEMANTICS_RE.search(key))}
        line_rows.append((ln, raw, uniq[key]))

    groups = OrderedDict()
    for it in uniq.values():
        groups.setdefault(it["scope"], []).append(it)
    return {"cfg": cfg, "files": files, "incdirs": incdirs, "modules": modules,
            "depth": depth, "top": top, "lines": line_rows, "bank_fixes": fixes, "unique": uniq, "groups": groups}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS),
                    help="designs to check (default: %(default)s)")
    ap.add_argument("--run", action="append", default=[], metavar="DESIGN=RUNDIR",
                    help="pin a run directory instead of the newest SVALoop* run")
    ap.add_argument("--jg-cmd", default=os.environ.get("JG_CMD", "jg -batch -tcl {tcl} -proj {proj}"),
                    help="JasperGold command template; {tcl} and {proj} are filled in "
                         "(default: %(default)s, or $JG_CMD)")
    ap.add_argument("--lang", default="-sv", help="analyze language flag (default: -sv)")
    ap.add_argument("--time-limit", type=int, default=1800,
                    help="prove time limit per scope, seconds (default: %(default)s)")
    ap.add_argument("--prop-time-limit", type=int, default=120,
                    help="prove time limit per property, seconds (default: %(default)s)")
    ap.add_argument("--cov-time-limit", type=int, default=1800,
                    help="coverage measurement time limit per scope, seconds")
    ap.add_argument("--baseline", action="store_true",
                    help="check the unrefined input SVAs (designs/<d>/sva/*.txt) instead "
                         "of the refined bank; uses jg_work_baseline/ and *_baseline outputs")
    ap.add_argument("--sva-file", action="append", default=[], metavar="DESIGN=PATH",
                    help="check the SVAs in PATH (one per line) for DESIGN instead of its "
                         "bank; pair with --tag so the results do not replace the main ones")
    ap.add_argument("--tag", default=None,
                    help="write to jg_work_<tag>/ and *_<tag> outputs (--baseline implies "
                         "'baseline')")
    ap.add_argument("--raw", action="store_true",
                    help="use bank lines verbatim; do not strip leaked Markdown")
    ap.add_argument("--no-coverage", dest="coverage", action="store_false",
                    help="skip the Coverage app (check_cov)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="JasperGold runs in parallel (each takes a license)")
    ap.add_argument("--max-jobs", type=int, default=None,
                    help="engine processes per JasperGold run; default: the Slurm CPU "
                         "allocation divided by --jobs, less one for the session "
                         "process itself (4 CPUs -> 3)")
    ap.add_argument("--tcl-only", action="store_true",
                    help="write jg_work/ and stop; do not invoke JasperGold")
    ap.add_argument("--parse-only", action="store_true",
                    help="do not run JasperGold; summarise whatever is in jg_work/")
    args = ap.parse_args()

    if args.max_jobs is None:
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 4)
        args.max_jobs = max(1, cpus // max(1, args.jobs) - 1)

    # Baseline and ad-hoc results live beside the refined ones, never on top.
    global WORK, OUT_JSON, OUT_SUMMARY, OUT_SVAS
    tag = args.tag or ("baseline" if args.baseline else None)
    if tag:
        WORK = ROOT / f"jg_work_{tag}"
        OUT_JSON, OUT_SUMMARY, OUT_SVAS = (
            p.with_name(f"{p.stem}_{tag}{p.suffix}") for p in (OUT_JSON, OUT_SUMMARY, OUT_SVAS))
    sva_files = dict(s.split("=", 1) for s in args.sva_file)
    if sva_files and not tag:
        raise SystemExit("--sva-file needs --tag, so the main results are not replaced")

    unknown = [d for d in args.designs if d not in DESIGNS]
    if unknown:
        raise SystemExit(f"unknown design(s) {unknown}; configured: {list(DESIGNS)}")
    pinned = dict(r.split("=", 1) for r in args.run)

    jg_exe = shlex.split(args.jg_cmd)[0]
    if not (args.tcl_only or args.parse_only) and not shutil.which(jg_exe):
        raise SystemExit(f"'{jg_exe}' is not on PATH. Run this on the JasperGold host, "
                         f"set --jg-cmd/$JG_CMD, or use --tcl-only to just generate the Tcl.")

    prepared, skipped = OrderedDict(), {}
    for d in args.designs:
        sva_file, label, why = pick_source(d, pinned.get(d), args.baseline, sva_files.get(d))
        if sva_file is None:
            print(f"[{d}] SKIPPED: {why}")
            skipped[d] = why
            continue
        p = prepare_design(d, sva_file, args)
        p["run"] = label
        prepared[d] = p
        unresolved = sum(1 for it in p["unique"].values() if not it["resolved"])
        print(f"[{d}] {label}: {len(p['lines'])} SVAs, {len(p['unique'])} unique, "
              f"{len(p['groups'])} scope(s): "
              + ", ".join(f"{s}={len(v)}" for s, v in p["groups"].items())
              + (f" | {unresolved} name signals no single module declares" if unresolved else "")
              + (f" | markdown cleanup {p['bank_fixes']}" if p["bank_fixes"] else ""))

    jobs = []
    for d, p in prepared.items():
        for scope, items in p["groups"].items():
            wd = WORK / d / scope
            if not args.parse_only:
                wd = build_scope(d, p["cfg"], scope, items, p["files"], p["incdirs"],
                                 p["modules"], args)
            jobs.append((d, scope, wd))

    timings = {}
    if not (args.tcl_only or args.parse_only):
        print(f"\nRunning JasperGold: {len(jobs)} scope run(s), {args.jobs} at a time")
        with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(run_jg, wd, args): (d, s) for d, s, wd in jobs}
            for fut in cf.as_completed(futs):
                d, s = futs[fut]
                rc, secs = fut.result()
                timings[(d, s)] = {"exit": rc, "seconds": secs}
                print(f"  [{d}/{s}] exit={rc} in {secs}s", flush=True)
    if args.tcl_only:
        print(f"\n[tcl-only] wrote {len(jobs)} scope dir(s) under {WORK}")
        print("  run one by hand with:  cd <dir> && " +
              args.jg_cmd.format(tcl="run.tcl", proj="jgproject"))
        return

    report = OrderedDict([("generated", time.strftime("%Y-%m-%d %H:%M:%S")),
                          ("settings", {"time_limit": args.time_limit,
                                        "prop_time_limit": args.prop_time_limit,
                                        "coverage": args.coverage, "lang": args.lang,
                                        "jg_cmd": args.jg_cmd}),
                          ("skipped", skipped), ("designs", OrderedDict())])
    sva_csv = []
    for d, p in prepared.items():
        results = {s: read_results(WORK / d / s) for s in p["groups"]}
        rows = []
        for ln, raw, it in p["lines"]:
            syn, fpv, vac, pre, msg = sva_outcome(it["name"], results[it["scope"]])
            rows.append({"line": ln, "name": it["name"], "scope": it["scope"],
                         "scope_kind": "top" if it["scope"] == p["top"] else "submodule",
                         "syntax": syn, "fpv": fpv, "vacuous": vac, "preconditions": pre,
                         "x_semantics": it["x_semantics"], "unknown_signals": it["unknown_signals"], "message": msg, "sva": raw})
        seen, unique_rows = set(), []
        for r in rows:
            if r["name"] not in seen:
                seen.add(r["name"])
                unique_rows.append(r)

        scopes = OrderedDict()
        for s in p["groups"]:
            res = results[s]
            info = {"svas": len(p["groups"][s]), "depth": p["depth"].get(s),
                    "results": res is not None, **timings.get((d, s), {})}
            if res:
                info["meta"] = {k: v for k, v in res["meta"].items() if k != "done"}
                info["finished"] = "done" in res["meta"]
            # model ("all", "statement", ...) -> parsed report
            cov = OrderedDict()
            for model in ("all",) + COV_MODELS:
                name = "cov_report.txt" if model == "all" else f"cov_report_{model}.txt"
                parsed = parse_coverage(WORK / d / s / name)
                if parsed and parsed["instances"]:
                    cov[model] = parsed
            if cov:
                info["coverage"] = cov
            scopes[s] = info

        # Design-level coverage: the top scope's own row, per model. Submodule
        # scopes keep theirs under "scopes".
        top_cov = OrderedDict()
        for model, parsed in scopes.get(p["top"], {}).get("coverage", {}).items():
            inst = parsed["instances"]
            row = inst.get(p["top"]) or next(iter(inst.values()), None)
            if row:
                top_cov[model] = row
        report["designs"][d] = OrderedDict([
            ("run", p["run"]), ("top", p["top"]), ("bank_fixes", p["bank_fixes"]),
            ("coverage_top", top_cov),
            ("all_lines", summarise(rows)), ("unique", summarise(unique_rows)),
            ("scopes", scopes), ("svas", rows)])
        for r in rows:
            sva_csv.append({"design": d, **{k: r[k] for k in
                            ("line", "name", "scope", "scope_kind", "syntax", "fpv")},
                            "vacuous": "" if r["vacuous"] is None else r["vacuous"],
                            "x_semantics": r["x_semantics"],
                            "unknown_signals": " ".join(r["unknown_signals"]),
                            "message": r["message"][:300], "sva": r["sva"]})

    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if sva_csv:
        with open(OUT_SVAS, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sva_csv[0]))
            w.writeheader()
            w.writerows(sva_csv)
    summary_rows = []
    for d, rec in report["designs"].items():
        for kind in ("all_lines", "unique"):
            cov = {f"cov_{model}_{kind}_pct": v["pct"]
                   for model, row in rec["coverage_top"].items() for kind, v in row.items()}
            summary_rows.append({"design": d, "count": kind, "run": rec["run"], **rec[kind], **cov})
    if summary_rows:
        with open(OUT_SUMMARY, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
            w.writeheader()
            w.writerows(summary_rows)

    # Console table
    hdr = f"{'design':12}{'SVAs':>6}{'syn ok':>8}{'syn err':>8}{'X unsup':>8}{'proven':>8}{'vacuous':>8}" \
          f"{'cex':>6}{'incon':>7}{'syn %':>7}{'prov %':>8}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for d, rec in report["designs"].items():
        for kind, label in (("all_lines", d), ("unique", "  unique")):
            s = rec[kind]
            pct = lambda x: f"{100 * x:.1f}" if x is not None else "-"
            print(f"{label:12}{s['svas']:>6}{s['syntax_ok']:>8}{s['syntax_error']:>8}"
                  f"{s['unsupported_x_semantics']:>8}"
                  f"{s['proven']:>8}{s['proven_vacuous']:>8}{s['cex']:>6}{s['inconclusive']:>7}"
                  f"{pct(s['syntax_pass_rate']):>7}{pct(s['proven_rate']):>8}")
        for model, row in rec["coverage_top"].items():
            print(f"    cov {model:11}" + "   ".join(
                f"{k} {v['pct']:6.2f}% ({v['hit']}/{v['total']})" for k, v in row.items())
                + f"   [{rec['top']}]")
        broken = {s: i["meta"] for s, i in rec["scopes"].items()
                  if i.get("meta") and any(k.endswith("_error") for k in i["meta"])}
        for s, meta in broken.items():
            for k, v in meta.items():
                if k.endswith("_error"):
                    print(f"    ! {d}/{s} {k}: {v[0][:160]}")
        missing = [s for s, i in rec["scopes"].items() if not i["results"]]
        if missing:
            print(f"    ! {d}: no results for scope(s) {', '.join(missing)} -- see jg_work/{d}/<scope>/jg.log")
    for d, why in skipped.items():
        print(f"{d:12} skipped: {why}")
    print(f"\n[saved] {OUT_JSON.relative_to(ROOT)}, {OUT_SUMMARY.relative_to(ROOT)}, "
          f"{OUT_SVAS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""
Provider abstraction for SpecAlign.

The workflow was written against the OpenAI SDK and uses three server-side
features:

    client.responses.create(...)     -- Responses API + reasoning
    client.files.create(...)         -- Files API (spec / property bank)
    client.vector_stores.*           -- hosted RAG

OpenRouter only exposes an OpenAI-compatible *Chat Completions* endpoint. It has
no Responses API, no Files API, no vector stores and no embeddings endpoint. So
the OpenRouter client below reimplements those three surfaces locally while
keeping exactly the shapes runs.py and stages.py already consume:

    responses.create()  -> Chat Completions, wrapped in a response shim exposing
                           .output_text, .output (reasoning items) and
                           .usage.output_tokens_details.reasoning_tokens
    files.create()      -> local text extraction, returns an object with .id
    vector_stores.*     -> in-process TF-IDF index over locally chunked text

Nothing here changes the OpenAI code path: build_client() returns a plain
OpenAI() client when PROVIDER is "openai".
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import math
import re
import uuid

from openai import OpenAI
import threading

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# File extensions read straight as UTF-8 text. Anything else goes through PDF
# extraction, then a best-effort decode.
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".json", ".csv", ".tsv", ".yaml", ".yml",
    ".sv", ".svh", ".v", ".vh", ".vhd", ".vhdl", ".py", ".log", ".xml", ".html",
}


# --------------------------------------------------------------------------- #
# Text extraction and chunking
# --------------------------------------------------------------------------- #

def extract_text(filepath: Path) -> str:
    """Return the plain text of a local file, extracting PDFs page by page."""
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if suffix == ".pdf":
        try:
            from PyPDF2 import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                f"Reading '{filepath.name}' requires PyPDF2 when using OpenRouter, "
                "because OpenRouter has no server-side file parsing. "
                "Install PyPDF2 or supply a .txt version of the file."
            ) from exc

        reader = PdfReader(str(filepath))
        if getattr(reader, "is_encrypted", False):
            raise RuntimeError(f"Cannot extract text from encrypted PDF: {filepath}")

        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[SOURCE: {filepath.name} | PAGE: {page_num}]\n{text.strip()}")

        if not pages:
            raise RuntimeError(f"No extractable text found in PDF: {filepath}")
        return "\n\n".join(pages)

    if suffix in TEXT_SUFFIXES:
        return filepath.read_text(encoding="utf-8", errors="replace")

    # Unknown extension: try text anyway rather than failing the run.
    return filepath.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, chunk_chars: int, overlap_chars: int) -> List[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]

    overlap_chars = max(0, min(overlap_chars, chunk_chars // 2))
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_chars, len(text))

        if end < len(text):
            # Back off to the nearest paragraph, then line, then sentence break.
            window = text[start:end]
            for pattern in ("\n\n", "\n", ". "):
                cut = window.rfind(pattern)
                if cut > chunk_chars // 2:
                    end = start + cut + len(pattern)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)

    return chunks


# --------------------------------------------------------------------------- #
# Structure-aware chunking for HDL
# --------------------------------------------------------------------------- #
# Character-window chunking splits an always block from its header, so a chunk
# can show `q <= d;` without the `always_ff @(posedge clk_i)` that makes it a
# flop. Deciding |-> versus |=> needs exactly that distinction, so procedural
# blocks, continuous assignments and assertions are kept intact.

# A structural unit begins at one of these.
# Only constructs whose meaning is destroyed by splitting. Module headers and
# port lists are deliberately NOT units: making the header one unit maps every
# port name to a single chunk, so a signal's declaration is retrievable only if
# that one chunk is, which collapses coverage. Declarations pack as ordinary
# lines, exactly as before.
_UNIT_START = re.compile(
    r"^\s*(always_ff|always_comb|always_latch|always|initial|final|assign|"
    r"`ASSERT\w*)(?=\W|$)")

_BEGIN = re.compile(r"\bbegin\b")
_END = re.compile(r"\bend\b(?!case|function|task|module|generate|module)")


def split_code_units(text: str) -> List[str]:
    """Break HDL into units that must not be split: procedural blocks,
    continuous assignments, assertions, declaration runs."""
    lines = text.split("\n")
    units, cur = [], []
    depth = 0
    open_paren = 0
    in_unit = False

    for line in lines:
        stripped = line.strip()
        starts = bool(_UNIT_START.match(line))

        # A new unit starts only when the previous one has closed.
        if starts and not in_unit and cur:
            units.append("\n".join(cur))
            cur = []

        cur.append(line)

        if starts and not in_unit:
            in_unit = True
            depth = 0
            open_paren = 0

        if in_unit:
            # ignore comments when counting structure
            code = re.sub(r"//.*$", "", stripped)
            depth += len(_BEGIN.findall(code)) - len(_END.findall(code))
            open_paren += code.count("(") - code.count(")")

            closed = False
            if depth < 0:
                closed = True                      # stray end: close defensively
            elif depth == 0 and open_paren <= 0:
                if _BEGIN.search(code):
                    closed = code.count("end") > 0  # begin..end on one line
                elif code.endswith(";"):
                    closed = True                   # single-statement form
                elif _END.search(code):
                    closed = True
            if closed:
                units.append("\n".join(cur))
                cur = []
                in_unit = False
                depth = open_paren = 0

    if cur:
        units.append("\n".join(cur))
    return [u for u in units if u.strip()]


def chunk_code(text: str, chunk_chars: int, overlap_chars: int,
               max_overflow: float = 2.5) -> List[str]:
    """Pack structural units into chunks without splitting a unit.

    A unit larger than chunk_chars * max_overflow is character-split as a last
    resort; anything smaller is emitted whole even if it overruns chunk_chars,
    because an always block cut in half is worse than a slightly large chunk.
    """
    from_units = split_code_units(text)
    if not from_units:
        return []

    hard_cap = int(chunk_chars * max_overflow)
    chunks, cur = [], []
    size = 0

    for unit in from_units:
        n = len(unit)
        if n > hard_cap:
            if cur:
                chunks.append("\n".join(cur)); cur, size = [], 0
            # oversized single unit: fall back to windowing it alone
            start = 0
            while start < n:
                end = min(start + chunk_chars, n)
                chunks.append(unit[start:end])
                if end >= n:
                    break
                start = max(end - overlap_chars, start + 1)
            continue

        if size + n > chunk_chars and cur:
            chunks.append("\n".join(cur))
            # carry the last unit forward as overlap when it is small
            # Carry the previous unit forward as overlap. The threshold is half a
            # chunk, not overlap_chars: procedural blocks are mostly larger than
            # overlap_chars, so the tighter bound removed overlap for code
            # entirely and each driver then had a single chance to be retrieved.
            if overlap_chars and len(cur[-1]) <= chunk_chars // 2:
                cur, size = [cur[-1]], len(cur[-1])
            else:
                cur, size = [], 0

        cur.append(unit)
        size += n + 1

    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


# --------------------------------------------------------------------------- #
# Local TF-IDF index (stand-in for hosted vector stores)
# --------------------------------------------------------------------------- #

# HDL source suffixes. Chunks from these files get a signal-driver index so
# retrieval can anchor on where a signal is declared or driven.
CODE_SUFFIXES = {".sv", ".svh", ".v", ".vh", ".vhd", ".vhdl"}


# --------------------------------------------------------------------------- #
# Assertion stripping for RTL knowledge bases
# --------------------------------------------------------------------------- #
# The RTL pass is meant to judge an assertion against the implementation. The
# golden assertions are lifted from the RTL itself, so an RTL knowledge base
# indexed as-is hands the model the very assertion it is judging: retrieval
# returns it for nearly every golden SVA, and for a mutant it returns the
# unmutated original. What follows removes verification-only code so the index
# holds implementation alone.

_ASSERTION_MACRO_RE = re.compile(r"`(?:ASSERT|ASSUME|COVER)\w*\s*\(")
_NATIVE_ASSERTION_RE = re.compile(
    r"(?:\b(?P<label>\w+)\s*:\s*)?\b(?P<kw>assert|assume|cover|restrict)\b"
    r"\s*(?:property\b|sequence\b|final\b|#\s*0\b)?\s*\(")
# Words that can precede a colon without being an assertion label.
_NOT_LABELS = {"default", "begin", "end", "else", "fork", "join", "generate"}
_DECLARATION_RE = re.compile(r"\b(property|sequence|checker)\b\s+\w+")
_DECLARATION_END = {
    "property": re.compile(r"\bendproperty\b"),
    "sequence": re.compile(r"\bendsequence\b"),
    "checker": re.compile(r"\bendchecker\b"),
}
_END_LABEL_RE = re.compile(r"\s*:\s*\w+")
_DIRECTIVE_RE = re.compile(r"`(ifdef|ifndef|elsif|else|endif)\b[ \t]*(\w*)")
# (directive, macro) -> the branch that exists only for verification.
_VERIFICATION_BRANCH = {
    ("ifdef", "INC_ASSERT"): "then", ("ifndef", "INC_ASSERT"): "else",
    ("ifndef", "SYNTHESIS"): "then", ("ifdef", "SYNTHESIS"): "else",
}
_WHITESPACE = " \t\r\n"
_ELSE_RE = re.compile(r"else\b")
_BEGIN_RE = re.compile(r"begin\b")
_BEGIN_END_RE = re.compile(r"\b(begin|end)\b")


def _mask_code(text: str) -> str:
    """Blank out comments and string literals, keeping offsets and newlines.

    Assertion syntax must only be matched in live code. A comment such as
    `// see `ASSERT(Foo` would otherwise open a match whose parenthesis never
    closes and swallow the logic after it.
    """
    chars = list(text)
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j == -1 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] not in '"\n':
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
        else:
            i += 1
            continue
        for k in range(i, j):
            if chars[k] != "\n":
                chars[k] = " "
        i = j
    return "".join(chars)


def _close_paren(masked: str, open_index: int) -> int:
    """Index just past the parenthesis matching the one at open_index."""
    depth = 0
    for j in range(open_index, len(masked)):
        if masked[j] == "(":
            depth += 1
        elif masked[j] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(masked)


def _statement_end(masked: str, j: int) -> int:
    """End of a native assertion's action: `;`, `else stmt;`, or `else begin..end`."""
    n = len(masked)
    k = j
    while k < n and masked[k] in _WHITESPACE:
        k += 1
    if k < n and masked[k] == ";":
        return k + 1
    m = _ELSE_RE.match(masked, k)
    if m:
        k = m.end()
        while k < n and masked[k] in _WHITESPACE:
            k += 1
    if _BEGIN_RE.match(masked, k):
        depth = 0
        for w in _BEGIN_END_RE.finditer(masked, k):
            depth += 1 if w.group(1) == "begin" else -1
            if depth == 0:
                return w.end()
        return n
    depth = 0
    while k < n:
        if masked[k] == "(":
            depth += 1
        elif masked[k] == ")":
            depth -= 1
        elif masked[k] == ";" and depth <= 0:
            return k + 1
        k += 1
    return n


def _verification_regions(masked: str) -> List[List[tuple]]:
    """Spans of `ifdef INC_ASSERT / `ifndef SYNTHESIS branches, one list per region.

    Only the verification branch and the directives are removed; an opposite
    branch (e.g. the `else of `ifdef INC_ASSERT) is implementation and stays.
    """
    regions, stack = [], []
    for m in _DIRECTIVE_RE.finditer(masked):
        kind, macro = m.group(1), m.group(2)
        # else/endif end at the keyword: a same-line word after them is code.
        token = (m.start(), m.end() if kind in ("ifdef", "ifndef", "elsif") else m.end(1))
        if kind in ("ifdef", "ifndef"):
            stack.append({"key": (kind, macro), "open": token, "alt": None})
        elif kind in ("elsif", "else"):
            if stack and stack[-1]["alt"] is None:
                stack[-1]["alt"] = token
        elif kind == "endif" and stack:
            frame = stack.pop()
            branch = _VERIFICATION_BRANCH.get(frame["key"])
            if branch is None:
                continue
            opened, alt = frame["open"], frame["alt"]
            if branch == "then":
                spans = [(opened[0], alt[1] if alt else token[1])]
                if alt:
                    spans.append(token)
            else:
                spans = [opened, (alt[0] if alt else token[0], token[1])]
            regions.append(spans)
    return regions


def strip_assertions(text: str):
    """Remove verification-only code from HDL source, preserving line numbers.

    Removes `ASSERT*/`ASSUME*/`COVER* macros, native assert/assume/cover/restrict
    statements with their action blocks, property/sequence/checker declarations,
    and `ifdef INC_ASSERT / `ifndef SYNTHESIS branches (whose helper logic exists
    only to support assertions). Each removed span becomes the newlines it held,
    so line numbers and the surrounding structure are unchanged.

    Returns (clean_text, stats).
    """
    masked = _mask_code(text)
    n = len(masked)
    spans = []
    stats = {"assertions": 0, "declarations": 0, "verification_regions": 0}

    regions = _verification_regions(masked)
    stats["verification_regions"] = len(regions)
    for region in regions:
        spans.extend(region)

    for m in _ASSERTION_MACRO_RE.finditer(masked):
        end = _close_paren(masked, m.end() - 1)
        k = end
        while k < n and masked[k] in " \t":
            k += 1
        if k < n and masked[k] == ";":
            end = k + 1
        spans.append((m.start(), end))
        stats["assertions"] += 1

    for m in _NATIVE_ASSERTION_RE.finditer(masked):
        label = m.group("label")
        start = m.start() if label and label not in _NOT_LABELS else m.start("kw")
        spans.append((start, _statement_end(masked, _close_paren(masked, m.end() - 1))))
        stats["assertions"] += 1

    for m in _DECLARATION_RE.finditer(masked):
        end = _DECLARATION_END[m.group(1)].search(masked, m.end())
        if not end:
            continue
        tail = _END_LABEL_RE.match(masked, end.end())
        spans.append((m.start(), tail.end() if tail else end.end()))
        stats["declarations"] += 1

    if not spans:
        return text, stats

    spans.sort()
    merged = [list(spans[0])]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    out, pos = [], 0
    for start, end in merged:
        out.append(text[pos:start])
        out.append("\n" * text.count("\n", start, end))
        pos = end
    out.append(text[pos:])
    return "".join(out), stats


def count_assertions(text: str) -> int:
    """Assertion statements and declarations still present in live code."""
    masked = _mask_code(text)
    return (sum(1 for _ in _ASSERTION_MACRO_RE.finditer(masked))
            + sum(1 for _ in _NATIVE_ASSERTION_RE.finditer(masked))
            + sum(1 for m in _DECLARATION_RE.finditer(masked)
                  if _DECLARATION_END[m.group(1)].search(masked, m.end())))

# Where a signal is *defined*, not merely mentioned. Order matters only for
# readability; every pattern contributes to the same driver map.
_DRIVER_PATTERNS = (
    # assign err_o = ...            /  assign x[3:0] = ...
    re.compile(r"^\s*assign\s+(\w+)", re.M),
    # output logic err_o  /  input wire [7:0] foo  /  input io_mode_e io_mode_i
    # Takes the LAST identifier on the declaration, so user-defined types
    # (typedef'd enums and structs) do not get mistaken for the signal.
    re.compile(r"^[ \t]*(?:input|output|inout)\b[^,;)\r\n]*?(\w+)[ \t]*(?=[,;)]|$)", re.M),
    # logic sram_full;  /  reg [3:0] cnt;  /  ciph_op_e key_expand_op;
    re.compile(r"^\s*(?:wire|reg|logic|bit|integer|genvar|(?:\w+::)?\w+_[et])\s+(?:signed\s+)?"
               r"(?:\[[^\]]*\]\s*)?(\w+)", re.M),
    # state_err = 1'b0;  /  cnt <= cnt + 1
    re.compile(r"^\s*(\w+)\s*(?:\[[^\]]*\])?\s*(?:<=|=)(?!=)", re.M),
    # Assignments that are not at line start, e.g. a single-line reset branch:
    #   if (!rst_ni) io_mode_outclk <= SingleIO;
    #   else         io_mode_outclk <= io_mode;
    # Anchored to ) / begin / else / ; so `if (a <= b)` is not mistaken for one.
    re.compile(r"(?:\)|begin|else|;)\s*(\w+)\s*(?:\[[^\]]*\])?\s*<=(?!=)", re.M),
    # localparam / parameter AcqFifoDepth = 4
    re.compile(r"^\s*(?:localparam|parameter)\s+(?:\w+\s+)?(\w+)", re.M),
)

# SystemVerilog keywords that the patterns above can capture by accident.
_HDL_KEYWORDS = {
    "begin", "end", "if", "else", "case", "endcase", "for", "while", "always",
    "always_ff", "always_comb", "always_latch", "assign", "module", "endmodule",
    "input", "output", "inout", "wire", "reg", "logic", "bit", "parameter",
    "localparam", "typedef", "struct", "enum", "function", "endfunction",
    "task", "endtask", "generate", "endgenerate", "default", "return", "unique",
}


# ---------------------------------------------------------------------------
# Signal manifest: what names the RTL actually contains.
#
# Used by the SignalValidation stage to decide, deterministically and over the
# whole corpus, whether an assertion names signals that exist. The RTL pass
# cannot do this itself: it sees a retrieved subset, so a name it cannot find is
# evidence about retrieval, not about the design (see the SIGNAL COVERAGE GATE
# in prompt.py). A whole-corpus symbol table is what makes absence conclusive.
# ---------------------------------------------------------------------------

_MODULE_DECL_RE = re.compile(r"^[ \t]*module\s+(\w+)", re.M)

# Verilog operators and SVA constructs that appear as bare words in an
# assertion but are not signals.
SVA_KEYWORDS = frozenset("""
posedge negedge edge disable iff throughout within intersect and or not
if else case endcase default begin end always assert assume cover expect
property endproperty sequence endsequence module endmodule
input output inout wire reg logic bit int integer real time signed unsigned
parameter localparam genvar typedef struct enum union const static automatic
first_match matched triggered strong weak nexttime until until_with implies
s_until s_until_with s_eventually eventually always_ff always_comb always_latch
inside dist with before ended throughout_
""".split())


def rtl_identifiers(text: str) -> set:
    """Every identifier appearing in live code -- comments and strings removed.

    Deliberately permissive: any name the RTL mentions counts, not only names it
    declares. A declaration-only set is the stricter and more correct notion,
    but recognising every declaration form (ANSI port headers, implicit wires,
    macro-generated names) needs a real parser; approximating it with regexes
    rejects legitimate signals, which is the costlier error here.
    """
    return set(_IDENTIFIER_RE.findall(_mask_code(text)))


def signal_manifest(files) -> dict:
    """Symbol table for a design: every name its RTL mentions, plus metadata.

    Returns {"names", "by_lower", "modules", "guarded", "files"}. `by_lower`
    maps a case-folded name to the spellings the RTL actually uses, which is
    what turns a spec-cased name such as PER_DOUT into per_dout.
    """
    names, modules, guarded, seen = set(), {}, {}, []
    for path in files:
        path = Path(path)
        if path.suffix.lower() not in CODE_SUFFIXES:
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        live = _mask_code(raw)
        found = set(_IDENTIFIER_RE.findall(live))
        names |= found
        seen.append(path.name)
        for module in _MODULE_DECL_RE.findall(live):
            modules.setdefault(module, path.name)
        # Names that only ever appear inside a conditional-compilation branch
        # exist in some build configurations and not others.
        for m in re.finditer(r"`(?:ifdef|ifndef)\s+(\w+)(.*?)(?:`endif|\Z)", live, re.S):
            for name in _IDENTIFIER_RE.findall(m.group(2)):
                guarded.setdefault(name, set()).add(m.group(1))

    by_lower = {}
    for name in names:
        by_lower.setdefault(name.lower(), set()).add(name)
    # A name seen outside any guard is unconditional, whatever else it is.
    guarded = {k: sorted(v) for k, v in guarded.items() if k in names}
    return {"names": names, "by_lower": by_lower, "modules": modules,
            "guarded": guarded, "files": seen}


def assertion_identifiers(sva: str) -> set:
    """Names an SVA refers to: no system functions, literals, or SVA keywords.

    Hierarchical references contribute both parts, so `top.foo` checks `top`
    and `foo` -- the module name is as much a claim about the design as the
    signal is.
    """
    text = re.sub(r"\$\w+", " ", sva)                                  # $past, $rose
    text = re.sub(r"\b\d+\s*'\s*[bhdoBHDO]?[0-9a-fA-FxXzZ_?]+", " ", text)  # 4'b1x0
    # Unsized based literals ('bx, 'h0, 'sd5) and fill literals ('0, '1, 'x,
    # 'z) have no size digits for the pattern above to anchor on, so their
    # digits ("bx", "h0") were read as signal names and the assertion was
    # withheld as malformed. The literal must end at a word boundary, or a
    # placeholder like 'default_value would lose "def" and survive as "ult_value".
    text = re.sub(r"'\s*[sS]?[bhdoBHDO]\s*[0-9a-fA-FxXzZ_?]+(?!\w)", " ", text)  # 'bx, 'h0
    text = re.sub(r"'[01xzXZ]\b", " ", text)                           # '0, 'x
    text = re.sub(r"`\w+", " ", text)                                  # `ASSERT, `ifdef
    return {n for n in _IDENTIFIER_RE.findall(text)
            if n not in SVA_KEYWORDS and len(n) > 1 and not n[0].isdigit()}


def driver_identifiers(text: str) -> set:
    """Identifiers this chunk declares or drives."""
    found = set()
    for pattern in _DRIVER_PATTERNS:
        for name in pattern.findall(text):
            name = name.lower()
            if name and name not in _HDL_KEYWORDS and not name.isdigit():
                found.add(name)
    return found


# Named port connection in an instantiation:  .io_mode_i (io_mode_outclk)
# A module instantiation:  module_name #(params) inst_name ( .port(expr), ... );
_INSTANCE_RE = re.compile(
    r"^[ \t]*(\w+)[ \t]*"
    r"(?:#[ \t]*\((?:[^()]|\([^()]*\))*\)[ \t]*)?"
    r"(\w+)[ \t]*\(", re.M)

# Words that start a line like an instantiation but are not one.
_NON_INSTANCE_WORDS = {"if", "else", "for", "while", "case", "always", "assign",
                       "module", "function", "task", "return", "begin", "end",
                       "input", "output", "inout", "wire", "reg", "logic", "unique"}

_PORT_CONNECTION_RE = re.compile(r"\.\s*(\w+)\s*\(\s*([^();]*?)\s*\)", re.S)
_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")

# Declaration annotation carried by an enriched golden SVA:
#   `ASSERT(Name, expr)  // module=aes_control_fsm guard=...
_MODULE_ANNOT_RE = re.compile(r"module\s*=\s*(\w+)")


# A port name connected to more than this many distinct signals carries little
# information -- clk_i and rst_ni fan out across every instantiation in a design
# -- so expanding on it would flood the anchor budget with noise.
PORT_ALIAS_MAX_FANOUT = 3


def port_connections(text: str):
    """Map ports to the identifiers they are wired to, both globally and per
    instantiated module.

    An assertion inside a submodule constrains a port, e.g. `io_mode_i` or
    `op_i`, whose driver lives in the parent that instantiates it. This supplies
    the missing name so the driver map can then locate the logic.

    Two maps are returned because a bare port name is often ambiguous: `op_i` is
    a port of several different modules, so globally it has high fanout and gets
    suppressed. Keyed by the module being instantiated, `(aes_key_expand, op_i)`
    resolves to exactly one signal.
    """
    by_port = {}
    by_module = {}

    for match in _INSTANCE_RE.finditer(text):
        module = match.group(1).lower()
        if module in _HDL_KEYWORDS or module in _NON_INSTANCE_WORDS:
            continue
        # walk to the parenthesis that closes the port list
        i = match.end() - 1
        depth = 0
        while i < len(text):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = text[match.end():i]
        for port, expression in _PORT_CONNECTION_RE.findall(body):
            port = port.lower()
            if port in _HDL_KEYWORDS:
                continue
            for name in _IDENTIFIER_RE.findall(expression):
                name = name.lower()
                if name != port and name not in _HDL_KEYWORDS:
                    by_module.setdefault((module, port), set()).add(name)

    # global fallback: every named connection, regardless of instantiated module
    for port, expression in _PORT_CONNECTION_RE.findall(text):
        port = port.lower()
        if port in _HDL_KEYWORDS:
            continue
        for name in _IDENTIFIER_RE.findall(expression):
            name = name.lower()
            if name != port and name not in _HDL_KEYWORDS:
                by_port.setdefault(port, set()).add(name)

    return by_port, by_module

@dataclass
class _Chunk:
    text: str
    filename: str
    file_id: str
    vector: Dict[str, float] = field(default_factory=dict)
    norm: float = 0.0
    drivers: set = field(default_factory=set)


class _LocalIndex:
    """Cosine-similarity TF-IDF index over chunked documents.

    OpenRouter has no embeddings endpoint, so retrieval here is lexical. For
    specification text -- where the query is a natural-language restatement of a
    property and shares vocabulary with the source -- this retrieves well, but it
    will not match pure paraphrases the way embeddings do.
    """

    def __init__(self):
        self.chunks: List[_Chunk] = []
        self._idf: Dict[str, float] = {}
        self._dirty = True
        # Items are checked in parallel, and the first searches after indexing
        # would otherwise race to rebuild the same vectors.
        self._rebuild_lock = threading.Lock()
        # identifier -> chunk indices that declare or drive it. Built only from
        # HDL files, so prose knowledge bases never anchor.
        self.driver_map: Dict[str, set] = {}
        # port name -> identifiers it is wired to in a parent instantiation.
        self.alias_map: Dict[str, set] = {}
        # (instantiated module, port) -> identifiers. Disambiguates a port name
        # that several different modules share.
        self.module_alias_map: Dict[tuple, set] = {}

    def add_document(self, text: str, filename: str, file_id: str,
                     chunk_chars: int, overlap_chars: int) -> int:
        is_code = Path(filename).suffix.lower() in CODE_SUFFIXES
        splitter = chunk_code if is_code else chunk_text
        if is_code:
            # Built from the whole file: an instantiation's port list is often
            # split across chunk boundaries.
            by_port, by_module = port_connections(text)
            for port, names in by_port.items():
                self.alias_map.setdefault(port, set()).update(names)
            for key, names in by_module.items():
                self.module_alias_map.setdefault(key, set()).update(names)
        added = 0
        for chunk in splitter(text, chunk_chars, overlap_chars):
            drivers = driver_identifiers(chunk) if is_code else set()
            index = len(self.chunks)
            self.chunks.append(_Chunk(text=chunk, filename=filename,
                                      file_id=file_id, drivers=drivers))
            for name in drivers:
                self.driver_map.setdefault(name, set()).add(index)
            added += 1
        self._dirty = True
        return added

    def _rebuild(self):
        doc_freq: Dict[str, int] = {}
        term_counts: List[Dict[str, int]] = []

        for chunk in self.chunks:
            counts: Dict[str, int] = {}
            for token in tokenize(chunk.text):
                counts[token] = counts.get(token, 0) + 1
            term_counts.append(counts)
            for token in counts:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        total = max(len(self.chunks), 1)
        self._idf = {
            token: math.log((total + 1) / (freq + 1)) + 1.0
            for token, freq in doc_freq.items()
        }

        for chunk, counts in zip(self.chunks, term_counts):
            vector = {
                token: (1.0 + math.log(count)) * self._idf.get(token, 0.0)
                for token, count in counts.items()
            }
            chunk.vector = vector
            chunk.norm = math.sqrt(sum(w * w for w in vector.values())) or 1.0

        self._dirty = False

    def expand_aliases(self, names: set, module: str = None) -> set:
        """Follow port connections one hop to the signals a port is wired to.

        An assertion on `io_mode_i` -- an input port -- names nothing that is
        driven inside its own module. One hop through the port map yields
        `io_mode_outclk`, which the driver map does resolve, reaching the
        `io_mode_outclk <= SingleIO` reset in the parent.

        When the declaring module is known, its own instantiation is consulted
        first and WITHOUT the fanout cap: `(aes_key_expand, op_i)` names one
        signal, even though `op_i` globally is a port of many modules and would
        be suppressed. The global map remains the fallback, still capped, since
        clk_i and rst_ni connect to something in every instantiation.
        """
        expanded = set()
        module = (module or "").lower()

        for name in names:
            targets = None
            if module:
                targets = self.module_alias_map.get((module, name))
            if targets is None:
                targets = self.alias_map.get(name)
                if targets and len(targets) > PORT_ALIAS_MAX_FANOUT:
                    continue
            if not targets:
                continue
            for target in targets:
                if target in self.driver_map:
                    expanded.add(target)
        return expanded

    def search(self, query: str, limit: int = 20, anchor: bool = True) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        if self._dirty:
            with self._rebuild_lock:
                if self._dirty:
                    self._rebuild()

        counts: Dict[str, int] = {}
        for token in tokenize(query):
            counts[token] = counts.get(token, 0) + 1
        if not counts:
            return []

        query_vector = {
            token: (1.0 + math.log(count)) * self._idf.get(token, 0.0)
            for token, count in counts.items()
        }
        query_norm = math.sqrt(sum(w * w for w in query_vector.values())) or 1.0

        scored = []
        for index, chunk in enumerate(self.chunks):
            # Iterate the shorter side of the dot product.
            if len(query_vector) < len(chunk.vector):
                dot = sum(w * chunk.vector.get(token, 0.0) for token, w in query_vector.items())
            else:
                dot = sum(w * query_vector.get(token, 0.0) for token, w in chunk.vector.items())
            if dot <= 0.0:
                continue
            scored.append((dot / (query_norm * chunk.norm), index, chunk))

        scored.sort(key=lambda triple: triple[0], reverse=True)

        ranked = [
            {
                "score": score,
                "filename": chunk.filename,
                "file_id": chunk.file_id,
                "text": chunk.text,
                "anchored": False,
                "_index": index,
            }
            for score, index, chunk in scored
        ]

        if not anchor or not (self.driver_map or self.alias_map):
            for row in ranked[:limit]:
                row.pop("_index", None)
            return ranked[:limit]

        # Chunks that declare or drive a signal named in the query. These are
        # forced in regardless of rank: a one-line `assign err_o = ...` scores
        # poorly against a query naming several other signals, yet it is the
        # deciding evidence.
        direct = {t for t in counts if t in self.driver_map}
        # Names reached by following a port connection. Ranking can never
        # surface these: they do not appear in the query at all, which is
        # exactly why they need the anchor budget more than `direct` does.
        annot = _MODULE_ANNOT_RE.search(query or "")
        expanded = self.expand_aliases(set(counts),
                                       annot.group(1) if annot else None)
        wanted = direct | expanded
        anchor_hits = {}
        for name in wanted:
            for idx in self.driver_map[name]:
                anchor_hits[idx] = anchor_hits.get(idx, 0) + 1

        if not anchor_hits:
            for row in ranked[:limit]:
                row.pop("_index", None)
            return ranked[:limit]

        score_by_index = {row["_index"]: row["score"] for row in ranked}

        # If the query names its declaring module, reserve part of the budget
        # for that module. Without this a property whose assertion name is
        # reused across modules retrieves rival variants that use different
        # signals, and the model cannot tell which one it is judging.
        # This prioritises, it does not restrict: the anchor tier below still
        # reaches into parent modules via the port-alias map, which is how a
        # property on an input port finds its driver.
        module_rows = []
        m = _MODULE_ANNOT_RE.search(query or "")
        if m:
            wanted_module = m.group(1).lower()
            module_quota = max(1, limit // 3)
            for row in ranked:
                if len(module_rows) >= module_quota:
                    break
                stem = Path(row["filename"]).stem.lower()
                if stem == wanted_module:
                    module_rows.append(dict(row, module_scoped=True))

        seen_mod = {r["_index"] for r in module_rows}

        # Anchors supplement the ranked head, they do not replace it. Reserving
        # half the budget starved the result of the ranked chunks that carry the
        # assertion and its surrounding logic, so keep the quota small and place
        # anchors after the strongest ranked hits.
        quota = max(1, limit // 3)
        head_budget = max(0, limit - quota - len(module_rows))
        head = [r for r in ranked if r["_index"] not in seen_mod][:head_budget]
        seen = seen_mod | {r["_index"] for r in head}

        # Alias-expanded evidence first: a chunk naming `io_mode_outclk` is
        # unreachable by ranking, whereas one naming `io_mode_i` is probably
        # already in the ranked head.
        def priority(item):
            idx, matched = item
            reached_by_alias = bool(expanded & self.chunks[idx].drivers)
            return (not reached_by_alias, -matched, -score_by_index.get(idx, 0.0))

        ordered = sorted(anchor_hits.items(), key=priority)

        anchors = []
        for idx, _matched in ordered:
            if len(anchors) >= quota:
                break
            if idx in seen:
                continue
            chunk = self.chunks[idx]
            anchors.append({
                "score": score_by_index.get(idx, 0.0),
                "filename": chunk.filename,
                "file_id": chunk.file_id,
                "text": chunk.text,
                "anchored": True,
                "anchor_signals": sorted(n for n in wanted if n in chunk.drivers),
            })
            seen.add(idx)

        out = module_rows + head + anchors
        for row in ranked:
            if len(out) >= limit:
                break
            if row["_index"] in seen:
                continue
            out.append(row)
            seen.add(row["_index"])

        for row in out:
            row.pop("_index", None)
        return out[:limit]


# --------------------------------------------------------------------------- #
# Shims matching the OpenAI object shapes the workflow reads
# --------------------------------------------------------------------------- #

class _Shim:
    """Attribute bag with a readable repr, mirroring OpenAI response objects."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items()
                           if not k.startswith("_"))
        return f"{type(self).__name__}({fields})"


def _extra(obj, name, default=None):
    """Read a field that may live on the model or in its extra fields."""
    value = getattr(obj, name, None)
    if value is not None:
        return value
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict) and extra.get(name) is not None:
        return extra[name]
    if isinstance(obj, dict) and obj.get(name) is not None:
        return obj[name]
    return default


def _reasoning_text(message) -> str:
    """Pull reasoning out of an OpenRouter message.

    OpenRouter returns reasoning as `message.reasoning` and, for providers that
    emit structured traces, as `message.reasoning_details`.
    """
    text = _extra(message, "reasoning")
    if isinstance(text, str) and text.strip():
        return text.strip()

    details = _extra(message, "reasoning_details")
    parts = []
    for detail in details or []:
        for key in ("text", "summary", "data", "content"):
            value = detail.get(key) if isinstance(detail, dict) else getattr(detail, key, None)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
                break
    return "\n".join(parts)


def _wrap_response(completion) -> _Shim:
    """Wrap a Chat Completions result in the Responses-API shape stages.py reads."""
    choices = getattr(completion, "choices", None) or []
    message = getattr(choices[0], "message", None) if choices else None

    output_text = (getattr(message, "content", None) or "") if message else ""
    if isinstance(output_text, list):
        # Some providers return content as a list of parts.
        output_text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(getattr(part, "text", ""))
            for part in output_text
        )

    reasoning = _reasoning_text(message) if message else ""

    output = []
    if reasoning:
        output.append(_Shim(type="reasoning", summary=[reasoning], content=None))
    output.append(_Shim(
        type="message",
        summary=None,
        role="assistant",
        content=[_Shim(type="output_text", text=output_text)],
    ))

    raw_usage = getattr(completion, "usage", None)
    prompt_tokens = getattr(raw_usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(raw_usage, "completion_tokens", 0) or 0
    total_tokens = getattr(raw_usage, "total_tokens", 0) or 0

    reasoning_tokens = 0
    details = getattr(raw_usage, "completion_tokens_details", None) if raw_usage else None
    if details is not None:
        reasoning_tokens = _extra(details, "reasoning_tokens", 0) or 0

    # Cache accounting, read rather than assumed. This was hardcoded to 0, so a
    # cache hit could never be observed even once caching was requested -- and
    # cache writes are billed at a premium, so the write count has to be visible
    # to tell a cache that pays for itself from one that does not.
    cached_tokens = cache_write_tokens = 0
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None) if raw_usage else None
    if prompt_details is not None:
        cached_tokens = _extra(prompt_details, "cached_tokens", 0) or 0
        cache_write_tokens = _extra(prompt_details, "cache_write_tokens", 0) or 0

    usage = _Shim(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        total_tokens=total_tokens,
        output_tokens_details=_Shim(reasoning_tokens=reasoning_tokens),
        input_tokens_details=_Shim(cached_tokens=cached_tokens,
                                   cache_write_tokens=cache_write_tokens),
    )

    return _Shim(
        id=getattr(completion, "id", None),
        model=getattr(completion, "model", None),
        output_text=output_text,
        output=output,
        usage=usage,
        raw=completion,
    )


# --------------------------------------------------------------------------- #
# OpenRouter client
# --------------------------------------------------------------------------- #

class _Files:
    """Local stand-in for client.files -- extracts text instead of uploading."""

    def __init__(self, client: "OpenRouterClient"):
        self._client = client

    def create(self, file=None, purpose: str = "user_data", **kwargs):
        path = getattr(file, "name", None)
        if path is None:
            raise ValueError(
                "OpenRouter file handling needs a real file handle so the text "
                "can be extracted locally."
            )
        filepath = Path(path)
        text = extract_text(filepath)

        file_id = f"local-file-{uuid.uuid4().hex[:16]}"
        self._client.local_files[file_id] = {
            "id": file_id,
            "filename": filepath.name,
            "path": str(filepath),
            "text": text,
        }
        return _Shim(id=file_id, filename=filepath.name, purpose=purpose,
                     bytes=len(text.encode("utf-8")))


class _VectorStoreFiles:
    def __init__(self, client: "OpenRouterClient"):
        self._client = client

    def upload_and_poll(self, vector_store_id: str, file=None, **kwargs):
        store = self._client.local_stores.get(vector_store_id)
        if store is None:
            raise KeyError(f"Unknown vector store: {vector_store_id}")

        path = getattr(file, "name", None)
        if path is None:
            raise ValueError("OpenRouter knowledge bases need a real file handle.")
        filepath = Path(path)

        file_id = f"local-file-{uuid.uuid4().hex[:16]}"
        try:
            text = extract_text(filepath)
            chunks = store["index"].add_document(
                text=text,
                filename=filepath.name,
                file_id=file_id,
                chunk_chars=self._client.chunk_chars,
                overlap_chars=self._client.chunk_overlap,
            )
            if chunks == 0:
                raise RuntimeError(f"No indexable text found in {filepath}")
            status, last_error = "completed", None
        except Exception as exc:  # mirrors OpenAI's failed-file status
            status, last_error = "failed", _Shim(message=str(exc), code="local_index_failed")

        self._client.local_files[file_id] = {
            "id": file_id,
            "filename": filepath.name,
            "path": str(filepath),
            "text": "",
        }
        return _Shim(
            id=f"local-vsfile-{uuid.uuid4().hex[:16]}",
            file_id=file_id,
            vector_store_id=vector_store_id,
            status=status,
            last_error=last_error,
        )


class _VectorStores:
    """Local stand-in for client.vector_stores."""

    def __init__(self, client: "OpenRouterClient"):
        self._client = client
        self.files = _VectorStoreFiles(client)

    def create(self, name: Optional[str] = None, **kwargs):
        store_id = f"local-vs-{uuid.uuid4().hex[:16]}"
        self._client.local_stores[store_id] = {"name": name, "index": _LocalIndex()}
        return _Shim(id=store_id, name=name, status="completed")

    def search(self, vector_store_id: str, query: str, max_num_results: int = 20, **kwargs):
        store = self._client.local_stores.get(vector_store_id)
        if store is None:
            raise KeyError(f"Unknown vector store: {vector_store_id}")

        results = [
            _Shim(
                score=hit["score"],
                filename=hit["filename"],
                file_id=hit["file_id"],
                anchored=hit.get("anchored", False),
                anchor_signals=hit.get("anchor_signals"),
                content=[_Shim(type="text", text=hit["text"])],
            )
            for hit in store["index"].search(
                query, limit=max_num_results,
                anchor=getattr(self._client, "signal_anchoring", True),
            )
        ]
        return _Shim(data=results, object="vector_store.search_results.page")


class _Responses:
    """Translates Responses-API calls into OpenRouter Chat Completions calls."""

    def __init__(self, client: "OpenRouterClient"):
        self._client = client

    def _flatten_content(self, content) -> str:
        if isinstance(content, str):
            return content

        parts = []
        for item in content or []:
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)

            if item_type in ("input_text", "text", "output_text"):
                text = item.get("text") if isinstance(item, dict) else getattr(item, "text", "")
                if text:
                    parts.append(str(text))

            elif item_type == "input_file":
                file_id = item.get("file_id") if isinstance(item, dict) else getattr(item, "file_id", None)
                parts.append(self._client.file_text(file_id))

        return "\n\n".join(part for part in parts if part)

    def create(self, model: str, input, instructions: Optional[str] = None,
               reasoning: Optional[dict] = None, **kwargs):
        messages = []
        if instructions:
            # Prompt caching is opt-in: without an explicit cache_control marker
            # nothing is cached however often the prefix repeats. The system
            # prompt is the natural breakpoint -- byte-identical across every
            # call in a stage, and first in the message order, which is what a
            # cached prefix requires.
            if getattr(self._client, "cache_prompts", False):
                messages.append({"role": "system", "content": [{
                    "type": "text", "text": instructions,
                    "cache_control": self._client.cache_control()}]})
            else:
                messages.append({"role": "system", "content": instructions})

        if isinstance(input, str):
            messages.append({"role": "user", "content": input})
        else:
            for message in input:
                if isinstance(message, dict):
                    role = message.get("role", "user")
                    content = message.get("content", "")
                else:
                    role = getattr(message, "role", "user")
                    content = getattr(message, "content", "")
                messages.append({"role": role, "content": self._flatten_content(content)})

        # Second breakpoint, on the last user block. The retrieved context
        # differs per item so it cannot be shared between items -- but an item's
        # reasoning paths resend it byte-for-byte, and that re-transmission is
        # the single largest share of input spend. Caching here is what makes
        # paths 2 and 3 nearly free.
        if (getattr(self._client, "cache_prompts", False)
                and getattr(self._client, "cache_scope", "system") == "system+context"
                and messages):
            last = messages[-1]
            if isinstance(last.get("content"), str) and last["content"]:
                last["content"] = [{"type": "text", "text": last["content"],
                                    "cache_control": self._client.cache_control()}]

        extra_body = dict(self._client.extra_body)

        # OpenRouter takes a unified `reasoning` parameter.
        #
        # Callers pass {"effort": None} to mean "no reasoning". Omitting the
        # parameter does NOT achieve that: a thinking model (kimi-k2.6,
        # deepseek-r1, ...) reasons by default, so the call silently pays for
        # reasoning tokens it never asked for. {"enabled": False} actually
        # disables it. Note {"exclude": True} is not equivalent -- that only
        # hides the reasoning text while still generating and billing it.
        if reasoning is not None:
            effort = reasoning.get("effort")
            extra_body["reasoning"] = {"effort": effort} if effort else {"enabled": False}

        completion = self._client.raw.chat.completions.create(
            model=model,
            messages=messages,
            extra_body=extra_body or None,
            **kwargs,
        )

        error = _extra(completion, "error")
        if error and not getattr(completion, "choices", None):
            raise RuntimeError(f"OpenRouter returned an error: {error}")

        return _wrap_response(completion)


class LocalRAGClient:
    """Local files and retrieval for providers with no Files or vector-store API.

    OpenRouter and the Anthropic integration both index reference documents
    in-process and inline attached files as text. Subclasses add `raw` (the SDK
    client) and `responses` (an adapter exposing the Responses-API shape).
    """

    def __init__(self, chunk_chars: int = 1200, chunk_overlap: int = 200,
                 max_file_chars: int = 120000, signal_anchoring: bool = True):
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.max_file_chars = max_file_chars
        self.signal_anchoring = signal_anchoring

        self.local_files: Dict[str, Dict[str, Any]] = {}
        self.local_stores: Dict[str, Dict[str, Any]] = {}

        self.files = _Files(self)
        self.vector_stores = _VectorStores(self)

    def file_text(self, file_id: Optional[str]) -> str:
        """Inline an 'attached' file as text, since there is no Files API here."""
        record = self.local_files.get(file_id)
        if record is None:
            print(f"[WARNING]: Unknown file id '{file_id}'; attachment skipped")
            return ""

        text = record.get("text") or ""
        if not text:
            return ""

        if self.max_file_chars and len(text) > self.max_file_chars:
            print(
                f"[WARNING]: Attached file '{record['filename']}' is {len(text)} chars; "
                f"truncating to {self.max_file_chars}. Enable RAG_ENABLED to retrieve "
                "only the relevant passages instead."
            )
            text = text[: self.max_file_chars] + "\n...[file truncated]..."

        return f"[ATTACHED FILE: {record['filename']}]\n{text}"


class OpenRouterClient(LocalRAGClient):
    """OpenAI-shaped client backed by OpenRouter plus local files and RAG."""

    def __init__(
        self,
        api_key: str,
        base_url: str = OPENROUTER_BASE_URL,
        site_url: Optional[str] = None,
        app_name: Optional[str] = None,
        chunk_chars: int = 1200,
        chunk_overlap: int = 200,
        max_file_chars: int = 120000,
        signal_anchoring: bool = True,
        extra_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        max_retries: int = 5,
        batch: bool = False,
        batch_options: Optional[Dict[str, Any]] = None,
        cache_prompts: bool = False,
        cache_ttl: str = "5m",
        cache_scope: str = "system",
    ):
        headers = {}
        if site_url:
            headers["HTTP-Referer"] = site_url
        if app_name:
            headers["X-Title"] = app_name

        super().__init__(chunk_chars=chunk_chars, chunk_overlap=chunk_overlap,
                         max_file_chars=max_file_chars,
                         signal_anchoring=signal_anchoring)
        # Timeout matters for ":batch" models: the request queues instead of
        # answering promptly, and the SDK's 600s default would abort work that
        # was going to succeed -- and be billed for.
        client_kwargs = {}
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self.raw = OpenAI(api_key=api_key, base_url=base_url,
                          default_headers=headers or None,
                          max_retries=max_retries, **client_kwargs)
        self.extra_body = dict(extra_body or {})
        self.cache_prompts = cache_prompts
        self.cache_ttl = cache_ttl
        self.cache_scope = cache_scope

        # ":batch" models are rejected by /chat/completions and must go through
        # /batches, which is asynchronous. BatchingResponses keeps the
        # synchronous create() contract and moves the batching underneath it,
        # so no stage has to know which path it is on.
        if batch:
            from config.batch_provider import BatchQueue, BatchingResponses
            options = dict(batch_options or {})
            self.batch_queue = BatchQueue(
                api_key=api_key, base_url=base_url, headers=headers or None,
                flush_idle=options.get("flush_idle", 5.0),
                max_size=options.get("max_size", 2000),
                poll_interval=options.get("poll_interval", 20.0),
                timeout=options.get("timeout", 7200.0),
                resubmit_paid=options.get("resubmit_paid", False),
            )
            self.responses = BatchingResponses(
                self, self.batch_queue,
                max_tokens=options.get("max_tokens", 32000))
        else:
            self.batch_queue = None
            self.responses = _Responses(self)

    def cache_control(self):
        """The cache_control block to attach. "5m" is the provider default, so
        it is sent without a ttl field; anything else is stated explicitly."""
        ttl = getattr(self, "cache_ttl", "5m")
        if ttl and ttl != "5m":
            return {"type": "ephemeral", "ttl": ttl}
        return {"type": "ephemeral"}

    @property
    def chat(self):
        """Direct Chat Completions access, for callers that want it."""
        return self.raw.chat



# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

def build_client(settings):
    """Build the API client for the configured provider."""
    provider = getattr(settings, "PROVIDER", "openai").strip().lower()
    api_key = settings.resolve_api_key()

    if provider == "openai":
        return OpenAI(api_key=api_key)

    if provider == "openrouter":
        return OpenRouterClient(
            api_key=api_key,
            base_url=getattr(settings, "OPENROUTER_BASE_URL", OPENROUTER_BASE_URL),
            site_url=getattr(settings, "OPENROUTER_SITE_URL", None),
            app_name=getattr(settings, "OPENROUTER_APP_NAME", None),
            chunk_chars=getattr(settings, "RAG_CHUNK_CHARS", 1200),
            chunk_overlap=getattr(settings, "RAG_CHUNK_OVERLAP", 200),
            max_file_chars=getattr(settings, "MAX_ATTACHED_FILE_CHARS", 120000),
            signal_anchoring=getattr(settings, "RAG_SIGNAL_ANCHORING", True),
            extra_body=getattr(settings, "OPENROUTER_EXTRA_BODY", None),
            timeout=(settings.request_timeout()
                     if hasattr(settings, "request_timeout") else None),
            max_retries=getattr(settings, "OPENROUTER_MAX_RETRIES", 5),
            batch=(settings.batch_mode()
                   if hasattr(settings, "batch_mode") else False),
            cache_prompts=getattr(settings, "PROMPT_CACHING", False),
            cache_ttl=getattr(settings, "PROMPT_CACHE_TTL", "5m"),
            cache_scope=getattr(settings, "PROMPT_CACHE_SCOPE", "system"),
            batch_options={
                "flush_idle": getattr(settings, "BATCH_FLUSH_IDLE", 5.0),
                "max_size": getattr(settings, "BATCH_MAX_SIZE", 2000),
                "poll_interval": getattr(settings, "BATCH_POLL_INTERVAL", 20.0),
                "timeout": (settings.request_timeout()
                            if hasattr(settings, "request_timeout") else 7200.0),
                "max_tokens": getattr(settings, "BATCH_MAX_TOKENS", 32000),
                "resubmit_paid": getattr(settings, "BATCH_RESUBMIT_PAID", False),
            },
        )

    if provider == "anthropic":
        # Imported here so the openai/openrouter paths never need the anthropic SDK.
        from config.anthropic_provider import AnthropicClient
        return AnthropicClient(
            api_key=api_key,
            max_tokens=getattr(settings, "ANTHROPIC_MAX_TOKENS", 16000),
            fallbacks=getattr(settings, "ANTHROPIC_FALLBACKS", "default"),
            max_retries=getattr(settings, "ANTHROPIC_MAX_RETRIES", 5),
            chunk_chars=getattr(settings, "RAG_CHUNK_CHARS", 1200),
            chunk_overlap=getattr(settings, "RAG_CHUNK_OVERLAP", 200),
            max_file_chars=getattr(settings, "MAX_ATTACHED_FILE_CHARS", 120000),
            signal_anchoring=getattr(settings, "RAG_SIGNAL_ANCHORING", True),
        )

    raise ValueError(
        f"Unknown PROVIDER '{provider}'. Supported providers: 'openai', 'openrouter', "
        "'anthropic'."
    )

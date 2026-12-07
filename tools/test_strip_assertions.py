"""Offline checks for RTL assertion stripping. No API calls.

Synthetic cases cover each construct and the ways a naive stripper breaks: a
macro mentioned in a comment with an unclosed parenthesis, parentheses inside
string literals, identifiers that merely contain "assert", and the implementation
branch of a verification `ifdef. The real-design checks then strip all four
OpenTitan designs and confirm no golden assertion survives, driver logic is kept
apart from assertion-only helpers, and an end-to-end knowledge-base build retrieves
no assertion text.
"""
import glob
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config.providers as prov

ok = fail = 0


def check(label, got, want):
    global ok, fail
    if got == want:
        ok += 1
        print(f"  PASS  {label}")
    else:
        fail += 1
        print(f"  FAIL  {label}: got {got!r}, want {want!r}")


def strip(text):
    return prov.strip_assertions(text)[0]


def lines(text):
    return text.count("\n")


# --------------------------------------------------------------------------- #
print("\n1. Macros")
src = """module m;
  assign a = b & c;
  `ASSERT(OneLine_A, a |-> b, clk_i, !rst_ni)
  `ASSERT_KNOWN(Multi_A,
      (x && (y || z)) |=> w)
  `ASSUME(Assume_A, en |-> req);
  `ASSERT_PRIM_FSM_ERROR_TRIGGER_ALERT(FsmCheck_A, u_fsm, alert_tx_o[0])
  assign d = e;
endmodule
"""
out, stats = prov.strip_assertions(src)
check("all four macros removed", prov.count_assertions(out), 0)
check("stats count", stats["assertions"], 4)
check("driver logic kept", ("assign a = b & c;" in out, "assign d = e;" in out), (True, True))
check("trailing semicolon removed", "; \n" in out or ";\n  \n" in out or "Assume_A" not in out, True)
check("line count preserved", lines(out), lines(src))
check("names gone", any(n in out for n in ("OneLine_A", "Multi_A", "Assume_A", "FsmCheck_A")), False)

src = """  // TODO: `ASSERT(Commented_A, foo
  assign kept = 1'b1;
  `ASSERT(Str_A, msg == "a (b" |-> ok)
  assign also_kept = x;
"""
out = strip(src)
check("unclosed macro in a comment does not eat code", "assign kept = 1'b1;" in out, True)
check("comment text itself is kept", "// TODO: `ASSERT(Commented_A, foo" in out, True)
check("parenthesis inside a string handled", ("Str_A" not in out, "assign also_kept = x;" in out), (True, True))

src = """  initial begin : p_check
    perm = '0;
    `ASSERT_I(Perm_A, &perm)
  end
"""
out = strip(src)
check("macro inside initial block removed, block kept",
      ("Perm_A" not in out, "initial begin : p_check" in out, "end" in out), (True, True, True))


# --------------------------------------------------------------------------- #
print("\n2. Native assertions")
src = """module n;
  assign assert_en = 1'b1;
  always_comb begin
    case (s)
      default: next = IDLE;
    endcase
  end
  assert property (@(posedge clk) a |-> b);
  Label_A: assert property (@(posedge clk) disable iff (!rst) req |=> ack) else $error("bad (x)");
  assume property (@(posedge clk) stable);
  cover property (@(posedge clk) done);
  always_ff @(posedge clk) begin
    assert (q != 0) else begin
      $error("zero");
    end
    q <= d;
  end
  assert final (x == y);
endmodule
"""
out, stats = prov.strip_assertions(src)
check("no native assertion left", prov.count_assertions(out), 0)
check("six native statements counted", stats["assertions"], 6)
check("label removed with its assertion", "Label_A" in out, False)
check("else-action removed", "$error" in out, False)
check("begin/end action removed, flop logic kept", "q <= d;" in out, True)
check("identifier containing 'assert' untouched", "assign assert_en = 1'b1;" in out, True)
check("case default label untouched", "default: next = IDLE;" in out, True)
check("line count preserved", lines(out), lines(src))


# --------------------------------------------------------------------------- #
print("\n3. Declarations")
src = """  property p_req_ack;
    @(posedge clk) req |=> ack;
  endproperty : p_req_ack
  sequence s_burst;
    valid [*3];
  endsequence
  assign z = y;
"""
out, stats = prov.strip_assertions(src)
check("property and sequence declarations removed", (stats["declarations"], "p_req_ack" in out, "s_burst" in out), (2, False, False))
check("logic after declarations kept", "assign z = y;" in out, True)


# --------------------------------------------------------------------------- #
print("\n4. Verification-only regions")
src = """  assign impl = a;
`ifdef INC_ASSERT
  logic helper_q;
  always_ff @(posedge clk) helper_q <= impl;
  `ASSERT(Helper_A, helper_q |-> impl)
`else
  assign tie_off = 1'b0;
`endif
`ifndef SYNTHESIS
  initial begin perm = '0; end
`endif
`ifdef SYNTHESIS
  assign synth_only = b;
`else
  initial $display("sim");
`endif
`ifdef SOME_FEATURE
  assign feature = c;
`endif
  assign after = d;
"""
out, stats = prov.strip_assertions(src)
check("three verification regions", stats["verification_regions"], 3)
check("INC_ASSERT helper logic removed", "helper_q" in out, False)
check("INC_ASSERT else branch kept", "assign tie_off = 1'b0;" in out, True)
check("ifndef SYNTHESIS branch removed", "perm = '0" in out, False)
check("ifdef SYNTHESIS then-branch kept, sim else removed",
      ("assign synth_only = b;" in out, "$display" in out), (True, False))
check("unrelated ifdef untouched", ("`ifdef SOME_FEATURE" in out, "assign feature = c;" in out), (True, True))
check("code after regions kept", ("assign impl = a;" in out, "assign after = d;" in out), (True, True))
check("line count preserved", lines(out), lines(src))

src = """`ifdef INC_ASSERT
`ifdef INNER
  assign inner = 1;
`endif
  `ASSERT(Nested_A, x)
`endif
  assign outside = 2;
"""
out = strip(src)
check("nested ifdef inside a verification region removed with it",
      ("inner" in out, "Nested_A" in out, "assign outside = 2;" in out), (False, False, True))


# --------------------------------------------------------------------------- #
print("\n5. Real OpenTitan designs")
DES = {"aes": "aes_all_svas.txt", "opentitan_i2c": "i2c_all_svas.txt",
       "spi_device": "spi_device_all_svas.txt", "sysrst_ctrl": "sysrst_ctrl_all_svas.txt"}
norm = lambda s: re.sub(r"\s+", "", s)
strip_annot = lambda s: re.sub(r"\s*//\s*module=.*$", "", s)
lost_drivers = {}
for d, f in DES.items():
    gold = [l.strip() for l in open(f"designs/{d}/sva/{f}", encoding="utf-8") if l.strip()]
    removed = remaining = 0
    original_all = clean_all = ""
    for p in sorted(glob.glob(f"designs/{d}/rtl/*.sv")):
        text = open(p, encoding="utf-8", errors="replace").read()
        clean, stats = prov.strip_assertions(text)
        check(f"{d}/{os.path.basename(p)} line count", lines(clean), lines(text))
        removed += stats["assertions"]
        remaining += prov.count_assertions(clean)
        original_all += text + "\n"
        clean_all += clean + "\n"
    check(f"{d}: nothing left", remaining, 0)
    check(f"{d}: no golden assertion body survives",
          sum(1 for g in gold if norm(strip_annot(g)) in norm(clean_all)), 0)
    drivers = lambda t: set().union(*[prov.driver_identifiers(ln) for ln in prov._mask_code(t).split("\n")])
    lost = sorted(drivers(original_all) - drivers(clean_all))
    lost_drivers[d] = lost
    print(f"        {d}: {removed} assertions removed; driver names lost: {lost}")

# Every lost driver must be assertion-only helper logic: declared nowhere except
# inside a verification region.
for d, lost in lost_drivers.items():
    outside = []
    for name in lost:
        for p in glob.glob(f"designs/{d}/rtl/*.sv"):
            text = open(p, encoding="utf-8", errors="replace").read()
            masked = prov._mask_code(text)
            spans = [s for region in prov._verification_regions(masked) for s in region]
            for m in re.finditer(r"\b" + re.escape(name) + r"\b", masked):
                line = masked[masked.rfind("\n", 0, m.start()) + 1: masked.find("\n", m.start())]
                if name in prov.driver_identifiers(line) and not any(a <= m.start() < b for a, b in spans):
                    outside.append(name)
    check(f"{d}: lost drivers are all assertion-only helpers", sorted(set(outside)), [])


# --------------------------------------------------------------------------- #
print("\n6. End-to-end: stripped RTL knowledge base in a real run directory")
import config.runs as runs
import config.settings as setgs

cfg = setgs.RunConfig(RTL_CHECKING=True, RTL_STRIP_ASSERTIONS=True, PROPERTY_ALIGNMENT=False,
                      PROPERTY_BANK_ALIGNMENT=False)
manager = runs.RunManager()
manager.create_run("opentitan_i2c", settings=cfg, run_tag="StripProbe")
ctx = manager.run_state.context
run_dir = Path(ctx.run_dir)
try:
    manifest = json.loads((run_dir / "rtl_assertion_strip.json").read_text(encoding="utf-8"))
    check("manifest: remaining 0", manifest["remaining"], 0)
    check("manifest: assertions removed", manifest["total_removed"] > 0, True)
    kb = ctx.knowledge_bases[cfg.RAG_RTL_KB_NAME]
    indexed = [Path(f["path"]).parent.name for f in kb["files"]]
    check("indexed files come from the stripped copies", set(indexed), {f"{cfg.RAG_RTL_KB_NAME}_stripped"})
    index = ctx.client.local_stores[kb["vector_store_id"]]["index"]
    gold = [l.strip() for l in open("designs/opentitan_i2c/sva/i2c_all_svas.txt", encoding="utf-8") if l.strip()]
    leaks = sum(1 for g in gold
                if norm(strip_annot(g)) in norm("".join(h["text"] for h in index.search(g, limit=15))))
    check("golden self-leak through the real KB", leaks, 0)
    any_macro = sum(1 for c in index.chunks if prov.count_assertions(c.text))
    check("no indexed chunk contains an assertion", any_macro, 0)
finally:
    shutil.rmtree(run_dir, ignore_errors=True)

cfg_off = setgs.RunConfig(RTL_CHECKING=True, RTL_STRIP_ASSERTIONS=False, PROPERTY_ALIGNMENT=False,
                          PROPERTY_BANK_ALIGNMENT=False)
manager = runs.RunManager()
manager.create_run("opentitan_i2c", settings=cfg_off, run_tag="StripProbeOff")
ctx = manager.run_state.context
try:
    check("setting off: no manifest (original RTL indexed)",
          (Path(ctx.run_dir) / "rtl_assertion_strip.json").exists(), False)
finally:
    shutil.rmtree(ctx.run_dir, ignore_errors=True)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)

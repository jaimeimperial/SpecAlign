"""Offline checks for the RTL refinement loop. No API calls.

Verifies the routing logic that decides WHICH items each refiner touches, since
that is where the spec and RTL levels can silently overlap or leave a gap.
"""
import sys, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)

import config.stages as stg
import config.svaclass as sc
from config.settings import RunConfig

ok = fail = 0
def check(label, got, want):
    global ok, fail
    if got == want:
        ok += 1; print(f"  PASS  {label}")
    else:
        fail += 1; print(f"  FAIL  {label}: got {got!r}, want {want!r}")


def sva(i, verdict, level=None, queued=False):
    s = sc.SVA(id=i, text=f"sva{i}", original_text=f"sva{i}")
    s.verdict = verdict
    s.verdict_level = level
    s.awaiting_rtl_recheck = queued
    return s


print("\n1. Item routing: which refiner claims which item")
spec_ref = stg.InconsistencyAnalysis(input_attr="sva")
rtl_ref = stg.RTLInconsistencyAnalysis(input_attr="sva")
rtl_chk = stg.RTLAlignmentChecking(input_attr="sva")

cases = [
    ("spec CONTRADICTS",      sva(1, 0, "spec"), True,  False, False),
    ("spec ENTAILS",          sva(2, 1, "spec"), False, False, False),
    ("spec UNKNOWN",          sva(3, 2, "spec"), False, False, True),
    ("RTL CONTRADICTS",       sva(4, 0, "rtl"),  False, True,  False),
    ("RTL ENTAILS",           sva(5, 1, "rtl"),  False, False, False),
    ("RTL UNKNOWN",           sva(6, 2, "rtl"),  False, False, True),
    ("refined, queued",       sva(7, 0, "rtl", queued=True), False, True, True),
]
print(f"  {'item':22s} {'spec refiner':>13s} {'rtl refiner':>12s} {'rtl check':>10s}")
for label, item, want_spec, want_rtl, want_chk in cases:
    g = (spec_ref.should_refine(item), rtl_ref.should_refine(item),
         rtl_chk.should_check(item))
    print(f"  {label:22s} {str(g[0]):>13s} {str(g[1]):>12s} {str(g[2]):>10s}")
    check(f"    routing {label}", g, (want_spec, want_rtl, want_chk))

print("\n2. No item is claimed by BOTH refiners")
both = [l for l, i, *_ in cases
        if spec_ref.should_refine(i) and rtl_ref.should_refine(i)]
check("  disjoint refiners", both, [])

print("\n3. RTL UNKNOWN is refined by neither (goes to manual review)")
u = sva(9, 2, "rtl")
check("  spec refiner skips", spec_ref.should_refine(u), False)
check("  rtl refiner skips", rtl_ref.should_refine(u), False)

print("\n4. Knowledge bases per purpose")
cfg = RunConfig()
ctx = types.SimpleNamespace(settings=cfg, knowledge_bases={"spec": {}, "rtl": {}})
state = types.SimpleNamespace(context=ctx)
spec_kbs = spec_ref.default_kb_names(state, purpose=spec_ref.inconsistency_purpose())
rtl_kbs = rtl_ref.default_kb_names(state, purpose=rtl_ref.inconsistency_purpose())
print(f"  spec refiner -> {spec_kbs}")
print(f"  rtl refiner  -> {rtl_kbs}")
check("  spec refiner excludes rtl", cfg.RAG_RTL_KB_NAME in spec_kbs, False)
check("  rtl refiner has spec", cfg.RAG_SPEC_KB_NAME in rtl_kbs, True)
check("  rtl refiner has rtl", cfg.RAG_RTL_KB_NAME in rtl_kbs, True)

print("\n5. Prompts resolve and differ between levels")
sp_a, sp_r, sp_i = spec_ref.system_prompts()
rt_a, rt_r, rt_i = rtl_ref.system_prompts()
check("  analysis prompts differ", sp_a != rt_a, True)
check("  refine prompt shared", sp_r == rt_r, True)
check("  input prefixes differ", sp_i != rt_i, True)
check("  rtl prompt mentions divergence", "DIVERGENCE" in rt_a, True)
check("  rtl prompt says evidence not oracle", "NOT an oracle" in rt_a, True)

print("\n6. Retrieval query leads with the SVA for the RTL refiner")
item = sc.SVA(id=1, text="`ASSERT(X, a |-> b)", original_text="x", nl_summary="when a then b")
q_spec = spec_ref.feedback_query(item, "when a then b", "trace")
q_rtl = rtl_ref.feedback_query(item, "when a then b", "trace")
check("  spec query omits sva", "`ASSERT" not in q_spec, True)
check("  rtl query starts with sva", q_rtl.startswith("`ASSERT"), True)

print("\n7. Settings present with sane defaults")
check("  RTL_REFINEMENT", cfg.RTL_REFINEMENT, True)
check("  RTL_ITERATIONS", cfg.RTL_ITERATIONS, 3)
check("  Item flag default", sc.SVA(id=1, text="x", original_text="x").awaiting_rtl_recheck, False)

print("\n8. Re-check pass takes ONLY refined items")
rtl_chk._recheck_only = False
check("  first pass takes spec UNKNOWN", rtl_chk.should_check(sva(1, 2, "spec")), True)
check("  first pass takes queued", rtl_chk.should_check(sva(2, 0, "rtl", queued=True)), True)
# On a re-check an RTL UNKNOWN must NOT be dragged along again: its text and its
# evidence are unchanged, so only model noise could move the verdict.
rtl_chk._recheck_only = True
check("  recheck skips RTL UNKNOWN", rtl_chk.should_check(sva(3, 2, "rtl")), False)
check("  recheck takes queued", rtl_chk.should_check(sva(4, 0, "rtl", queued=True)), True)
check("  recheck skips RTL ENTAILS", rtl_chk.should_check(sva(5, 1, "rtl")), False)
rtl_chk._recheck_only = False

print("\n9. Loop terminates and leaves settled items alone")
items = {1: sva(1, 0, "rtl"), 2: sva(2, 2, "rtl"), 3: sva(3, 1, "rtl")}
st = types.SimpleNamespace(context=ctx, svas=items)
rounds, MAX = 0, 3
for _ in range(MAX):
    todo = rtl_ref.pending(st)
    if not todo:
        break
    rounds += 1
    for it in todo:                        # simulate refine, then a successful re-check
        it.verdict, it.verdict_level, it.awaiting_rtl_recheck = 1, "rtl", False
check("  loop ran once then stopped", rounds, 1)
check("  contradicted item resolved", items[1].verdict, 1)
check("  UNKNOWN untouched by refiner", items[2].verdict, 2)
check("  ENTAILS untouched", items[3].verdict, 1)

print("\n10. Loop stays bounded when refinement never succeeds")
stuck = {1: sva(1, 0, "rtl")}
st2 = types.SimpleNamespace(context=ctx, svas=stuck)
rounds = 0
for _ in range(MAX):
    if not rtl_ref.pending(st2):
        break
    rounds += 1                            # verdict stays 0: no progress
check("  bounded by RTL_ITERATIONS", rounds, MAX)

print("\n11. Refinement preserves the // module= annotation")
# The live run lost it: the refine prompt asks for the assertion alone, the
# model dropped the trailing comment, and the re-check then retrieved without
# module scoping -- a correctly-refined assertion still came back UNKNOWN.
ann = sc.SVA(id=1,
             text="`ASSERT(en2addrHit, a |-> !$onehot0(h), clk_i, !rst_ni)  // module=i2c_reg_top",
             original_text="x")
out = rtl_ref.preserve_annotation(ann, "`ASSERT(en2addrHit, a |-> $onehot0(h), clk_i, !rst_ni)")
check("  annotation re-attached", "// module=i2c_reg_top" in out, True)
check("  assertion body kept", "$onehot0(h)" in out and "!$onehot0" not in out, True)

kept = rtl_ref.preserve_annotation(ann, "`ASSERT(x, b)  // module=i2c_reg_top")
check("  not duplicated when present", kept.count("// module=") , 1)

plain = sc.SVA(id=2, text="`ASSERT(x, a |-> b)", original_text="y")
check("  no annotation to add is fine",
      rtl_ref.preserve_annotation(plain, "`ASSERT(x, a |-> c)"), "`ASSERT(x, a |-> c)")
check("  empty refinement passes through",
      rtl_ref.preserve_annotation(ann, ""), "")
check("  spec refiner preserves it too",
      "// module=i2c_reg_top" in spec_ref.preserve_annotation(ann, "`ASSERT(x, b)"), True)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)

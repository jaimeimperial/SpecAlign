"""Resume the four designs from the RTL stage, reusing an earlier run's spec results.

The spec loop is deterministic in code but stochastic in output, so re-running it
would change the escalated set and confound a comparison of the two things that
actually changed: signal validation and RTL refinement. This reconstructs each
item's post-spec state from the previous run's artifacts, then runs only

    SignalValidation -> RTL pass -> RTL refinement (xN) -> evidence

Everything the reconstruction needs is in the previous run directory; the one
exception is `nl_summary`, which is written to no output file and is therefore
regenerated (one cheap non-reasoning call per item the RTL pass takes).

The earlier run is the newest `designs/<d>/runs/SVALoop_*` directory, which is
what tools/run_sva_loop_all.py writes; pin a different one in SOURCE_RUNS.

    python tools/resume_rtl.py --dry-run     # show what would be reconstructed
    python tools/resume_rtl.py               # all four designs
"""

import argparse
import csv
import io
import json
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config.runs as runs
import config.settings as setgs
import config.stages as stg
import config.svaclass as sc

# Optional pins: design -> name of the run directory whose spec results are
# reused, e.g. "uart": "SVALoop_<timestamp>". A design that is not listed uses
# its newest SVALoop_* run (see source_run).
SOURCE_RUNS = {}
DESIGNS = ["uart", "sockit", "APB", "openmsp430"]
LABEL = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN"}
OUT = ROOT / "analysis" / "sva_loop_resume_rtlref.json"
PRICES = {"claude-opus-5": (5e-6, 25e-6), "claude-sonnet-5": (2e-6, 10e-6)}


def settings(model, reasoning_strength, rtl_iterations, provider="anthropic",
             batch=False, item_workers=None, cache=False, cache_ttl=None,
             cache_scope=None):
    """The source run's settings, plus the changes under test.

    Provider is a parameter because the Anthropic key ran out of credit and the
    funded route is OpenRouter; the run records which one was used, since a
    change of provider or model version breaks comparability with the UART run
    that completed on Anthropic direct.
    """
    extra = {}
    if provider == "anthropic":
        extra["ANTHROPIC_MODEL"] = model
        extra["ANTHROPIC_MAX_TOKENS"] = 32000
    if batch:
        extra["BATCH_MODE"] = True
        # claude-opus-5.5:batch refuses "reasoning disabled" and fails the whole
        # batch. Where the pipeline wants no reasoning (the NL-summary step),
        # ask for the least it will accept instead; the verdict calls are
        # unaffected and still run at REASONING_STRENGTH.
        extra["REASONING_MIN_EFFORT"] = "low"
    if cache:
        extra["PROMPT_CACHING"] = True
        extra["PROMPT_CACHE_SCOPE"] = cache_scope or "system"
        # Batch rounds usually run further apart than the 5-minute default
        # lifetime -- at "5m" every round rewrites the
        # entry and never reads it, which costs MORE than not caching at all.
        # "1h" is the only setting that makes caching and batch combine.
        extra["PROMPT_CACHE_TTL"] = cache_ttl or ("1h" if batch else "5m")
    return setgs.RunConfig(
        PROVIDER=provider, MODEL=model,
        REASONING_STRENGTH=reasoning_strength,
        PROPERTY_ALIGNMENT=False, PROPERTY_BANK_ALIGNMENT=False,
        SVA_ALIGNMENT=True, SVA_ITERATIONS=2, EVIDENCE=False,
        RTL_CHECKING=True, RTL_STRIP_ASSERTIONS=True,
        # --- the two changes ---
        RTL_REFINEMENT=True, RTL_ITERATIONS=rtl_iterations,
        SIGNAL_VALIDATION=True,
        RTL_TOP_K=15, RTL_QUERY_MODE="sva", RAG_SIGNAL_ANCHORING=True,
        RAG_ENABLED=True, RAG_TOP_K=6, RAG_STRICT_CONTEXT=True,
        REASONING_PATH_NUM=3, USAGE_STATS=False,
        # Batch coalesces whatever is in flight; four workers would mean
        # batches four deep. Threads here are only blocked on a future.
        ITEM_WORKERS=item_workers or (64 if batch else 4),
        **extra,
    )


usage = {"calls": 0, "input": 0, "output": 0}
usage_lock = threading.Lock()


def meter(provider="anthropic"):
    """Patch whichever adapter is actually installed.

    Batch mode swaps in BatchingResponses; patching only _Responses would report
    zero calls and zero cost, which is exactly what happened on the first batch
    run of the golden set.
    """
    if provider == "anthropic":
        import config.anthropic_provider as anthropic_provider
        targets = [anthropic_provider._AnthropicResponses]
    else:
        import config.providers as providers
        import config.batch_provider as batch_provider
        targets = [providers._Responses, batch_provider.BatchingResponses]
    originals = [(t, t.create) for t in targets]

    def make(original):
        def metered(self, *args, **kwargs):
            r = original(self, *args, **kwargs)
            with usage_lock:
                usage["calls"] += 1
                usage["input"] += getattr(r.usage, "input_tokens", 0) or 0
                usage["output"] += getattr(r.usage, "output_tokens", 0) or 0
            return r
        return metered

    for t, o in originals:
        t.create = make(o)
    return lambda: [setattr(t, "create", o) for t, o in originals]


def openrouter_credit():
    """(used, limit_remaining) on the key, or (None, None) if unavailable.

    The key carries a hard spend cap. Checking between designs turns "the run
    died mid-design on a billing error" into "the run stopped cleanly before
    starting one it could not pay for".
    """
    import json as _json
    import os as _os
    import urllib.request as _url
    key = _os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None, None
    try:
        req = _url.Request("https://openrouter.ai/api/v1/key",
                           headers={"Authorization": f"Bearer {key}"})
        d = _json.load(_url.urlopen(req, timeout=30))["data"]
        return d.get("usage"), d.get("limit_remaining")
    except Exception:
        return None, None


def openrouter_price(model):
    """(prompt, completion) price per token for `model`, or (None, None)."""
    import json as _json
    import urllib.request as _url
    try:
        data = _json.load(_url.urlopen(
            "https://openrouter.ai/api/v1/models", timeout=30))["data"]
        m = next(x for x in data if x["id"] == model)
        return float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])
    except Exception as exc:
        print(f"[warn] pricing unavailable for {model}: {exc}")
        return None, None


# ---- reading the previous run -------------------------------------------------

def _verdicts(path):
    """{item_id: verdict} from an alignment stage's results file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return {int(m.group(1)): int(m.group(2)) for m in
            re.finditer(r"^ID (\d+) - .*?\nVERDICT:\n(\d)", text, re.S | re.M)}


def _traces(path):
    """{item_id: (reasoning, retrieved_context)} from an alignment results file.

    EvidenceExtraction reads the reasoning off the item's most recent
    StageResult, so a resumed item needs one: without it, an item the spec pass
    resolved has an empty results_by_stage and `next(reversed(...))` raises.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in re.finditer(
            r"^ID (\d+) - .*?\nREASONING:\n(.*?)\nRETRIEVED CONTEXT:\n(.*?)\nVERDICT:\n\d",
            text, re.S | re.M):
        out[int(m.group(1))] = (m.group(2).strip(), m.group(3).strip())
    return out


def _stage_file(stage_dir):
    return next(iter(sorted(stage_dir.glob("*.txt"))), None)


def source_run(design):
    """The run whose spec results are reused: the pinned one, else the latest.

    Pin a run in SOURCE_RUNS so a rerun always resumes from the same place;
    otherwise the newest SVALoop_* run of the design is used.
    """
    runs_dir = ROOT / "designs" / design / "runs"
    if design in SOURCE_RUNS:
        return runs_dir / SOURCE_RUNS[design]
    candidates = sorted(p for p in runs_dir.glob("SVALoop*")
                        if p.is_dir() and not p.name.startswith("SVALoopResume"))
    if not candidates:
        raise FileNotFoundError(f"{design}: no SVALoop* run to resume from in {runs_dir}")
    return candidates[-1]


def read_previous(design):
    """Everything needed to rebuild post-spec state, from the source run."""
    src = source_run(design)
    if not src.is_dir():
        raise FileNotFoundError(f"{design}: source run missing: {src}")

    passes, traces, last_stage_name = [], {}, None
    for stage_dir in sorted(src.glob("SVA_Alignment_Checking_*"),
                            key=lambda p: int(p.name.rsplit("_", 1)[1])):
        f = _stage_file(stage_dir)
        if f:
            passes.append((stage_dir.name, _verdicts(f)))
            traces.update(_traces(f))   # later passes overwrite earlier ones
            last_stage_name = stage_dir.name
    if not passes:
        raise RuntimeError(f"{design}: no spec alignment results in {src}")

    refines = []
    for stage_dir in sorted(src.glob("SVA_Inconsistency_Analysis_*"),
                            key=lambda p: int(p.name.rsplit("_", 1)[1])):
        f = _stage_file(stage_dir)
        if not f:
            continue
        rewrites = {int(m.group(1)): m.group(3).strip() for m in re.finditer(
            r"^ID (\d+) - Original:\n(.*?)\nREFINED:\n(.*?)\n",
            f.read_text(encoding="utf-8", errors="replace"), re.S | re.M)}
        refines.append((stage_dir.name, rewrites))

    return {"src": src, "passes": passes, "refines": refines,
            "traces": traces, "last_stage": last_stage_name}


def apply_previous(state, prev, design):
    """Overlay the reconstructed post-spec state onto freshly loaded SVAs."""
    initial = prev["passes"][0][1]
    final = dict(initial)
    for _, verdicts in prev["passes"][1:]:
        final.update(verdicts)

    latest_text = {}
    for _, rewrites in prev["refines"]:
        latest_text.update(rewrites)

    missing = [i for i in state.svas if i not in final]
    if missing:
        raise RuntimeError(f"{design}: no reconstructed verdict for {len(missing)} item(s), "
                           f"e.g. {missing[:5]}")

    traces = prev.get("traces", {})
    last_stage = prev.get("last_stage") or "SVA_Alignment_Checking_0"
    for item_id, item in state.svas.items():
        item.initial_spec_verdict = initial.get(item_id)
        item.verdict = final[item_id]
        item.spec_verdict = final[item_id]
        item.verdict_level = "spec"
        if item_id in latest_text:
            item.text = latest_text[item_id]

        # Stand in for the spec pass's StageResult. EvidenceExtraction reads the
        # reasoning off the item's most recent result, and an item the spec pass
        # resolved would otherwise carry none at all.
        reasoning, retrieved = traces.get(item_id, ("", ""))
        item.set_result(sc.StageResult(
            stage=last_stage, output_text=item.text, reasoning=reasoning,
            final_verdict=final[item_id], retrieved_context=retrieved,
            check_level="spec",
        ))

    # Seed the history with what the spec loop did, marked as reconstructed so
    # the summary never presents reused numbers as freshly measured.
    def counts_of(verdicts):
        c = {0: 0, 1: 0, 2: 0}
        merged = dict(initial)
        merged.update(verdicts)
        for v in merged.values():
            if v in c:
                c[v] += 1
        return c

    note = f"reconstructed from {source_run(design).name}"
    running = {}
    step = 0
    for idx, (name, verdicts) in enumerate(prev["passes"]):
        running.update(verdicts)
        c = counts_of(running)
        total = len(state.svas) or 1
        step += 1
        state.history.append({
            "step": step, "stage": name, "action": "spec alignment check",
            "acted_on": len(verdicts), "entails": c[1], "contradicts": c[0],
            "unknown": c[2], "not_checked": 0,
            "score": round(c[1] / total, 4), "reconstructed": True, "note": note,
        })
        if idx < len(prev["refines"]):
            rname, rewrites = prev["refines"][idx]
            step += 1
            state.history.append({
                "step": step, "stage": rname, "action": "spec refinement",
                "acted_on": len(rewrites), "entails": c[1], "contradicts": c[0],
                "unknown": c[2], "not_checked": 0,
                "score": round(c[1] / total, 4), "reconstructed": True, "note": note,
            })

    return {"initial": initial, "final": final, "rewritten": len(latest_text)}


# ---- resuming from a partial resume (RTL pass already done) -------------------

def partial_run(design):
    """The most recent SVALoopResume_* run that actually has an RTL pass to reuse.

    Presence of the results file is the selection criterion, not recency alone:
    this runs after create_run() has already made the current run's directory,
    so "newest" would otherwise select the empty directory we are writing into.
    """
    runs_dir = ROOT / "designs" / design / "runs"
    candidates = [p for p in sorted(runs_dir.glob("SVALoopResume_*"))
                  if p.is_dir()
                  and (p / "SVA_RTL_Alignment_Checking_0" / "results.csv").exists()]
    return candidates[-1] if candidates else None


def _rows(path):
    if not path.exists():
        return []
    return list(csv.DictReader(io.open(path, encoding="utf-8", errors="replace",
                                       newline="")))


def read_partial(design):
    """Signal validation and the first RTL pass from an interrupted resume.

    Those two stages are the expensive part and they completed before the run
    died in refinement; re-buying every RTL verdict to reach the same state
    would cost more than the refinement itself.
    """
    src = partial_run(design)
    if src is None:
        raise FileNotFoundError(f"{design}: no SVALoopResume_* run to continue from")

    signal = {}
    for r in _rows(src / "SVA_Signal_Validation" / "results.csv"):
        signal[int(r["item_id"])] = {
            "status": (r.get("signal_status") or "").strip() or None,
            "text": r.get("output_text") or "",
            "unknown": _literal(r.get("unknown_signals"), []),
            "repaired": _literal(r.get("repaired_signals"), {}),
        }

    rtl = {}
    rtl_dir = src / "SVA_RTL_Alignment_Checking_0"
    for r in _rows(rtl_dir / "results.csv"):
        if r.get("check_level") != "rtl":
            continue
        verdict = str(r.get("final_verdict", "")).strip()
        if verdict not in ("0", "1", "2"):
            continue
        rtl[int(r["item_id"])] = {
            "verdict": int(verdict),
            "reasoning": r.get("reasoning") or "",
            "retrieved": r.get("retrieved_context") or "",
        }
    if not rtl:
        raise RuntimeError(f"{design}: {src.name} has no completed RTL pass to continue from")

    return {"src": src, "signal": signal, "rtl": rtl}


def _literal(text, default):
    try:
        import ast
        value = ast.literal_eval(text) if text else default
        return value if isinstance(value, type(default)) else default
    except (ValueError, SyntaxError):
        return default


def apply_partial(state, partial, design):
    """Restore signal-validation and first-RTL-pass state onto the items."""
    signal, rtl = partial["signal"], partial["rtl"]

    for item_id, item in state.svas.items():
        s = signal.get(item_id)
        if s:
            item.signal_status = s["status"]
            item.unknown_signals = s["unknown"]
            item.repaired_signals = s["repaired"]
            item.wellformed = s["status"] in ("ok", "repaired") if s["status"] else None
            if s["repaired"] and s["text"]:
                item.text_before_repair = item.text
                item.text = s["text"]

        r = rtl.get(item_id)
        if r:
            item.verdict = r["verdict"]
            item.verdict_level = "rtl"
            item.initial_rtl_verdict = r["verdict"]
            item.set_result(sc.StageResult(
                stage="SVA_RTL_Alignment_Checking_0", output_text=item.text,
                reasoning=r["reasoning"], final_verdict=r["verdict"],
                retrieved_context=r["retrieved"], check_level="rtl",
            ))

    counts = {0: 0, 1: 0, 2: 0}
    for v in (r["verdict"] for r in rtl.values()):
        counts[v] += 1
    malformed = sum(1 for i in state.svas.values() if i.wellformed is False)
    repaired = sum(1 for i in state.svas.values() if i.signal_status == "repaired")

    note = f"reconstructed from {partial['src'].name}"
    total = len(state.svas) or 1

    def dist():
        c = {0: 0, 1: 0, 2: 0}
        for i in state.svas.values():
            if i.verdict in c:
                c[i.verdict] += 1
        return c

    d = dist()
    step = len(state.history)
    state.history.append({
        "step": step + 1, "stage": "SVA_Signal_Validation",
        "action": "signal validation", "acted_on": len(signal),
        "entails": d[1], "contradicts": d[0], "unknown": d[2], "not_checked": 0,
        "score": round(d[1] / total, 4), "reconstructed": True,
        "repaired": repaired, "invented": malformed, "spec_only": 0, "note": note,
    })
    state.history.append({
        "step": step + 2, "stage": "SVA_RTL_Alignment_Checking_0",
        "action": "rtl alignment check", "acted_on": len(rtl),
        "entails": d[1], "contradicts": d[0], "unknown": d[2], "not_checked": 0,
        "score": round(d[1] / total, 4), "reconstructed": True, "note": note,
    })
    return {"rtl_judged": len(rtl), "contradicts": counts[0],
            "malformed": malformed, "repaired": repaired}


class _SummaryForRefinement(stg.RTLAlignmentChecking):
    """Regenerates nl_summary for the items refinement is about to touch.

    `nl_summary` is persisted nowhere, and the RTL refiner puts it in both the
    feedback prompt and the retrieval query. The stage's own should_check takes
    spec-UNKNOWNs, which these items no longer are, so it is widened here.
    Summaries are one cheap non-reasoning call each.
    """

    def should_check(self, item):
        return (getattr(item, "wellformed", None) is not False
                and item.verdict == 0 and item.verdict_level == "rtl")


def refine_only(manager, state, rtl_iterations, summaries_only=False, limit=None):
    """The refinement half of rtl_alignment(), for an already-judged RTL pass."""
    stage = manager.rtl_stages["sva"]
    refiner = manager.rtl_refine_stages["sva"]

    pending = refiner.pending(state)
    print(f"[INFO]: {len(pending)} RTL-contradicted item(s) to refine")
    if pending:
        summariser = _SummaryForRefinement(input_attr="sva")
        summariser.summary_generation(state)

    if summaries_only:
        print("[INFO]: --summaries-only: summaries are persisted; stopping before "
              "refinement", flush=True)
        return

    if limit is not None and len(pending) > limit:
        # Cap the refinement set for a costing run. Done by withholding the
        # excess rather than by mutating verdicts, so nothing about the items
        # themselves is altered.
        keep = {i.id for i in pending[:limit]}
        original_should = type(refiner).should_refine

        def capped(self, item):
            return original_should(self, item) and item.id in keep

        type(refiner).should_refine = capped
        print(f"[INFO]: --refine-limit {limit}: refining {len(keep)} of "
              f"{len(pending)} contradicted item(s)", flush=True)

    # The restored pass occupies iteration 0; continue numbering after it so the
    # stage directories read in the order they actually ran.
    stage.iteration = 1
    for _ in range(rtl_iterations):
        if not refiner.pending(state):
            break
        refiner.run(state)
        stage.run(state)
    stg.write_manual_review(state, "sva")


# ---- running ------------------------------------------------------------------

def run_design(design, model, reasoning_strength, rtl_iterations, from_partial=False,
               provider="anthropic", batch=False, item_workers=None, price=(None, None),
               cache_scope=None,
               cache=False, cache_ttl=None, summaries_only=False,
               refine_limit=None):
    before = dict(usage)
    t0 = time.time()

    prev = read_previous(design)
    # Read the partial run BEFORE create_run() adds another SVALoopResume_*
    # directory, so the source can never be the run we are about to write.
    partial = read_partial(design) if from_partial else None
    manager = runs.RunManager()
    tag = "SVALoopResume"
    if provider != "anthropic":
        tag += "_" + model.split("/")[-1].replace(":", "-")
    manager.create_run(design,
                       settings=settings(model, reasoning_strength, rtl_iterations,
                                         provider, batch, item_workers,
                                         cache, cache_ttl, cache_scope),
                       run_tag=tag)
    state = manager.run_state
    run_dir = Path(state.context.run_dir)

    state.load_from_text(dest=1)
    info = apply_previous(state, prev, design)
    print(f"[{design}] reconstructed {len(state.svas)} item(s) from "
          f"{prev['src'].name}; {info['rewritten']} carried a spec rewrite")
    esc = sum(1 for i in state.svas.values() if i.verdict == 2)
    print(f"[{design}] {esc} spec-UNKNOWN item(s) bound for signal validation")

    if from_partial:
        info2 = apply_partial(state, partial, design)
        print(f"[{design}] continuing from {partial['src'].name}: "
              f"{info2['rtl_judged']} RTL verdict(s) restored "
              f"({info2['contradicts']} contradicted, {info2['malformed']} malformed, "
              f"{info2['repaired']} case-repaired) -- not re-judged")
        refine_only(manager, state, rtl_iterations, summaries_only, refine_limit)
        if summaries_only:
            # Return here, not just out of refine_only: evidence extraction
            # below runs over every ENTAILS item and would spend hundreds of
            # calls on a run whose whole point was to bank the summaries.
            print(f"[{design}] summaries banked; stopping before evidence "
                  f"extraction", flush=True)
            return {"design": design, "run_dir": str(run_dir),
                    "summaries_only": True,
                    "summaries": len(state.svas),
                    "calls": usage["calls"] - before["calls"],
                    "input_tokens": usage["input"] - before["input"],
                    "output_tokens": usage["output"] - before["output"],
                    "minutes": round((time.time() - t0) / 60, 1)}
    else:
        # Only the RTL half, then evidence and the summaries.
        manager.rtl_alignment("sva")
    manager.sva_stages[2].run(state)
    history = stg.write_iteration_summary(state, "sva")
    comparison = stg.write_baseline_comparison(state, "sva")

    counts = {"ENTAILS": 0, "CONTRADICTS": 0, "UNKNOWN": 0}
    status = {}
    for item in state.svas.values():
        counts[LABEL[item.verdict]] += 1
        status[item.signal_status] = status.get(item.signal_status, 0) + 1

    calls = usage["calls"] - before["calls"]
    tin = usage["input"] - before["input"]
    tout = usage["output"] - before["output"]
    pin, pout = price if price[0] is not None else PRICES.get(model, (None, None))
    cost = round(tin * pin + tout * pout, 4) if pin else None
    n = len(state.svas)

    rec = {
        "design": design, "run_dir": str(run_dir),
        "resumed_from": str(prev["src"]), "model": model,
        "provider": provider, "batch": batch,
        "reasoning_strength": reasoning_strength, "rtl_iterations": rtl_iterations,
        "svas": n, "final_verdicts": counts,
        "alignment_score": round(counts["ENTAILS"] / n, 4) if n else None,
        "signal_status": status,
        "rtl_refine_rounds": sum(i.rtl_refine_rounds for i in state.svas.values()),
        "baseline_vs_final": comparison, "history": history,
        "calls": calls, "input_tokens": tin, "output_tokens": tout,
        "cost_usd": cost, "minutes": round((time.time() - t0) / 60, 1),
    }
    print(f"[{design}] done: {n} SVAs | {calls} calls | ${cost} | {rec['minutes']} min",
          flush=True)
    return rec


def save(results, model, rtl_iterations):
    done = list(results.values())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "purpose": "Resume of earlier SVA-loop runs from the RTL stage, with signal "
                   "validation and RTL refinement enabled. Spec-pass results are "
                   "reused so the comparison isolates those two changes.",
        "baseline_file": "sva_loop_all_designs.json",
        "model": model, "rtl_iterations": rtl_iterations,
        "reused": "Spec verdicts and spec-refined assertion text come from the "
                  "source run; nl_summary is regenerated (not persisted anywhere). "
                  "History rows for the spec loop are marked reconstructed.",
        "totals": {
            "svas": sum(r.get("svas") or 0 for r in done),
            "calls": sum(r.get("calls") or 0 for r in done),
            "input_tokens": sum(r.get("input_tokens") or 0 for r in done),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in done),
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in done), 4),
            "minutes": round(sum(r.get("minutes") or 0 for r in done), 1),
        },
        "designs": results,
    }, indent=1), encoding="utf-8")
    print(f"[saved] {OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--reasoning-strength", default="medium",
                    choices=["low", "medium", "high"])
    ap.add_argument("--rtl-iterations", type=int, default=3)
    ap.add_argument("--provider", default="anthropic",
                    choices=["anthropic", "openrouter"])
    ap.add_argument("--batch", action="store_true",
                    help="OpenRouter batch mode: ':batch' model at half price")
    ap.add_argument("--item-workers", type=int, default=None)
    ap.add_argument("--cache", action="store_true",
                    help="request prompt caching (batch defaults to a 1h TTL)")
    ap.add_argument("--cache-ttl", default=None, choices=["5m", "1h"])
    ap.add_argument("--cache-scope", default=None,
                    choices=["system", "system+context"])
    ap.add_argument("--summaries-only", action="store_true",
                    help="generate and persist NL summaries, then stop")
    ap.add_argument("--refine-limit", type=int, default=None,
                    help="refine at most N contradicted items (for costing)")
    ap.add_argument("--budget", type=float, default=None,
                    help="stop before starting a design if the key has less "
                         "than this much headroom left (USD)")
    ap.add_argument("--resume", action="store_true",
                    help="skip designs already present in the output file")
    ap.add_argument("--from-partial", action="store_true",
                    help="continue an interrupted resume: reuse its signal "
                         "validation and first RTL pass, and run only refinement")
    ap.add_argument("--dry-run", action="store_true",
                    help="verify the reconstruction without calling the API")
    args = ap.parse_args()

    if args.dry_run and args.from_partial:
        for d in args.designs:
            try:
                partial = read_partial(d)
            except (FileNotFoundError, RuntimeError) as exc:
                print(f"{d:12} {exc}")
                continue
            rtl = partial["rtl"]
            con = sum(1 for r in rtl.values() if r["verdict"] == 0)
            mal = sum(1 for v in partial["signal"].values()
                      if v["status"] in ("invented", "spec_only"))
            rep = sum(1 for v in partial["signal"].values() if v["status"] == "repaired")
            print(f"{d:12} from {partial['src'].name}: {len(rtl):5} RTL verdict(s) "
                  f"restored, {mal:4} malformed, {rep:3} case-repaired "
                  f"-> {con} item(s) to refine")
        print("\n[dry-run] no API calls made.")
        return

    if args.dry_run:
        for d in args.designs:
            prev = read_previous(d)
            initial = prev["passes"][0][1]
            final = dict(initial)
            for _, v in prev["passes"][1:]:
                final.update(v)
            rewrites = {}
            for _, r in prev["refines"]:
                rewrites.update(r)
            dist = {0: 0, 1: 0, 2: 0}
            for v in final.values():
                dist[v] += 1
            print(f"{d:12} items={len(final):5}  spec final: "
                  f"ENT={dist[1]:5} CON={dist[0]:5} UNK={dist[2]:5}  "
                  f"rewrites={len(rewrites):4}  passes={len(prev['passes'])}  "
                  f"-> {dist[2]} item(s) to validate + check")
        print("\n[dry-run] no API calls made.")
        return

    results = {}
    if OUT.exists():
        try:
            results = json.loads(OUT.read_text(encoding="utf-8")).get("designs", {})
        except (json.JSONDecodeError, OSError) as exc:
            backup = OUT.with_suffix(".corrupt.json")
            OUT.replace(backup)
            print(f"[warn] could not read {OUT.name} ({exc}); moved to {backup.name}")
        if results:
            print(f"[carry] keeping {len(results)} design(s) already in {OUT.name}")

    price = (None, None)
    if args.provider == "openrouter":
        model_id = args.model + (":batch" if args.batch and
                                 not args.model.endswith(":batch") else "")
        price = openrouter_price(model_id)
        used, left = openrouter_credit()
        if left is not None:
            print(f"[key] used ${used:.2f}, ${left:.2f} of headroom remaining")
        if price[0] is not None:
            print(f"[price] {model_id}: ${price[0]*1e6:.2f}/${price[1]*1e6:.2f} per M")

    restore = meter(args.provider)
    try:
        for d in args.designs:
            if args.resume and d in results:
                print(f"[{d}] skipped (already in {OUT.name})", flush=True)
                continue

            # Checked BEFORE each design, not after: the key has a hard cap, and
            # hitting it mid-design wastes everything already spent on that
            # design's partial work.
            if args.budget is not None and args.provider == "openrouter":
                _, left = openrouter_credit()
                if left is not None and left < args.budget:
                    print(f"\n[STOP] ${left:.2f} left on the key, below the "
                          f"${args.budget:.2f} floor. Not starting {d}.", flush=True)
                    results.setdefault(d, {"design": d,
                                           "skipped": f"budget floor: ${left:.2f} left"})
                    break

            print(f"\n=== {d} ===", flush=True)
            try:
                # Keyword arguments throughout: this call site drifted out of
                # alignment with the signature once already, silently turning
                # caching off and --summaries-only into a no-op.
                results[d] = run_design(
                    d, args.model, args.reasoning_strength, args.rtl_iterations,
                    from_partial=args.from_partial,
                    provider=args.provider,
                    batch=args.batch,
                    item_workers=args.item_workers,
                    price=price,
                    cache=args.cache,
                    cache_ttl=args.cache_ttl,
                    cache_scope=args.cache_scope,
                    summaries_only=args.summaries_only,
                    refine_limit=args.refine_limit)
            except Exception as exc:
                print(f"[{d}] FAILED: {type(exc).__name__}: {exc}", flush=True)
                results[d] = {"design": d, "error": f"{type(exc).__name__}: {exc}"}
            save(results, args.model, args.rtl_iterations)
    finally:
        restore()
        print(f"\nTOTAL metered: {usage['calls']} calls | {usage['input']:,} in | "
              f"{usage['output']:,} out", flush=True)


if __name__ == "__main__":
    main()

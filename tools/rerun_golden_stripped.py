"""Re-run the four golden OpenTitan SVA sets with assertions stripped from the RTL.

The golden assertions are lifted from the RTL. Indexed with every
`ASSERT/`ASSUME statement left in place, retrieval puts each golden assertion's
own text into its context, so the RTL pass could match rather than reason. This
runs the golden sets with RTL_STRIP_ASSERTIONS=True.

Optionally, name an earlier run of each design made with
RTL_STRIP_ASSERTIONS=False in LEAKED_RUNS below; its RTL-pass verdicts are then
reported next to the stripped ones, and the difference measures what the leak
was worth.

Settings: provider/model, REASONING_STRENGTH (medium by
default; --reasoning-strength overrides it), SVA_ITERATIONS=2,
REASONING_PATH_NUM=3, RAG_TOP_K=6, RTL_TOP_K=15, sva query mode, signal
anchoring, chunking. RTL_REFINEMENT is off: every golden assertion is correct
as written, so there is nothing to refine. ITEM_WORKERS only changes wall-clock
time.

A non-default reasoning strength writes its own results file and tags its run
directories, so raising effort never merges over the baseline it is compared
against.

Spec-pass verdicts are stochastic, so the set of items escalated to the RTL pass
can differ from the original run; compare rates, not item-by-item membership.

Usage:  python tools/rerun_golden_stripped.py [design ...]
Writes: analysis/golden_assertions_stripped.json
"""
import argparse
import csv
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import config.providers as providers
import config.runs as runs
import config.settings as setgs

csv.field_size_limit(10 ** 9)

DESIGNS = ["opentitan_i2c", "spi_device", "aes", "sysrst_ctrl"]   # smallest first
# Optional. design -> name of a run directory under designs/<design>/runs made
# with RTL_STRIP_ASSERTIONS=False, to compare the stripped run against, e.g.
#   "aes": "MyLeakedRun_<timestamp>"
LEAKED_RUNS = {}
LABEL = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN", None: None}
MACRO = re.compile(r"`(?:ASSERT|ASSUME|COVER)\w*\s*\(")


def settings(provider="openrouter", reasoning_strength="medium", model=None,
             batch=False, item_workers=None, paths=3):
    extra = {}
    if model:
        extra["MODEL"] = model
    if batch:
        extra["BATCH_MODE"] = True
    if provider == "anthropic":
        # Thinking tokens count against max_tokens. The 16000 default would
        # truncate a long chain of thought, and a truncated reply returns no
        # verdict at all.
        extra["ANTHROPIC_MAX_TOKENS"] = 32000
    return setgs.RunConfig(
        PROVIDER=provider,
        REASONING_STRENGTH=reasoning_strength,
        RTL_CHECKING=True,
        PROPERTY_ALIGNMENT=False,
        PROPERTY_BANK_ALIGNMENT=False,
        SVA_ALIGNMENT=True,
        SVA_ITERATIONS=2,
        EVIDENCE=False,
        # 3 is what the golden baseline recorded; the reasoning-path ablation
        # varies it and holds everything else here fixed.
        REASONING_PATH_NUM=paths,
        RAG_TOP_K=6,
        RTL_TOP_K=15,
        RTL_REFINEMENT=False,
        RTL_STRIP_ASSERTIONS=True,
        # Batch coalesces whatever is in flight, so four workers would mean
        # batches four deep. Blocked threads are cheap here -- they are waiting
        # on a future, not holding a connection.
        ITEM_WORKERS=item_workers or (64 if batch else 4),
        # The golden baseline predates SignalValidation; leaving it on would
        # change which items reach the RTL pass and make the comparison a
        # different experiment.
        SIGNAL_VALIDATION=False,
        USAGE_STATS=False,
        **extra,
    )


# ---- metering (thread-safe: items run in parallel) ---------------------------
usage = {"calls": 0, "input": 0, "output": 0}
usage_lock = threading.Lock()


# Anthropic list prices per token (Claude Opus 5 is $5 / $25 per million).
ANTHROPIC_PRICES = {
    "claude-opus-5": (5e-6, 25e-6),
    "claude-sonnet-5": (2e-6, 10e-6),
    "claude-haiku-4-5": (1e-6, 5e-6),
}


def pricing(model, provider="openrouter"):
    if provider == "anthropic":
        price = ANTHROPIC_PRICES.get(model)
        if price is None:
            print(f"[warn] no stored price for {model}; cost will not be reported")
        return price or (None, None)
    try:
        data = json.load(urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=25))["data"]
        m = next(x for x in data if x["id"] == model)
        return float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])
    except Exception as exc:
        print(f"[warn] pricing unavailable: {exc}")
        return None, None


def meter(provider):
    """Count calls and tokens on the adapter this provider actually uses.

    _AnthropicResponses overrides create(), so patching providers._Responses
    would leave an Anthropic run reporting zero calls and zero cost.
    """
    if provider == "anthropic":
        import config.anthropic_provider as anthropic_provider
        targets = [anthropic_provider._AnthropicResponses]
    else:
        # Batch mode swaps in BatchingResponses, so patching only _Responses
        # reports zero calls and zero cost -- the same trap this function
        # already documents for Anthropic. Patch both; only one is installed.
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

    for target, original in originals:
        target.create = make(original)

    def _restore():
        for target, original in originals:
            target.create = original

    return _restore


def rtl_rows(run_dir):
    path = Path(run_dir) / "SVA_RTL_Alignment_Checking_0" / "results.csv"
    if not path.exists():
        return []
    return list(csv.DictReader(open(path, encoding="utf-8", errors="replace")))


def summarise_leaked(design):
    """Verdict counts from the original (assertions-in-RTL) run, for comparison.

    None when no such run is named in LEAKED_RUNS.
    """
    if design not in LEAKED_RUNS:
        return None
    run_dir = ROOT / "designs" / design / "runs" / LEAKED_RUNS[design]
    golden = [l for l in (ROOT / "designs" / design / "sva").glob("*.txt")]
    n_golden = sum(1 for l in open(golden[0], encoding="utf-8") if l.strip())
    rows = rtl_rows(run_dir)
    rtl = {"CONTRADICTS": 0, "ENTAILS": 0, "UNKNOWN": 0}
    for r in rows:
        v = str(r.get("final_verdict", "")).strip()
        key = {"0": "CONTRADICTS", "1": "ENTAILS", "2": "UNKNOWN",
               "0.0": "CONTRADICTS", "1.0": "ENTAILS", "2.0": "UNKNOWN"}.get(v)
        if key:
            rtl[key] += 1
    return {"run": LEAKED_RUNS[design], "golden": n_golden,
            "escalated_to_rtl": len(rows), "spec_resolved": n_golden - len(rows),
            "rtl_verdicts": rtl}


def run_design(design, provider, price_in, price_out, reasoning_strength="medium",
               model=None, batch=False, item_workers=None, paths=3):
    before = dict(usage)
    t0 = time.time()
    tag = "GoldenStripped" if provider == "openrouter" else f"GoldenStripped_{provider}"
    if model:
        # Keep each model's run directories apart; without this a second model
        # under the same provider lands beside the first with only a timestamp
        # to tell them apart.
        tag = f"{tag}_{model.split('/')[-1].replace(':', '-')}"
    if batch:
        tag = f"{tag}_batch"
    if reasoning_strength != "medium":
        tag = f"{tag}_{reasoning_strength}"
    if paths != 3:
        # Without this every k lands in a directory distinguished only by a
        # timestamp, and the arms of the ablation become impossible to tell
        # apart after the fact.
        tag = f"{tag}_k{paths}"
    manager = runs.RunManager()
    manager.create_run(design, settings=settings(provider, reasoning_strength,
                                                 model, batch, item_workers,
                                                 paths),
                       run_tag=tag)
    ctx = manager.run_state.context
    run_dir = Path(ctx.run_dir)

    strip_manifest = run_dir / "rtl_assertion_strip.json"
    manifest = json.loads(strip_manifest.read_text(encoding="utf-8")) if strip_manifest.exists() else None
    if not manifest or manifest.get("remaining", 1) != 0:
        raise RuntimeError(f"{design}: RTL was not stripped cleanly: {manifest}")

    manager.sva_alignment()
    state = manager.run_state

    items = []
    counts_spec = {"CONTRADICTS": 0, "ENTAILS": 0, "UNKNOWN": 0}
    counts_rtl = {"CONTRADICTS": 0, "ENTAILS": 0, "UNKNOWN": 0}
    for sid, item in state.svas.items():
        spec = LABEL.get(item.spec_verdict)
        final = LABEL.get(item.verdict)
        if spec:
            counts_spec[spec] += 1
        if item.verdict_level == "rtl" and final:
            counts_rtl[final] += 1
        name = re.match(r"`ASSERT\w*\(\s*(\w+)", item.original_text)
        items.append({"id": sid, "assertion": name.group(1) if name else None,
                      "spec_verdict": spec, "final_verdict": final,
                      "decided_by": item.verdict_level})

    # Leak audit on what the model was actually given. Stripping removes live
    # assertions and deliberately keeps comments, so a commented-out macro is
    # counted on its own rather than mistaken for an assertion that survived
    # (an earlier version of this audit did exactly that).
    rows = rtl_rows(run_dir)
    sva_file = next((ROOT / "designs" / design / "sva").glob("*.txt"))
    gold = [l.strip() for l in open(sva_file, encoding="utf-8") if l.strip()]
    gold_names = {m.group(1) for m in (re.search(r"`ASSERT\w*\(\s*(\w+)", g) for g in gold) if m}
    gold_bodies = [re.sub(r"\s+", "", re.sub(r"\s*//\s*module=.*$", "", g)) for g in gold]
    audit = {"rows": len(rows), "live_assertions": 0, "golden_name": 0,
             "golden_body": 0, "commented_assertion_macros": 0}
    for r in rows:
        c = r.get("retrieved_context") or ""
        flat = re.sub(r"\s+", "", c)
        live = providers.count_assertions(c)
        audit["live_assertions"] += bool(live)
        audit["golden_name"] += any(re.search(r"\b" + re.escape(n) + r"\b", c) for n in gold_names)
        audit["golden_body"] += any(b and b in flat for b in gold_bodies)
        audit["commented_assertion_macros"] += bool(MACRO.search(c)) and not live
    leaked_rows = audit["live_assertions"]

    spent = {k: usage[k] - before[k] for k in usage}
    cost = None
    if price_in is not None:
        cost = round(spent["input"] * price_in + spent["output"] * price_out, 4)

    escalated = sum(1 for i in items if i["spec_verdict"] == "UNKNOWN")
    return {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "paths": paths,
        "golden": len(items),
        "spec_verdicts": counts_spec,
        "spec_resolved": len(items) - escalated,
        "escalated_to_rtl": escalated,
        "rtl_verdicts": counts_rtl,
        "assertions_stripped": manifest["total_removed"],
        "rtl_context_rows_containing_assertions": leaked_rows,
        "rtl_context_rows": len(rows),
        "rtl_context_audit": audit,
        "calls": spent["calls"],
        "input_tokens": spent["input"],
        "output_tokens": spent["output"],
        "cost_usd": cost,
        "minutes": round((time.time() - t0) / 60, 1),
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("designs", nargs="*", help="subset to run; default all")
    parser.add_argument("--provider", default="openrouter",
                        choices=["openrouter", "anthropic", "openai"])
    parser.add_argument("--reasoning-strength", default="medium",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help="REASONING_STRENGTH for the verdict calls")
    parser.add_argument("--model", default=None,
                        help="override MODEL, e.g. anthropic/claude-opus-5")
    parser.add_argument("--batch", action="store_true",
                        help="OpenRouter batch mode: ':batch' model at half "
                             "price, submitted asynchronously")
    parser.add_argument("--item-workers", type=int, default=None,
                        help="override ITEM_WORKERS (batch defaults to 64)")
    args = parser.parse_args()
    designs = args.designs or DESIGNS
    provider = args.provider
    strength = args.reasoning_strength
    cfg = settings(provider, strength, args.model, args.batch, args.item_workers)
    restore = meter(provider)
    # Price the id that is actually billed: ":batch" is a different, cheaper
    # entry in the model list.
    price_in, price_out = pricing(cfg.model_id(), provider)
    # Keep each model's results in their own file: an Anthropic run must not
    # overwrite the OpenRouter results it is being compared against. A raised
    # reasoning strength gets its own file for the same reason -- it is a
    # different condition, not a redo of the same one.
    # ":" is legal in a model id and illegal in a Windows filename, so free
    # variants ("...:free") have to be sanitised before they reach a path.
    def slug(model):
        return model.replace("/", "_").replace(":", "-")

    suffix = "" if provider == "openrouter" else "_" + slug(cfg.MODEL)
    if args.model and provider == "openrouter":
        suffix = "_" + slug(cfg.MODEL)
    if args.batch:
        suffix += "_batch"
    if strength != "medium":
        suffix += f"_{strength}"
    out_path = ROOT / "analysis" / f"golden_assertions_stripped{suffix}.json"
    print(f"[INFO]: provider={provider} model={cfg.model_id()} "
          f"workers={cfg.ITEM_WORKERS} -> {out_path.name}")
    report = {
        "purpose": ("Golden SVA runs with every `ASSERT/`ASSUME/`COVER and native "
                    "assertion stripped from the RTL knowledge base, compared with the "
                    "original runs in which retrieval returned each assertion's own text."),
        "held_equal": ("Settings recorded by the original runs; RTL_REFINEMENT off "
                       "(did not exist then); ITEM_WORKERS affects time only."),
        "caveat": ("Spec verdicts are stochastic, so the escalated set can differ from "
                   "the original run. Compare rates, not item membership."),
        "designs": {},
    }
    if out_path.exists():
        # Resume: keep designs already recorded and replace only the ones being
        # re-run. Rebuilding from scratch would erase completed designs whenever
        # a subset is passed on the command line.
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        report["designs"].update(
            {d: e for d, e in previous.get("designs", {}).items() if d not in designs})
    try:
        for design in designs:
            print(f"\n{'=' * 76}\nGOLDEN STRIPPED: {design}\n{'=' * 76}", flush=True)
            entry = {"leaked_original": summarise_leaked(design)}
            try:
                entry["stripped"] = run_design(design, provider, price_in, price_out,
                                               strength, args.model, args.batch,
                                               args.item_workers)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            report["designs"][design] = entry
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            s = entry.get("stripped")
            if s:
                print(f"[{design}] escalated {s['escalated_to_rtl']}/{s['golden']} | RTL "
                      f"{s['rtl_verdicts']} | context rows with assertions "
                      f"{s['rtl_context_rows_containing_assertions']}/{s['rtl_context_rows']} | "
                      f"{s['calls']} calls, {s['minutes']} min, ${s['cost_usd']}", flush=True)
    finally:
        restore()

    print("\n" + "=" * 76)
    print(f"{'design':14s} {'':9s} {'escalated':>10s} {'RTL ENT':>8s} {'RTL CON':>8s} {'RTL UNK':>8s}")
    for design, e in report["designs"].items():
        for tag, key in (("leaked", "leaked_original"), ("stripped", "stripped")):
            s = e.get(key)
            if not s:
                if tag == "leaked" and design not in LEAKED_RUNS:
                    continue          # no comparison run was named
                print(f"{design:14s} {tag:9s} {e.get('error', 'missing')}")
                continue
            v = s["rtl_verdicts"]
            print(f"{design:14s} {tag:9s} {s['escalated_to_rtl']:>4d}/{s['golden']:<5d} "
                  f"{v['ENTAILS']:>8d} {v['CONTRADICTS']:>8d} {v['UNKNOWN']:>8d}")
    print(f"\n-> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

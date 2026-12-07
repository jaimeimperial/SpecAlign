"""Measure what BATCH_MAX_TOKENS actually has to cover.

BATCH_MAX_TOKENS caps a batched reply, and OpenRouter estimates a batch's cost
from that cap, not from what the reply turns out to need. With a cap far above
what replies actually use, the estimate runs many times the real cost -- and
the estimate is what sets the balance needed to submit a batch.

Lowering the cap is only safe if it still covers the whole completion. The
metered figure is `output_tokens`, and whether that already includes reasoning
tokens is exactly the question: reasoning counts against max_tokens, so a cap
set from a number that excludes it would truncate replies and lose verdicts.

So this reads the raw usage of real calls -- the same stages, the same model and
reasoning strength the ablation used -- and reports:

  completion_tokens                 what max_tokens must cover
  completion_tokens_details.reasoning_tokens
                                    and whether it is inside the above
  finish_reason                     "length" anywhere means something truncated

Interactive, one path per item, a handful of items: the token demand is the same
as in batch mode, which is what is being measured.

  python tools/measure_token_cap.py --design openmsp430 --sample 12
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import config.providers as providers
import config.runs as runs
import config.settings as setgs
import config.svaclass as sc

records = []
lock = threading.Lock()


def caller():
    """Which pipeline step issued this call: "<Stage class>.<step>".

    A stage runs several different kinds of call -- an NL summary per item, then
    a verdict per reasoning path -- and they cost very different amounts. The
    usage alone cannot tell them apart, so the step is read off the stack: the
    nearest frame whose own function is one of the known steps, and the nearest
    enclosing Stage instance.
    """
    import config.stages as stages_mod
    step = cls = None
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_name
        if step is None and name in ("summarise", "check_item", "prompt"):
            if name != "prompt":          # prompt() is the shared transport
                step = name
        me = frame.f_locals.get("self")
        if cls is None and isinstance(me, getattr(stages_mod, "Stage", ())):
            cls = type(me).__name__
        if step and cls:
            break
        frame = frame.f_back
    return "%s.%s" % (cls or "?", step or "?")


def hook():
    """Capture each call's raw usage before it is wrapped and the detail lost."""
    original = providers._Responses.create

    def patched(self, model, input, instructions=None, reasoning=None, **kw):
        raw_create = self._client.raw.chat.completions.create
        where = caller()

        def capture(**inner):
            completion = raw_create(**inner)
            try:
                usage = completion.usage
                d = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
                finish = None
                if getattr(completion, "choices", None):
                    finish = getattr(completion.choices[0], "finish_reason", None)
                with lock:
                    records.append({"usage": d, "finish_reason": finish,
                                    "step": where,
                                    "effort": (reasoning or {}).get("effort")})
            except Exception as exc:                                # noqa: BLE001
                with lock:
                    records.append({"error": repr(exc)})
            return completion

        self._client.raw.chat.completions.create = capture
        try:
            return original(self, model, input, instructions=instructions,
                            reasoning=reasoning, **kw)
        finally:
            self._client.raw.chat.completions.create = raw_create

    providers._Responses.create = patched
    return lambda: setattr(providers._Responses, "create", original)


def settings(model, strength):
    return setgs.RunConfig(
        PROVIDER="openrouter", MODEL=model,
        REASONING_STRENGTH=strength, REASONING_MIN_EFFORT="low",
        REASONING_PATH_NUM=1,
        SVA_ALIGNMENT=True, RTL_CHECKING=True,
        PROPERTY_ALIGNMENT=False, PROPERTY_BANK_ALIGNMENT=False,
        RTL_REFINEMENT=False, EVIDENCE=False, SIGNAL_VALIDATION=False,
        RTL_STRIP_ASSERTIONS=True, RAG_TOP_K=6, RTL_TOP_K=15,
        ITEM_WORKERS=8, USAGE_STATS=False,
    )


def pct(values, p):
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1,
                       int(round((p / 100.0) * (len(ordered) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="openmsp430")
    ap.add_argument("--sample", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--reasoning-strength", default="medium")
    args = ap.parse_args()

    sva_file = sorted((ROOT / "designs" / args.design / "sva").glob("*.txt"))[0]
    lines = [l.strip() for l in open(sva_file, encoding="utf-8") if l.strip()]
    idx = sorted(random.Random(args.seed).sample(range(len(lines)),
                                                 min(args.sample, len(lines))))
    items = [(i, lines[i]) for i in idx]

    print("[INFO] %s: %d assertions, k=1, %s strength=%s"
          % (args.design, len(items), args.model, args.reasoning_strength))

    manager = runs.RunManager()
    manager.create_run(args.design,
                       settings=settings(args.model, args.reasoning_strength),
                       run_tag="TokenCapMeasure")
    state = manager.run_state
    state.svas = {src: sc.SVA(id=src, text=text, original_text=text)
                  for src, text in items}

    restore = hook()
    t0 = time.time()
    try:
        manager.sva_stages[0].run(state)
        manager.rtl_alignment("sva")
    finally:
        restore()

    good = [r for r in records if "usage" in r]
    bad = [r for r in records if "usage" not in r]
    comp, reas, inp, truncated = [], [], [], []
    has_detail = 0
    for r in good:
        u = r["usage"]
        c = u.get("completion_tokens") or u.get("output_tokens") or 0
        comp.append(c)
        inp.append(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        detail = u.get("completion_tokens_details") or {}
        if isinstance(detail, dict) and detail.get("reasoning_tokens") is not None:
            has_detail += 1
            reas.append(detail["reasoning_tokens"])
        if r.get("finish_reason") == "length":
            truncated.append(c)

    print("\ncalls captured: %d  (usage unreadable: %d)  elapsed %.0fs"
          % (len(good), len(bad), time.time() - t0))
    if not good:
        return 1

    print("\ncompletion_tokens -- what max_tokens must cover")
    print("  min %d  median %d  p90 %d  max %d"
          % (min(comp), pct(comp, 50), pct(comp, 90), max(comp)))
    if reas:
        print("\nreasoning_tokens -- reported for %d/%d calls" % (has_detail, len(good)))
        print("  min %d  median %d  p90 %d  max %d"
              % (min(reas), pct(reas, 50), pct(reas, 90), max(reas)))
        inside = all(c >= rt for c, rt in zip(comp, reas))
        print("  reasoning <= completion on every call: %s -> reasoning is %s "
              "completion_tokens" % (inside, "INSIDE" if inside else "OUTSIDE"))
        if inside:
            visible = [c - rt for c, rt in zip(comp, reas)]
            print("  visible answer tokens: median %d  max %d"
                  % (pct(visible, 50), max(visible)))
    else:
        print("\nreasoning_tokens -- not reported by this endpoint")

    print("\ninput_tokens: median %d  max %d" % (pct(inp, 50), max(inp)))
    print("truncated (finish_reason=length): %d" % len(truncated))

    # Cost by pipeline step. Input dominates here -- the retrieved context is
    # resent on every reasoning path -- so the expensive step is the one with
    # the biggest prompt, not the one that writes the most.
    IN_PRICE, OUT_PRICE = 5e-6, 25e-6          # interactive opus-5.5, per token
    by_step = {}
    for r in good:
        u = r["usage"]
        s = by_step.setdefault(r.get("step", "?"),
                               {"calls": 0, "in": 0, "out": 0})
        s["calls"] += 1
        s["in"] += u.get("prompt_tokens") or 0
        s["out"] += u.get("completion_tokens") or 0
    total = sum(s["in"] * IN_PRICE + s["out"] * OUT_PRICE for s in by_step.values())
    print("\ncost by pipeline step (interactive prices; batch is half)")
    print("  %-38s %6s %10s %9s %8s %7s"
          % ("step", "calls", "in/call", "out/call", "cost", "share"))
    for name, s in sorted(by_step.items(),
                          key=lambda kv: -(kv[1]["in"] * IN_PRICE
                                           + kv[1]["out"] * OUT_PRICE)):
        cost = s["in"] * IN_PRICE + s["out"] * OUT_PRICE
        print("  %-38s %6d %10d %9d %8.4f %6.1f%%"
              % (name, s["calls"], s["in"] / s["calls"], s["out"] / s["calls"],
                 cost, 100 * cost / total if total else 0))
    print("  %-38s %6d %10s %9s %8.4f" % ("TOTAL", len(good), "", "", total))

    ceiling = max(comp)
    if reas and not all(c >= rt for c, rt in zip(comp, reas)):
        ceiling = max(c + rt for c, rt in zip(comp, reas))
        print("\nreasoning is billed on top, so the cap must cover "
              "completion+reasoning: ceiling %d" % ceiling)
    print("\nobserved ceiling %d; 4x headroom -> %d"
          % (ceiling, ((ceiling * 4) // 1000 + 1) * 1000))

    # The name carries what distinguishes the run. A fixed path means a second
    # measurement silently replaces the first, and the comparison it was run
    # for is gone.
    out = ROOT / "analysis" / ("token_cap_%s_%s_n%d_%s.json" % (
        args.design, args.model.split("/")[-1].replace(":", "-"),
        len(items), args.reasoning_strength))
    out.write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "design": args.design,
         "model": args.model, "strength": args.reasoning_strength,
         "items": len(items), "calls": len(good),
         "completion_tokens": comp, "reasoning_tokens": reas,
         "steps": [r.get("step") for r in good],
         "input_tokens": inp, "truncated": len(truncated)}, indent=2),
        encoding="utf-8")
    print("wrote %s" % out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

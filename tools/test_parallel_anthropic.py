"""Offline checks for parallel items and the Anthropic provider. No API calls.

Parallel items: every item is processed, exceptions propagate, one item's
reasoning paths never overlap while different items do, the early exit still
fires, shared counters stay exact, and the lazy RAG index rebuild is safe under
concurrent first searches.

Anthropic: request construction (system, messages, thinking, effort, fallbacks,
sampling params dropped, Haiku handled), response mapping into the shape
stages.py reads, refusal and fallback handling, and settings (key resolution,
model defaulting, validation, secret stripping).
"""
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config.providers as prov
import config.stages as stg
import config.svaclass as sc
from config.settings import RunConfig
import config.anthropic_provider as ap

ok = fail = 0


def check(label, got, want):
    global ok, fail
    if got == want:
        ok += 1
        print(f"  PASS  {label}")
    else:
        fail += 1
        print(f"  FAIL  {label}: got {got!r}, want {want!r}")


def settings(**kw):
    base = dict(PROVIDER="openai", RAG_ENABLED=False, REASONING_PATH_NUM=3)
    base.update(kw)
    return RunConfig(**base)


# --------------------------------------------------------------------------- #
print("\n1. for_each_item")
stage = stg.AlignmentChecking(input_attr="sva")
seen, lock = [], threading.Lock()

def record(item_id, item):
    time.sleep(0.01)
    with lock:
        seen.append(item_id)

state = types.SimpleNamespace(context=types.SimpleNamespace(settings=settings(ITEM_WORKERS=4)))
stage.for_each_item(state, [(i, None) for i in range(20)], record, "t")
check("parallel: every item processed once", sorted(seen), list(range(20)))

seen.clear()
state1 = types.SimpleNamespace(context=types.SimpleNamespace(settings=settings(ITEM_WORKERS=1)))
stage.for_each_item(state1, [(i, None) for i in range(5)], record, "t")
check("workers=1: in original order", seen, list(range(5)))

def boom(item_id, item):
    if item_id == 3:
        raise RuntimeError("item 3 failed")

try:
    stage.for_each_item(state, [(i, None) for i in range(8)], boom, "t")
    check("worker exception propagates", "no exception", "RuntimeError")
except RuntimeError as e:
    check("worker exception propagates", str(e), "item 3 failed")


# --------------------------------------------------------------------------- #
print("\n2. self-consistency: items parallel, paths sequential, early exit kept")

class FakeResponses:
    """Even items answer 1,1 (majority after two paths). Odd items answer 0,1,2."""

    def __init__(self):
        self.lock = threading.Lock()
        self.in_flight = {}
        self.global_in_flight = 0
        self.max_global = 0
        self.max_per_item = 0
        self.calls = {}

    def create(self, model, input, instructions=None, reasoning=None, **kw):
        text = input[0]["content"][-1]["text"]
        item = int(text.split("ITEM-")[1].split()[0])
        with self.lock:
            self.in_flight[item] = self.in_flight.get(item, 0) + 1
            self.max_per_item = max(self.max_per_item, self.in_flight[item])
            self.global_in_flight += 1
            self.max_global = max(self.max_global, self.global_in_flight)
            n = self.calls.get(item, 0)
            self.calls[item] = n + 1
        time.sleep(0.03)
        answer = "1" if item % 2 == 0 else "012"[n]
        with self.lock:
            self.in_flight[item] -= 1
            self.global_in_flight -= 1
        return prov._Shim(
            output_text=answer,
            output=[prov._Shim(type="reasoning", summary=["why"], content=None)],
            usage=prov._Shim(output_tokens_details=prov._Shim(reasoning_tokens=7)),
        )


def run_self_consistency(workers):
    fake = types.SimpleNamespace(responses=FakeResponses())
    svas = {}
    for i in range(12):
        s = sc.SVA(id=i, text=f"sva{i}", original_text=f"sva{i}")
        s.nl_summary = f"ITEM-{i} summary"   # present, so summary generation skips
        svas[i] = s
    ctx = types.SimpleNamespace(settings=settings(ITEM_WORKERS=workers), client=fake,
                                base_dir=tempfile.mkdtemp())   # summary cache lives here
    st = types.SimpleNamespace(context=ctx, svas=svas)
    align = stg.AlignmentChecking(input_attr="sva")
    align.self_consistency(st, file_id=False, knowledge_base_names=None)
    return fake.responses, svas, align

resp, svas, align = run_self_consistency(workers=4)
check("items overlap (max global in-flight > 1)", resp.max_global > 1, True)
check("one item's paths never overlap", resp.max_per_item, 1)
check("early exit: agreeing items stop at 2 calls",
      all(resp.calls[i] == 2 for i in range(0, 12, 2)), True)
check("no majority: split items use all 3 calls",
      all(resp.calls[i] == 3 for i in range(1, 12, 2)), True)
check("verdicts: agreeing -> ENTAILS", all(svas[i].verdict == 1 for i in range(0, 12, 2)), True)
check("verdicts: 0/1/2 split -> UNKNOWN", all(svas[i].verdict == 2 for i in range(1, 12, 2)), True)
total_calls = sum(resp.calls.values())
check("reasoning_tokens exact under concurrency", align.reasoning_tokens, 7 * total_calls)
check("reasoning_traces exact under concurrency", align.reasoning_traces, total_calls)

resp1, _, _ = run_self_consistency(workers=1)
check("workers=1: never more than one call in flight", resp1.max_global, 1)


# --------------------------------------------------------------------------- #
print("\n3. converted loops still run (spec_file closure regression)")

class EchoResponses:
    def __init__(self):
        self.file_ids = []
        self.lock = threading.Lock()

    def create(self, model, input, instructions=None, reasoning=None, **kw):
        files = [c["file_id"] for c in input[0]["content"] if c["type"] == "input_file"]
        with self.lock:
            self.file_ids.extend(files)
        return prov._Shim(output_text="`ASSERT(x, a |-> b)", output=[],
                          usage=prov._Shim(output_tokens_details=prov._Shim(reasoning_tokens=0)))

echo = types.SimpleNamespace(responses=EchoResponses())
items = {}
for i in range(6):
    s = sc.SVA(id=i, text=f"`ASSERT(x{i}, a |-> c)  // module=m", original_text="o")
    s.nl_summary = "summary"
    s.verdict = 0
    s.verdict_level = "spec"
    s.set_result(sc.StageResult(stage="prev", reasoning="trace", output_text="0"))
    items[i] = s
ctx = types.SimpleNamespace(settings=settings(ITEM_WORKERS=4), client=echo,
                            files={"spec_file": "spec-id"})
st = types.SimpleNamespace(context=ctx, svas=items)
inc = stg.InconsistencyAnalysis(input_attr="sva")
inc.name = "SVA_Inconsistency_Analysis_0"
try:
    inc.generate_feedback(st)
    inc.refine(st)
    check("feedback + refine ran without UnboundLocalError", True, True)
except Exception as e:
    check("feedback + refine ran without UnboundLocalError", repr(e), None)
check("every refined item kept its annotation",
      all("// module=m" in items[i].text for i in items), True)
check("spec file reached every call", set(echo.responses.file_ids), {"spec-id"})

for s in items.values():
    s.verdict = 1
ev = stg.EvidenceExtraction(input_attr="sva")
try:
    ev.execute(st)
    check("evidence extraction ran", True, True)
except Exception as e:
    check("evidence extraction ran", repr(e), None)


# --------------------------------------------------------------------------- #
print("\n4. RAG index: concurrent first searches")

def build_index():
    ix = prov._LocalIndex()
    for n in range(30):
        ix.add_document(f"module m{n};\n  assign sig_{n} = in_{n} & en;\nendmodule\n" * 20,
                        f"f{n}.sv", f"id{n}", 1200, 200)
    return ix

reference = [h["text"] for h in build_index().search("sig_7 in_7 en", limit=5)]
ix = build_index()
results, errors = [], []

def search():
    try:
        results.append([h["text"] for h in ix.search("sig_7 in_7 en", limit=5)])
    except Exception as e:
        errors.append(e)

threads = [threading.Thread(target=search) for _ in range(16)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("no errors", errors, [])
check("every concurrent result matches a sequential search",
      all(r == reference for r in results), True)


# --------------------------------------------------------------------------- #
print("\n4b. Brotli compatibility guard")


def fake_brotli(accepts_limit):
    mod = types.ModuleType("brotli")
    if accepts_limit:
        class Decompressor:                 # Brotli >= 1.2.0
            def process(self, data, output_buffer_limit=None):
                return b""
    else:
        class Decompressor:                 # Brotli 1.0.9: no keyword arguments
            def process(self, data):
                return b""
    mod.Decompressor = Decompressor
    mod.__version__ = "fake"
    return mod


sys.modules["brotli"] = fake_brotli(accepts_limit=False)
try:
    ap.AnthropicClient(api_key="test-not-a-real-key")
    check("old Brotli rejected with an upgrade hint", "constructed", "RuntimeError")
except RuntimeError as e:
    check("old Brotli rejected with an upgrade hint", "Brotli>=1.2.0" in str(e), True)

# The remaining Anthropic checks use a compatible Brotli, so they pass or fail on
# the code under test rather than on what this machine happens to have installed.
sys.modules["brotli"] = fake_brotli(accepts_limit=True)
try:
    ap.AnthropicClient(api_key="test-not-a-real-key")
    check("compatible Brotli accepted", True, True)
except RuntimeError as e:
    check("compatible Brotli accepted", str(e), None)


# --------------------------------------------------------------------------- #
print("\n5. Anthropic request construction")

class FakeBetaMessages:
    """Stands in for client.beta.messages, which the adapter drives via stream()."""

    def __init__(self):
        self.params = None
        self.reply = None

    def stream(self, **params):
        self.params = params
        reply = self.reply

        class _Stream:
            def __enter__(inner):
                return inner

            def __exit__(inner, *exc):
                return False

            def get_final_message(inner):
                return reply

        return _Stream()

def message(content, stop_reason="end_turn", iterations=None, model="claude-opus-5"):
    return types.SimpleNamespace(
        id="msg_1", model=model, content=content, stop_reason=stop_reason,
        stop_details=types.SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        usage=types.SimpleNamespace(
            input_tokens=10, output_tokens=5, cache_read_input_tokens=2,
            output_tokens_details=types.SimpleNamespace(thinking_tokens=3),
            iterations=iterations))

def client(fallbacks="default"):
    c = ap.AnthropicClient(api_key="test-not-a-real-key", fallbacks=fallbacks)
    fake = FakeBetaMessages()
    c.raw = types.SimpleNamespace(beta=types.SimpleNamespace(messages=fake))
    return c, fake

text = lambda t: types.SimpleNamespace(type="text", text=t)
thinking = lambda t: types.SimpleNamespace(type="thinking", thinking=t)

c, fake = client()
fake.reply = message([thinking("looked at the driver"), text("1")])
c.local_files["f1"] = {"filename": "spec.md", "text": "SPEC BODY"}
r = c.responses.create(
    model="claude-opus-5", instructions="SYS",
    input=[{"role": "user", "content": [
        {"type": "input_file", "file_id": "f1"},
        {"type": "input_text", "text": "judge this"}]}],
    reasoning={"effort": "medium", "summary": "detailed"}, temperature=0)
p = fake.params
check("system from instructions", p["system"], "SYS")
check("attached file inlined before text",
      p["messages"][0]["content"].startswith("[ATTACHED FILE: spec.md]"), True)
check("user role", p["messages"][0]["role"], "user")
check("adaptive thinking, summarized", p["thinking"], {"type": "adaptive", "display": "summarized"})
check("effort medium", p["output_config"], {"effort": "medium"})
check("fallbacks default + matching beta",
      (p["fallbacks"], p["betas"]), ("default", ["server-side-fallback-2026-07-01"]))
check("temperature dropped", "temperature" in p, False)
check("max_tokens set", p["max_tokens"], 16000)

c.responses.create(model="claude-opus-5", input="x", reasoning={"effort": None})
check("effort None -> low (thinking not disabled)",
      (fake.params["output_config"], fake.params["thinking"]["type"]),
      ({"effort": "low"}, "adaptive"))
c.responses.create(model="claude-opus-5", input="x", reasoning={"effort": "minimal"})
check("effort minimal -> low", fake.params["output_config"], {"effort": "low"})
try:
    c.responses.create(model="claude-opus-5", input="x", reasoning={"effort": "turbo"})
    check("unknown effort rejected", "accepted", "ValueError")
except ValueError:
    check("unknown effort rejected", "ValueError", "ValueError")

c.responses.create(model="claude-haiku-4-5", input="x", reasoning={"effort": "high"})
check("haiku: no thinking / effort",
      ("thinking" in fake.params, "output_config" in fake.params), (False, False))

print("\n6b. Dropped streams are retried, real errors are not")


class FlakyBetaMessages(FakeBetaMessages):
    """Fails `fail_times` times with `error`, then succeeds."""

    def __init__(self, error, fail_times):
        super().__init__()
        self.error = error
        self.left = fail_times
        self.calls = 0

    def stream(self, **params):
        self.calls += 1
        if self.left:
            self.left -= 1
            raise self.error
        return super().stream(**params)


import httpx2

drop = httpx2.RemoteProtocolError("peer closed connection")
cf, _ = client()
flaky = FlakyBetaMessages(drop, fail_times=2)
flaky.reply = message([text("0")])
cf.raw = types.SimpleNamespace(beta=types.SimpleNamespace(messages=flaky))
r_retry = cf.responses.create(model="claude-opus-5", input="x")
check("transient drop retried then succeeded", (r_retry.output_text, flaky.calls), ("0", 3))

cf2, _ = client()
cf2.stream_attempts = 3          # the retry budget under test
always = FlakyBetaMessages(drop, fail_times=99)
cf2.raw = types.SimpleNamespace(beta=types.SimpleNamespace(messages=always))
try:
    cf2.responses.create(model="claude-opus-5", input="x")
    check("gives up after 3 attempts", "returned", "raised")
except httpx2.RemoteProtocolError:
    check("gives up after 3 attempts", always.calls, 3)

cf3, _ = client()
# Not in the transient list, so it must surface on the first attempt rather than
# being retried three times.
bad = FlakyBetaMessages(ValueError("invalid request"), fail_times=99)
cf3.raw = types.SimpleNamespace(beta=types.SimpleNamespace(messages=bad))
try:
    cf3.responses.create(model="claude-opus-5", input="x")
    check("request errors are not retried", "returned", "raised")
except Exception:
    check("request errors are not retried", bad.calls, 1)


c2, fake2 = client(fallbacks=None)
fake2.reply = message([text("0")])
c2.responses.create(model="claude-opus-5", input="x")
check("fallbacks off: no betas or fallbacks",
      ("betas" in fake2.params, "fallbacks" in fake2.params), (False, False))
c3, fake3 = client(fallbacks=[{"model": "claude-opus-4-8"}])
fake3.reply = message([text("0")])
c3.responses.create(model="claude-opus-5", input="x")
check("array fallbacks use the array beta", fake3.params["betas"],
      ["server-side-fallback-2026-06-01"])

print("\n6. Anthropic response mapping")
check("output_text", r.output_text, "1")
check("reasoning summary readable by stages.py", r.output[0].summary[0], "looked at the driver")
check("message block last", r.output[-1].type, "message")
check("reasoning_tokens from thinking_tokens", r.usage.output_tokens_details.reasoning_tokens, 3)
check("cached tokens", r.usage.input_tokens_details.cached_tokens, 2)
check("served model recorded", r.model, "claude-opus-5")

fake.reply = message([text("partial 0")], stop_reason="refusal")
check("refusal -> empty reply", c.responses.create(model="claude-opus-5", input="x").output_text, "")
fb = types.SimpleNamespace(type="fallback")
fake.reply = message([fb, text("2")], model="claude-opus-4-8")
check("fallback block flagged", c.responses.create(model="claude-opus-5", input="x").fell_back, True)
fake.reply = message([text("2")], iterations=[types.SimpleNamespace(type="fallback_message")])
check("sticky fallback flagged via usage.iterations",
      c.responses.create(model="claude-opus-5", input="x").fell_back, True)


# --------------------------------------------------------------------------- #
print("\n7. Settings")
saved = {k: os.environ.pop(k, None) for k in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY")}
try:
    cfg = RunConfig(PROVIDER="anthropic")
    check("default MODEL -> ANTHROPIC_MODEL", cfg.MODEL, "claude-opus-5")
    check("anthropic is RAG-only", cfg.rag_only(), True)
    check("explicit Claude MODEL kept", RunConfig(PROVIDER="anthropic", MODEL="claude-sonnet-5").MODEL,
          "claude-sonnet-5")
    try:
        RunConfig(PROVIDER="anthropic", MODEL="anthropic/claude-sonnet-4.5")
        check("OpenRouter-style MODEL rejected", "accepted", "ValueError")
    except ValueError:
        check("OpenRouter-style MODEL rejected", "ValueError", "ValueError")
    try:
        RunConfig(PROVIDER="anthropic", RAG_ENABLED=False)
        check("RAG_ENABLED=False rejected", "accepted", "ValueError")
    except ValueError:
        check("RAG_ENABLED=False rejected", "ValueError", "ValueError")
    check("openrouter default MODEL untouched", RunConfig().MODEL, "moonshotai/kimi-k2.6")

    try:
        cfg.resolve_api_key()
        check("missing key raises", "returned", "RuntimeError")
    except RuntimeError:
        check("missing key raises", "RuntimeError", "RuntimeError")
    os.environ["CLAUDE_API_KEY"] = "fake-claude-key"
    check("CLAUDE_API_KEY fallback", cfg.resolve_api_key() == "fake-claude-key", True)
    os.environ["ANTHROPIC_API_KEY"] = "fake-anthropic-key"
    check("ANTHROPIC_API_KEY preferred", cfg.resolve_api_key() == "fake-anthropic-key", True)
    check("config key preferred over env",
          RunConfig(PROVIDER="anthropic", ANTHROPIC_API_KEY="fake-config-key").resolve_api_key()
          == "fake-config-key", True)

    check("build_client -> AnthropicClient",
          type(prov.build_client(cfg)).__name__, "AnthropicClient")

    tmp = ROOT / "tools" / "_settings_probe.json"
    RunConfig(PROVIDER="anthropic", ANTHROPIC_API_KEY="fake-config-key").save(tmp)
    check("save() strips ANTHROPIC_API_KEY", "fake-config-key" in tmp.read_text(), False)
    tmp.unlink()
finally:
    for k, v in saved.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v

check("OpenRouterClient still has local RAG",
      all(hasattr(prov.OpenRouterClient("k"), a) for a in ("files", "vector_stores", "file_text")),
      True)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)

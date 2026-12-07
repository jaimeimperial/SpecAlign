# SpecAlign

https://arxiv.org/abs/2605.25181

SpecAlign is a research prototype for **auditing and refining SystemVerilog Assertions (SVAs)** against a design's natural-language specification and its RTL.

Using an LLM, it judges each SVA as ENTAILS, CONTRADICTS or UNKNOWN with respect to the specification, re-checks the UNKNOWN ones against the RTL, refines the assertions that are inconsistent, and records the evidence behind every assertion it accepts.

- [Overview](#overview)
- [Setup](#setup)
- [Quick start](#quick-start)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Running a new design](#running-a-new-design)
- [Settings](#settings)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [License](#license)

## Overview

SpecAlign has two refinement loops, each of which checks, analyses and rewrites until the items align or the iteration limit is reached:

- **Property alignment loop** — natural-language properties (test plans) against the specification.
- **SVA alignment loop** — SVAs against the specification (or the accepted property bank), followed by an optional hierarchical pass against the RTL.

Every verdict is one of:

| Verdict | Value | Meaning |
| --- | --- | --- |
| ENTAILS | `1` | the reference supports the assertion |
| CONTRADICTS | `0` | the reference says otherwise |
| UNKNOWN | `2` | the reference is silent, ambiguous or incomplete |

The accepted (ENTAILS) assertions, with refined text where a refinement happened, are written to `sva_bank.txt` together with the quoted evidence for each one.

## Setup

Python 3.10 or newer (developed on 3.13).

```
git clone <repository-url> specalign
cd specalign
conda create -n specalign python=3.12
conda activate specalign
pip install -r config/requirements.txt
```

Copy `.env.example` to `.env` and fill in the key for the provider you use. Only one is needed:

```
OPENROUTER_API_KEY=<your key>     # PROVIDER="openrouter" (default)
ANTHROPIC_API_KEY=<your key>      # PROVIDER="anthropic"
OPENAI_API_KEY=<your key>         # PROVIDER="openai"
```

`.env` is ignored by git.

**Run every command from the repository root.**

Formal checking (optional) needs Cadence JasperGold with the FPV app, and the Coverage app for coverage metrics. `tools/jg_metrics.py` was developed against JasperGold 2024.09 and uses only the Python standard library, so it runs on a verification host without the environment above.

To check the installation without spending anything:

```
python tools/test_rtl_refine.py
python tools/test_parallel_anthropic.py
python tools/test_strip_assertions.py      # builds a local index; needs a key set, makes no API calls
```

## Quick start

Open `main.ipynb`, set `design_name` to a folder under `designs/`, and run the cells. The same thing as a script:

```python
import config.runs as runs
import config.settings as setgs

settings = setgs.RunConfig(
    PROPERTY_ALIGNMENT=False,      # SVA loop only
    PROPERTY_BANK_ALIGNMENT=False, # check SVAs against the specification
    SVA_ITERATIONS=2,
    RTL_CHECKING=True,             # re-check spec-UNKNOWN items against designs/<design>/rtl
)

manager = runs.RunManager()
manager.create_run("uart", settings=settings, run_tag="Demo")
manager.run()
print(manager.run_state.context.run_dir)
```

A run makes API calls for every item (several per item: one per reasoning path, per pass, per iteration). Start with a small design such as `uart` or `sockit`.

### What a run writes

Each run gets its own folder, `designs/<design>/runs/<run_tag>_<timestamp>/`:

| File | Contents |
| --- | --- |
| `run_settings.json` | the settings the run used (API keys removed) |
| `iteration_summary.txt` | verdict counts after every stage and iteration |
| `baseline_vs_final.txt` | spec-only verdicts next to the final ones |
| `signal_validation.txt` | assertions withheld from the RTL pass, with the names that did not resolve |
| `rtl_manual_review.txt` | assertions the RTL pass could not decide |
| `SVA_Evidence_Extraction/sva_bank.txt` | **the final accepted SVAs**, one per line |
| `SVA_Evidence_Extraction/sva_evidence.txt` | the evidence quoted for each accepted SVA |
| `<Stage>_<N>/results.csv` | one row per item for that stage: verdict, reasoning, retrieved context |
| `knowledge_bases.json` | what was indexed for retrieval |

## Reproducing the experiments

All scripts live in `tools/`, take `--help`, and write their summaries to `analysis/`. Most accept `--provider` and `--model`; use the model and reasoning strength you want to evaluate. LLM verdicts are stochastic, so repeated runs give close but not identical numbers.

### 1. Generated SVAs: APB, UART, SoCKit, openMSP430

The inputs are machine-generated SVAs in `designs/<design>/sva/all_svas.txt`.

```
python tools/run_sva_loop_all.py --dry-run     # size and rough cost, no API calls
python tools/run_sva_loop_all.py               # specification pass, then RTL pass
python tools/resume_rtl.py --dry-run           # what will be reused from the run above
python tools/resume_rtl.py                     # signal validation, RTL pass, RTL refinement, evidence
```

`run_sva_loop_all.py` writes one `SVALoop_<timestamp>` run per design. `resume_rtl.py` reuses that run's specification verdicts (so the two stages can be compared on the same items) and writes a `SVALoopResume_<timestamp>` run whose `SVA_Evidence_Extraction/sva_bank.txt` is the final refined set. Both take `--designs` to run a subset and `--resume` to skip designs that are already done. If a design has several `SVALoop_*` runs, pin the one to reuse in `SOURCE_RUNS` at the top of `tools/resume_rtl.py` and `tools/audit_vs_jg.py`.

### 2. Formal check with JasperGold

On a machine with `jg` on `PATH`:

```
python tools/jg_metrics.py                 # the refined SVAs: newest run's sva_bank.txt per design
python tools/jg_metrics.py --baseline      # the unrefined input SVAs
```

For every SVA this reports whether it compiles, whether FPV proves it, whether the proof is vacuous (antecedent never reachable), and — unless `--no-coverage` is given — the formal coverage of the proven set. Outputs:

| File | Contents |
| --- | --- |
| `analysis/jg_metrics.json` | everything, per design and per SVA |
| `analysis/jg_metrics_summary.csv` | one row per design |
| `analysis/jg_metrics_svas.csv` | one row per SVA line |
| `jg_work/<design>/<scope>/` | the generated `run.tcl`, file list, JasperGold log and raw results |

With `--baseline` (or `--tag <name>`) the same files get a `_baseline` (`_<name>`) suffix. Useful options: `--designs APB uart`, `--tcl-only` (generate the Tcl, run nothing), `--parse-only` (re-summarise existing work directories), `--run <design>=<run folder>` (pin a run), `--jg-cmd` (a different JasperGold command line), `--jobs` and `--max-jobs` (parallelism; each run takes a license).

On a Slurm cluster, edit the partition/account lines in `tools/jg_metrics.sbatch` and submit it instead; arguments are passed through:

```
sbatch tools/jg_metrics.sbatch
sbatch --time=04:00:00 tools/jg_metrics.sbatch --baseline
```

The module each SVA is proven in, the clock and the reset are chosen per design from the table at the top of `tools/jg_metrics.py` (`DESIGNS`); add an entry there for a new design.

### 3. What happened to the assertions SpecAlign did not accept

```
python tools/withheld_svas.py       # UNKNOWN: withheld by signal validation -> analysis/withheld/<design>.txt
python tools/undecided_svas.py      # UNKNOWN: checked by the RTL pass, no verdict -> analysis/undecided/<design>.txt

python tools/jg_metrics.py --no-coverage --tag withheld \
    --sva-file APB=analysis/withheld/APB.txt --sva-file uart=analysis/withheld/uart.txt \
    --sva-file sockit=analysis/withheld/sockit.txt --sva-file openmsp430=analysis/withheld/openmsp430.txt
python tools/jg_metrics.py --no-coverage --tag undecided \
    --sva-file APB=analysis/undecided/APB.txt --sva-file uart=analysis/undecided/uart.txt \
    --sva-file sockit=analysis/undecided/sockit.txt --sva-file openmsp430=analysis/undecided/openmsp430.txt
```

A run ends with only a handful of CONTRADICTS assertions, so those are checked from a hand-written file: put their final text in `analysis/contradicts/<design>.txt`, run `jg_metrics.py --tag contradicts --sva-file <design>=analysis/contradicts/<design>.txt`, and record their item ids in `CONTRADICTS` at the top of `tools/specalign_vs_jg.py`.

Then join SpecAlign's labels with JasperGold's results:

```
python tools/audit_vs_jg.py         # accepted / repaired / rejected vs JasperGold on the original text
python tools/specalign_vs_jg.py     # one row per original SVA: final label next to the JasperGold outcome
python tools/plot_contra_unknown.py # bar charts of the above -> analysis/figures/
```

### 4. Golden assertions: OpenTitan AES, SPI device, sysrst_ctrl, I2C

The SVAs for these four designs are the assertions in the OpenTitan RTL itself, so the correct verdict for each is ENTAILS. Because they are lifted from the RTL, the pipeline strips all verification code from the RTL before indexing it (`RTL_STRIP_ASSERTIONS=True`), so an assertion cannot be matched against its own text.

```
python tools/rerun_golden_stripped.py                    # all four designs
python tools/rerun_golden_stripped.py aes spi_device     # a subset
python tools/golden_exclusions.py                        # the golden assertions that cannot be scored, and why
```

### 5. Mutation testing

Mutants are generated deterministically from the golden assertions (polarity inversion, temporal shift, vacuity, wrong signal), so the correct verdict for each is CONTRADICTS.

```
python tools/make_mutants.py --emit-jg-svas   # analysis/mutants_v4.json, plus per-design SVA files
python tools/check_mutants.py                 # static validity checks on the mutant set
python tools/run_mutants_v4.py                # specification pass, then RTL pass, over the mutants
```

A syntactic mutation is not guaranteed to be false of the RTL. The per-design files written by `--emit-jg-svas` can be screened with `tools/jg_metrics.py --sva-file ... --tag mutants` to keep only the mutants a counterexample refutes.

### 6. Ablations and cost

| Script | What it measures |
| --- | --- |
| `tools/ablate_paths.py` | the number of reasoning paths (`REASONING_PATH_NUM`) on one design |
| `tools/ablate_golden_paths.py` | the same on the golden set, where accuracy is measurable |
| `tools/cost_breakdown.py` | tokens and cost per pipeline step, on a small sample |
| `tools/measure_token_cap.py` | the output-token cap a batched request needs |
| `tools/compare_models_stripped.py`, `tools/summarize_leak_study.py` | summaries over the outputs of sections 4 and 5; the file names they read are listed in their docstrings |
| `tools/collect_batches.py`, `tools/run_ablation_until_done.py` | collect and resume OpenRouter batch jobs |
| `tools/export_prompts_tex.py` | the method's prompts as LaTeX, generated from `config/prompt.py` |

## Running a new design

Copy `designs/template` to `designs/<design_name>` and fill it in:

| Folder | Contents |
| --- | --- |
| `spec/` | the specification: PDF, Markdown or text files |
| `sva/` | **one** `.txt` file, one SVA per line |
| `plans/` | **one** `.txt` file, one natural-language property per line (only needed for the property loop) |
| `rtl/` | RTL sources (`.v`, `.sv`, `.vhd`, ...), subfolders included (only needed for `RTL_CHECKING=True`) |

An SVA line may end with `// module=<name>` to say which module it belongs to, as the OpenTitan sets do. Blank lines are ignored; an item's id is its position among the non-blank lines.

Then set `design_name` in `main.ipynb` (or pass it to `create_run`) and run. Outputs go to `designs/<design_name>/runs/`, which is created on the first run.

## Settings

Settings are fields of `RunConfig` in `config/settings.py`; pass any of them to `setgs.RunConfig(...)`. The comments in that file are the full reference. The ones used most:

| Parameter | Description | Default |
| --- | --- | --- |
| `PROVIDER` | `openrouter`, `anthropic` or `openai` | `openrouter` |
| `MODEL` | reasoning model. OpenRouter needs a namespaced id (`vendor/model`); the other providers do not | `moonshotai/kimi-k2.6` |
| `ANTHROPIC_MODEL` | model used with `PROVIDER="anthropic"` when `MODEL` is left at its default | `claude-opus-5` |
| `REASONING_STRENGTH` | reasoning effort requested from the model | `medium` |
| `PROPERTY_ALIGNMENT` | run the property alignment loop | `True` |
| `PROPERTY_ITERATIONS` | maximum refinement iterations for properties | `3` |
| `SVA_ALIGNMENT` | run the SVA alignment loop | `True` |
| `SVA_ITERATIONS` | maximum refinement iterations for SVAs | `3` |
| `PROPERTY_BANK_ALIGNMENT` | check SVAs against the accepted property bank instead of the specification | `True` |
| `EVALUATION` | judge the SVAs only, with no refinement | `False` |
| `REASONING_PATH_NUM` | reasoning paths voted over per verdict (self-consistency) | `3` |
| `ITEM_WORKERS` | items checked concurrently | `4` |
| `RTL_CHECKING` | re-check spec-UNKNOWN items against the RTL | `False` |
| `RTL_PATHS` | where the RTL lives; `None` means `designs/<design_name>/rtl` | `None` |
| `RTL_STRIP_ASSERTIONS` | remove assertions and other verification code from the RTL before indexing it | `True` |
| `SIGNAL_VALIDATION` | deterministic signal-name check before the RTL pass | `True` |
| `RTL_REFINEMENT` | refine assertions the RTL pass contradicts, then re-check them | `True` |
| `RTL_ITERATIONS` | maximum refine/re-check rounds after the RTL pass | `3` |
| `RTL_TOP_K` | RTL chunks retrieved per item; `None` reuses `RAG_TOP_K` | `15` |
| `RAG_ENABLED` | retrieve relevant passages instead of attaching whole documents. Required for `openrouter` and `anthropic` | `True` |
| `RAG_TOP_K` | specification chunks retrieved per item | `6` |
| `RAG_CHUNK_CHARS` / `RAG_CHUNK_OVERLAP` | chunking of the local index | `1200` / `200` |
| `RAG_SIGNAL_ANCHORING` | always retrieve the RTL that declares or drives a signal named in the assertion | `True` |
| `EVIDENCE_VERDICTS` | verdicts that evidence extraction runs on | `(1,)` |
| `BATCH_MODE` | OpenRouter only: use the `:batch` variant of the model | `False` |
| `PROMPT_CACHING` | ask the provider to cache the repeated prompt prefix | `False` |
| `USAGE_STATS` | print token usage per stage | `False` |

API keys are read from `.env`; do not put them in `config/settings.py`.

## How it works

### Hierarchical RTL checking

Alignment runs in two passes. The specification pass classifies every item as ENTAILS, CONTRADICTS or UNKNOWN. An UNKNOWN means the specification is silent, ambiguous or incomplete for that behaviour, which usually points at an implementation detail rather than a bad assertion. The second pass re-checks **only those UNKNOWNs** against the RTL, which is the authoritative description of what the design actually does.

```python
settings = setgs.RunConfig(
    RTL_CHECKING=True,                 # off by default
    RTL_PATHS="./designs/APB/rtl",     # or omit: defaults to designs/<design_name>/rtl
)
```

The pass is optional: with no RTL present it prints a warning and skips, leaving the UNKNOWNs untouched. `RTL_CHECKING=True` requires `RAG_ENABLED=True`, because the pass retrieves the relevant RTL per item.

**Items the specification already resolved are never revisited.** Only UNKNOWNs are escalated, so the RTL cannot overturn a specification verdict. Each item keeps both:

| Field | Meaning |
| --- | --- |
| `item.spec_verdict` | the verdict from the specification pass, before the RTL pass ran |
| `item.verdict` | the current verdict; equals `spec_verdict` unless the RTL resolved it |
| `item.verdict_level` | `"spec"` or `"rtl"`: which level decided the current verdict |

Results carry the same provenance in `StageResult.check_level`, so the CSVs let you split specification-decided from RTL-decided items afterwards. The stage reports both scores, in this form (illustrative values):

```
-- Pass 1: specification --
Alignment Score: 0.25
# of Entails: 1 | # of Contradicts: 1 | # of Unknown: 2

-- Pass 2: RTL (spec-UNKNOWN items only) --
Checked against RTL: 2 | Resolved by RTL: 2
  -> Entails: 1
  -> Contradicts: 1   (spec-silent but RTL-contradicting)
Still Unknown: 0

-- Combined --
Alignment Score: 0.5  (2/4 entails)
```

With `RTL_REFINEMENT=True`, assertions the RTL pass contradicts are rewritten using the specification and the RTL together, then re-checked, for up to `RTL_ITERATIONS` rounds. Assertions the RTL pass leaves UNKNOWN are **not** refined — the deciding logic was not in the retrieved RTL, so there is nothing to refine against — and are listed in `rtl_manual_review.txt`.

### Signal validation

Before the RTL pass, `SignalValidation` checks — deterministically, with no model calls — whether each assertion names signals the RTL actually contains. It makes no semantic judgement and never writes `item.verdict`.

The RTL pass cannot do this itself. It sees a retrieved subset of the design, so a name it cannot find is evidence about retrieval, not about the design. Checking the whole symbol table is what makes absence conclusive, and keeps that judgement out of the model.

Four outcomes, recorded in `item.signal_status`:

| Status | Meaning | Reaches the RTL pass |
| --- | --- | --- |
| `ok` | every name found in the RTL as written | yes |
| `repaired` | names matched only case-insensitively; the text is rewritten to the RTL's spelling | yes |
| `spec_only` | names the specification uses but this RTL does not | no |
| `invented` | names in neither source | no |

A case repair is deterministic and reversible: the original is kept in `item.text_before_repair`, and `item.repaired_signals` records each substitution. Withheld items keep their specification verdict and are listed, with the offending names, in `<run_dir>/signal_validation.txt`. Set `SIGNAL_VALIDATION=False` to send every UNKNOWN to the RTL pass regardless.

### Providers

| | OpenRouter (default) | Anthropic | OpenAI |
| --- | --- | --- | --- |
| Setting | `PROVIDER="openrouter"` | `PROVIDER="anthropic"` | `PROVIDER="openai"` |
| Model id | namespaced, e.g. `moonshotai/kimi-k2.6` | e.g. `claude-opus-5` | e.g. `gpt-5` |
| Reference documents | retrieval only | retrieval only | Files API, or retrieval |
| Knowledge bases | local TF-IDF index | local TF-IDF index | hosted vector stores |
| Batch mode | yes (`BATCH_MODE=True`) | no | no |

```python
settings = setgs.RunConfig(MODEL="moonshotai/kimi-k2.6", REASONING_STRENGTH="high")   # OpenRouter
settings = setgs.RunConfig(PROVIDER="anthropic", MODEL="claude-opus-5")
settings = setgs.RunConfig(PROVIDER="openai", MODEL="gpt-5")
```

`config/providers.py` and `config/anthropic_provider.py` put all three behind one interface, so the pipeline itself is provider-agnostic.

On OpenRouter and Anthropic, retrieval is the only way reference material reaches the model, so `RunConfig` rejects `RAG_ENABLED=False` for them, and a knowledge base that fails to index raises instead of falling back. **Retrieval there is lexical, not semantic**: chunks are ranked by TF-IDF cosine similarity. Specification text usually shares vocabulary with the assertion being checked, so this retrieves well, but it will not match pure paraphrases the way embeddings do. Tune `RAG_CHUNK_CHARS` and `RAG_TOP_K` if recall looks thin.

Not every OpenRouter model supports reasoning. On models that do not, `REASONING_STRENGTH` has no effect; the alignment loops still run normally.

### Knowledge bases and retrieval

SpecAlign builds a knowledge base from the files in `designs/<design_name>/spec` (`spec`), from the RTL when `RTL_CHECKING=True` (`rtl`), and from the accepted property bank after property evidence extraction (`property_bank`). You can add your own after creating a run:

```python
from config.runs import RunManager
from config.settings import RunConfig

settings = RunConfig(RAG_EXTRA_KB_NAMES=["protocol_notes"])

manager = RunManager()
manager.create_run("APB", settings=settings, run_tag="rag_test")

# Paths may be absolute, relative to the repository root, or relative to designs/<design_name>.
manager.create_knowledge_base("protocol_notes", ["notes/errata.txt", "notes/timing.pdf"])

manager.run()
```

To choose knowledge bases per stage:

```python
settings = RunConfig(
    RAG_PROPERTY_KB_NAMES=["spec", "protocol_notes"],
    RAG_SVA_KB_NAMES=["property_bank", "spec"],
    RAG_INCONSISTENCY_KB_NAMES=["spec", "protocol_notes"],
    RAG_EVIDENCE_KB_NAMES=["spec"],
)
```

If `RAG_SVA_KB_NAMES` is `None`, SVA alignment uses `property_bank` when `PROPERTY_BANK_ALIGNMENT=True` and `spec` otherwise.

Each run records what it indexed in `knowledge_bases.json`, and every stage's `results.csv` includes the passages retrieved for each verdict, so you can audit what supported the model's decision. If every item reports no retrieved passages, inspect `knowledge_bases.json` first.

## Repository layout

```
config/         the method
  settings.py     RunConfig: every setting, with its rationale
  runs.py         RunManager: creates a run and sequences the stages
  stages.py       alignment checking, inconsistency analysis, refinement, evidence, signal validation
  prompt.py       all prompts
  providers.py, anthropic_provider.py, batch_provider.py, batch_journal.py
                  provider clients, local retrieval, RTL assertion stripping, batch mode
  svaclass.py     item and result data classes
tools/          experiment, formal-check and analysis scripts (see above)
designs/        benchmark inputs: spec/, rtl/, sva/, plans/ per design, and a template
analysis/       empty; scripts write their results here
main.ipynb      run one design
```

from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict
from tqdm import tqdm
from math import floor

import hashlib
import json
import re
import pandas as pd
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import config.prompt as prompt
import config.settings as settings
import config.svaclass as sc
import config.providers as providers

# A verdict reported on a line of its own -- what the prompts ask for.
_VERDICT_LINE_RE = re.compile(r"^\s*([012])\s*$", re.M)
# "VERDICT: 0", "Verdict is 1", "verdict = 2".
_VERDICT_LABEL_RE = re.compile(r"verdict\s*(?:is\b)?\s*[:=-]?\s*([012])\b", re.I)
# A bare 0/1/2 that is not part of a word, a hierarchical name or a sized
# literal: `cio_key1_out_en_o` and `1'b1` must not match.
_VERDICT_TOKEN_RE = re.compile(r"(?<![\w'.])([012])(?![\w'.])")


def parse_verdict(text):
    """The verdict a reasoning path reported, or None if it reported none.

    The answer is read from the END of the reply, never the start. Taking the
    first 0/1/2 CHARACTER anywhere in the text -- which this used to do --
    reads a digit out of prose, a signal name or a Verilog literal instead of
    the verdict the model actually gave.

    That was not hypothetical. On sysrst_ctrl's eight identical output-enable
    assertions, each contradicted by a one-line `assign cio_X_en_o = 1'b1;`,
    the model emitted 0 on every reasoning path for all eight -- yet three were
    recorded ENTAILS and one UNKNOWN, because the first digit in the reply came
    from "is never 1", from `1'b1`, or from the signal's own name
    (`cio_key1_out_en_o` -> 1, `cio_key2_out_en_o` -> 2).

    Returning None for an unparseable path is deliberate: the caller skips it,
    and a vote with no readable paths falls back to UNKNOWN rather than to a
    verdict scraped out of punctuation.
    """
    if not text:
        return None
    body = text.strip()
    for pattern in (_VERDICT_LINE_RE, _VERDICT_LABEL_RE):
        hits = pattern.findall(body)
        if hits:
            return int(hits[-1])
    # Last resort: a bare digit on the final non-empty line. Confined to that
    # line so a digit in mid-reply prose cannot stand in for an answer.
    for line in reversed(body.splitlines()):
        if line.strip():
            hits = _VERDICT_TOKEN_RE.findall(line)
            return int(hits[-1]) if hits else None
    return None


@dataclass
class Stage:
    name: str = "UNKNOWN"
    results_dir: Optional[Path] = None
    input_attr: str = "prop"

    def run(self, state):
        self.update_name()
        print(f" ============= Running {self.name} =============")
        # Recreate when the name has moved on. A stage that runs more than once
        # bumps `iteration`, and holding the first directory made every later
        # pass overwrite the earlier results.csv: the RTL pass's re-check was
        # landing on top of the first pass and erasing it.
        if self.results_dir is None or self.results_dir.name != self.name:
            self.create_stage_dirs(state)
        if state.context.settings.USAGE_STATS:
            start = time.time()
            print("------------------------------")
            print(f"TIMER STARTED FOR {self.name}")
            print("------------------------------")
        self.execute(state)
        if state.context.settings.USAGE_STATS:
            end = time.time()
            print(f"TIME TAKEN FOR {self.name}: {end - start}")
        self.save_results(state)
        

    def update_name(self):
        pass

    def create_stage_dirs(self, state):
        self.results_dir = (state.context.run_dir / f"{self.name}")
        try:
            self.results_dir.mkdir()
            print(f"[INFO]: Successfully Created Results Directory:\n{self.results_dir}")
        except:
            print(f"[WARNING]: Directory already at {self.results_dir}")

    def save_results(self, state):
        print(f"[INFO]: Saving results for {self.name}")
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")

        rows = []
        for item_id, item in dictionary.items():
            result = item.get_result(self.name)

            if result is None:
                continue

            row = asdict(result)
            row["item_id"] = item_id
            row["stage_name"] = self.name

            rows.append(row)
            
        df = pd.DataFrame(rows)
        df.to_csv(self.results_dir/"results.csv", index=False)
        
    def execute(self, state):
        raise RuntimeError(f"[ERROR]: Execute Function Not Implemented for Stage Name - {self.name}")

    def rag_enabled(self, state):
        return getattr(state.context.settings, "RAG_ENABLED", False)

    def item_lock(self):
        """Lock for stage state shared across items checked in parallel."""
        lock = self.__dict__.get("_item_lock")
        if lock is None:
            lock = threading.Lock()
            self.__dict__["_item_lock"] = lock
        return lock

    def for_each_item(self, state, items, fn, desc):
        """Run fn(item_id, item) over items, ITEM_WORKERS at a time.

        Items are independent, so they run in parallel. Everything inside fn --
        including one item's reasoning paths -- stays sequential, which keeps the
        self-consistency early exit: at k=3 the third path is never sent once the
        first two agree. Parallelising paths too would have to give that up.

        ITEM_WORKERS=1 is the original sequential loop. The first exception from
        any item is re-raised, after cancelling items that have not started.
        """
        items = list(items)
        workers = int(getattr(state.context.settings, "ITEM_WORKERS", 1) or 1)
        if workers <= 1 or len(items) <= 1:
            for item_id, item in tqdm(items, desc=desc):
                fn(item_id, item)
            return

        self.item_lock()  # create it before any worker could race to
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            futures = [pool.submit(fn, item_id, item) for item_id, item in items]
            try:
                for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    # ---- hooks the hierarchical RTL pass overrides ----
    # Which reference level this stage checks against: "spec" or "rtl".
    check_level = "spec"

    def should_check(self, item):
        """Whether this stage should evaluate `item`.

        The specification pass skips anything already resolved as ENTAILS(1) or
        parked as UNKNOWN(2). The RTL pass inverts this and takes only the
        UNKNOWNs.
        """
        return item.verdict not in (1, 2)

    def top_k(self, state):
        return getattr(state.context.settings, "RAG_TOP_K", 6)

    def property_text(self, state, item, nl_text):
        """The property as stated to the model.

        Prose references need the natural-language summary. Code references do
        not: paraphrasing SystemVerilog into English and then comparing that
        English against SystemVerilog loses the precision that decides the
        question, and can introduce conditions the assertion never had.
        """
        return nl_text

    def retrieval_query(self, state, item, nl_text):
        """Text used to search the knowledge base for this item.

        Prose knowledge bases match the natural-language summary best. Code
        knowledge bases match the assertion itself best, because an SVA cites
        RTL identifiers verbatim while the summary paraphrases them.
        """
        return nl_text

    def reasoning_path_num(self, state):
        return state.context.settings.REASONING_PATH_NUM

    def with_retrieved_context(self, state, input_prompt, retrieved_context):
        strict_instruction = ""
        if getattr(state.context.settings, "RAG_STRICT_CONTEXT", True):
            strict_instruction = (
                "\nUse only these retrieved reference passages as the reference source. "
                "If the retrieved passages do not contain enough evidence, classify the item as UNKNOWN "
                "or state that the support is missing.\n"
            )

        context = retrieved_context or "No relevant reference passages were retrieved."

        return (
            f"{input_prompt}\n\n"
            "The reference material for this call is provided below as retrieved passages, not as an attached file.\n"
            f"RETRIEVED REFERENCE PASSAGES:\n"
            f"{context}"
            f"{strict_instruction}"
        )

    def _result_field(self, obj, field, default=None):
        if isinstance(obj, dict):
            return obj.get(field, default)
        return getattr(obj, field, default)

    def _result_text(self, result):
        content = self._result_field(result, "content", [])
        chunks = []

        if isinstance(content, str):
            return content

        for item in content or []:
            text = self._result_field(item, "text")
            if text is None:
                text = self._result_field(item, "content")
            if text:
                chunks.append(str(text))

        if chunks:
            return "\n".join(chunks)

        text = self._result_field(result, "text")
        return "" if text is None else str(text)

    def limit_retrieval_query(self, state, query):
        max_chars = getattr(state.context.settings, "RAG_QUERY_MAX_CHARS", 4096)
        query = re.sub(r"\s+", " ", str(query or "")).strip()

        if max_chars is None or max_chars <= 0 or len(query) <= max_chars:
            return query

        marker = " ...[query truncated]... "
        if max_chars <= len(marker):
            limited = query[:max_chars]
        else:
            content_chars = max_chars - len(marker)
            head_chars = int(content_chars * 0.75)
            tail_chars = content_chars - head_chars
            limited = query[:head_chars] + marker + query[-tail_chars:]

        print(f"[INFO]: RAG query truncated from {len(query)} to {len(limited)} characters")
        return limited

    def validate_knowledge_base(self, kb_name, kb):
        files = kb.get("files", [])
        failed_files = [file for file in files if file.get("status") == "failed"]
        usable_files = [
            file for file in files
            if file.get("status") in (None, "completed", "processed", "ready")
        ]
        fallback_file_ids = kb.get("fallback_file_ids", [])

        if failed_files and not usable_files:
            if fallback_file_ids:
                print(
                    f"[WARNING]: Knowledge base '{kb_name}' has no indexed files; "
                    "using direct file attachment fallback."
                )
                return False

            details = "; ".join(
                f"{file.get('path')} status=failed last_error={file.get('last_error')}"
                for file in failed_files
            )
            raise RuntimeError(
                f"RAG knowledge base '{kb_name}' has no successfully indexed files. {details}"
            )

        if files and not usable_files:
            if fallback_file_ids:
                print(
                    f"[WARNING]: Knowledge base '{kb_name}' is not ready; "
                    "using direct file attachment fallback."
                )
                return False

            details = "; ".join(
                f"{file.get('path')} status={file.get('status')} last_error={file.get('last_error')}"
                for file in files
            )
            raise RuntimeError(
                f"RAG knowledge base '{kb_name}' is not ready for retrieval. {details}"
            )

        if failed_files:
            details = ", ".join(str(file.get("path")) for file in failed_files)
            print(f"[WARNING]: Knowledge base '{kb_name}' has failed files that will not retrieve: {details}")

        return True

    def rag_only(self, state):
        # getattr keeps this working for run states pickled before PROVIDER existed.
        # Neither provider has a Files API here, so retrieval is the only path.
        provider = getattr(state.context.settings, "PROVIDER", "openai")
        return str(provider).strip().lower() in ("openrouter", "anthropic")

    def fallback_file_ids_for_knowledge_bases(self, state, knowledge_base_names):
        file_ids = []
        if not knowledge_base_names:
            return file_ids

        # OpenRouter has no Files API, so there is nothing to fall back to:
        # retrieval is the only reference path.
        if self.rag_only(state):
            return file_ids

        for kb_name in knowledge_base_names:
            kb = state.context.knowledge_bases.get(kb_name)
            if not kb:
                continue
            for file_id in kb.get("fallback_file_ids", []):
                if file_id not in file_ids:
                    file_ids.append(file_id)

        return file_ids

    def retrieve_context(self, state, query, knowledge_base_names):
        settings = state.context.settings
        client = state.context.client
        passages = []
        sources = []
        query = self.limit_retrieval_query(state, query)

        if not knowledge_base_names:
            return "", []

        for kb_name in knowledge_base_names:
            kb = state.context.knowledge_bases.get(kb_name)
            if not kb:
                print(f"[WARNING]: Knowledge base '{kb_name}' does not exist; skipping retrieval")
                continue
            if not self.validate_knowledge_base(kb_name, kb):
                continue

            vector_store_id = kb["vector_store_id"]
            results = client.vector_stores.search(
                vector_store_id=vector_store_id,
                query=query,
                max_num_results=self.top_k(state),
            )

            data = self._result_field(results, "data", results)
            for result in list(data)[: self.top_k(state)]:
                score = self._result_field(result, "score")
                threshold = getattr(settings, "RAG_SCORE_THRESHOLD", None)
                if threshold is not None and score is not None and score < threshold:
                    continue

                text = self._result_text(result).strip()
                if not text:
                    continue

                filename = (
                    self._result_field(result, "filename")
                    or self._result_field(result, "file_name")
                    or self._result_field(result, "source")
                    or "unknown"
                )
                file_id = self._result_field(result, "file_id")
                score_text = f"{score:.3f}" if isinstance(score, (float, int)) else "n/a"
                header = f"[KB: {kb_name} | SOURCE: {filename} | SCORE: {score_text}]"
                passages.append(f"{header}\n{text}")
                sources.append({
                    "knowledge_base": kb_name,
                    "vector_store_id": vector_store_id,
                    "file_id": file_id,
                    "filename": filename,
                    "score": score,
                    "text": text,
                    "anchored": self._result_field(result, "anchored", False),
                    "anchor_signals": self._result_field(result, "anchor_signals"),
                })

        return "\n\n".join(passages), sources

    def default_kb_names(self, state, purpose):
        settings = state.context.settings
        spec_kb = settings.RAG_SPEC_KB_NAME
        prop_bank_kb = settings.RAG_PROPERTY_BANK_KB_NAME

        if purpose == "rtl":
            names = list(settings.RTL_KB_NAMES or [settings.RAG_RTL_KB_NAME])
        elif purpose == "rtl_inconsistency":
            # Both levels. The item reached the RTL pass because the spec could
            # not resolve it, so refining it spec-only would discard the
            # evidence that produced the verdict -- but the specification is
            # still the standard the assertion has to align to, so it stays.
            rtl_names = list(settings.RTL_KB_NAMES or [settings.RAG_RTL_KB_NAME])
            names = list(settings.RAG_RTL_INCONSISTENCY_KB_NAMES
                         or ([spec_kb] + rtl_names))
        elif purpose == "alignment":
            if self.input_attr == "sva":
                if settings.RAG_SVA_KB_NAMES is not None:
                    names = list(settings.RAG_SVA_KB_NAMES)
                elif settings.PROPERTY_BANK_ALIGNMENT and settings.PROPERTY_ALIGNMENT:
                    names = [prop_bank_kb]
                else:
                    names = [spec_kb]
            else:
                names = list(settings.RAG_PROPERTY_KB_NAMES)
        elif purpose == "evidence":
            names = list(settings.RAG_EVIDENCE_KB_NAMES or [spec_kb])
        else:
            names = list(settings.RAG_INCONSISTENCY_KB_NAMES or [spec_kb])

        for name in settings.RAG_EXTRA_KB_NAMES:
            if name not in names:
                names.append(name)

        if prop_bank_kb in names and prop_bank_kb not in state.context.knowledge_bases:
            print(f"[WARNING]: Knowledge base '{prop_bank_kb}' is not available; using '{spec_kb}' instead")
            names = [spec_kb if name == prop_bank_kb else name for name in names]

        return names

    def prompt(self, state, sys_prompt, input_prompt, file_id=False, reasoning=True):
        content = []
        settings = state.context.settings
        
        if file_id != False:
            file_ids = file_id if isinstance(file_id, list) else [file_id]
            for current_file_id in file_ids:
                file_dict = {
                    "type":"input_file",
                    "file_id": current_file_id,
                }
                content.append(file_dict)

        text = {
            "type":"input_text",
            "text":input_prompt
        }
        content.append(text)

        client = getattr(state.context, "client")
        
        if reasoning==False:
            response = client.responses.create(
                model=settings.model_id(),
                instructions=sys_prompt,
                input = [ {
                    "role":"user",
                    "content":content
                }],
                reasoning={
                    # None disables reasoning outright, which is what this step
                    # wants and what most endpoints allow. Where an endpoint
                    # refuses (claude-opus-5.5:batch rejects the whole batch),
                    # REASONING_MIN_EFFORT asks for the least it will accept.
                    "effort": getattr(settings, "REASONING_MIN_EFFORT", None),
                },
            )
        else:
            response = client.responses.create(
                model=settings.model_id(),
                instructions=sys_prompt,
                input = [{
                    "role": "user",
                    "content":content
                }],
                reasoning={
                    "effort": settings.REASONING_STRENGTH,
                    "summary": "detailed"
                },
            )

        return response

@dataclass
class AlignmentChecking(Stage):
    iteration: int = 0
    score: int = 0
    reasoning_traces: int = 0
    reasoning_tokens: int = 0
    def __init__(self, input_attr):
        self.input_attr = input_attr
        self.update_name()
        
    def update_name(self):
        if self.input_attr == "sva":
            self.name = "SVA_Alignment_Checking_" + str(self.iteration)
        else:
            self.name = "Property_Alignment_Checking_" + str(self.iteration)
    
    def source_file(self, state):
        file_id = state.context.files["spec_file"]
        if self.input_attr == "sva" and state.context.settings.PROPERTY_BANK_ALIGNMENT and state.context.settings.PROPERTY_ALIGNMENT:
            if "prop_bank" in state.context.files:
                print(f"\n[INFO]: Running Alignment Checking with Property Bank")
                file_id = state.context.files["prop_bank"]
            else:
                print(f"\n[WARNING]: Property Bank is not available; running Alignment Checking with Specification")
        else:
            print(f"\n[INFO]: Running Alignment Checking with Specification")
        return file_id

    def source_knowledge_bases(self, state):
        kb_names = self.default_kb_names(state, purpose="alignment")
        print(f"\n[INFO]: Running Alignment Checking with RAG knowledge bases: {kb_names}")
        return kb_names

    def system_prompt(self):
        return prompt.ALIGN_PROMPT

    def input_prefix(self):
        return prompt.ALIGN_CHECK_INPUT

    def record_verdict(self, item, verdict):
        item.verdict = verdict
        item.verdict_level = self.check_level
        if self.check_level == "spec":
            item.spec_verdict = verdict
        # Write-once baselines. `spec_verdict` is rewritten by every spec pass
        # and `verdict` by every pass of either kind, so without these the
        # only recoverable state is the end state: refinement erases the very
        # numbers a before/after comparison needs. `is None` rather than a
        # truth test -- CONTRADICTS is 0.
        if self.check_level == "spec" and item.initial_spec_verdict is None:
            item.initial_spec_verdict = verdict
        elif self.check_level == "rtl" and item.initial_rtl_verdict is None:
            item.initial_rtl_verdict = verdict

    def save_results(self, state):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")

        filepath = self.results_dir/f"results_{self.iteration}.txt"
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"Iteration: {self.iteration}\nALIGN SCORE: {self.score}\nTotal Reasoning Paths: {self.reasoning_traces}\nTotal Reasoning Tokens: {self.reasoning_tokens}\n\n")

        for item_id, item in dictionary.items():
            result = item.get_result()
            if result is None:
                reasoning = ""
                retrieved = ""
            else:
                reasoning = f"\nREASONING:\n{result.reasoning}"
                retrieved = f"\nRETRIEVED CONTEXT:\n{result.retrieved_context}\n" if result.retrieved_context else ""
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(f"ID {item.id} - {item.original_text}{reasoning}{retrieved}VERDICT:\n{item.verdict}\n\n")

    def summary_cache_path(self, state):
        """Where summaries persist, keyed by design rather than by run.

        A summary depends only on the assertion text, so it stays valid across
        runs of the same design and there is no reason to buy it twice.
        """
        return Path(state.context.base_dir) / "nl_summaries.json"

    def load_summary_cache(self, state):
        path = self.summary_cache_path(state)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[WARNING]: could not read {path.name} ({exc}); regenerating")
            return {}

    def save_summary_cache(self, state, cache):
        path = self.summary_cache_path(state)
        try:
            path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        except OSError as exc:
            print(f"[WARNING]: could not write {path.name}: {exc}")

    def summary_generation(self, state):
        svas = getattr(state, "svas")

        # Summaries are cached on disk: kept in memory only, an interrupted run
        # would throw away every one it had paid for.
        cache = self.load_summary_cache(state)
        cache_lock = threading.Lock()
        before = len(cache)

        def key_of(text):
            return hashlib.sha1(text.encode("utf-8")).hexdigest()

        def summarise(sva_id, item):
            if not self.should_check(item):
                return
            # Text is unchanged since the last summary, so reuse it. This keeps
            # the RTL pass from re-summarising items the spec pass already did.
            if getattr(item, "nl_summary", None) and item.text == item.original_text:
                return
            cached = cache.get(key_of(item.text))
            if cached:
                item.nl_summary = cached
                return
            sva = item.text
            #print(f"SVA {sva_id} - {sva}")
            # Removing the number if it exists here
            sva = re.sub(r"^\s*\d+[\.\)]\s*", "", sva).strip()
        
            clock = None
            m = re.search(r"@\((.*?)\)", sva)
            if m:
                clock = m.group(1).strip()
        
            disable_iff = None
            m = re.search(r"disable\s+iff\s*\((.*?)\)", sva)
            if m:
                disable_iff = m.group(1).strip()
                
            # implication split
            op = None
            antecedent = None
            imp_match = re.search(r"(\|\-\>|\|\=\>)", sva)
            if imp_match:
                op = imp_match.group(1)
                left, right = re.split(r"\|\-\>|\|\=\>", sva, maxsplit=1)
                left = left.strip()
                right = right.strip().rstrip(";").strip()
            
                antecedent = re.sub(r"@\((.*?)\)", "", left).strip()
                antecedent = re.sub(r"disable\s+iff\s*\((.*?)\)", "", antecedent).strip()
        
            temporal = None
            consequent = None
            if imp_match:
                m = re.search(r"(##\[[^\]]+\]|##\d+|\[\*\d+\]|\[\+\])", right)
                if m:
                    temporal = m.group(1)
                    consequent = right.replace(str(temporal + " "), "")
                else:
                    consequent = right
            
            svair = sc.SVAIR(
                clock=clock,
                disable_iff=disable_iff,
                op=op,
                antecedent=antecedent,
                temporal=temporal,
                consequent=consequent,
                raw=sva
            )

            response = self.prompt(
                state=state,
                sys_prompt=prompt.SVA_NL_PROMPT,
                input_prompt=prompt.SVA_NL_INPUT + str(svair),
                reasoning=False
            )

            item.nl_summary = response.output_text

            # Persist as each one lands, not at the end: a stop mid-stage would
            # otherwise discard every summary bought so far. Flushed in batches
            # so N items do not mean N rewrites of the same file.
            with cache_lock:
                cache[key_of(item.text)] = item.nl_summary
                if len(cache) % 25 == 0:
                    self.save_summary_cache(state, cache)

        self.for_each_item(state, svas.items(), summarise, "Generating NL Summaries")

        if len(cache) != before:
            self.save_summary_cache(state, cache)
            print(f"[INFO]: NL summaries: {before} reused, {len(cache) - before} new "
                  f"-> {self.summary_cache_path(state).name}")
        elif before:
            print(f"[INFO]: NL summaries: all {before} reused from "
                  f"{self.summary_cache_path(state).name}")

    def self_consistency(self, state, file_id=None, knowledge_base_names=None):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
            self.summary_generation(state)
        else:
            dictionary = getattr(state, "properties")

        def check_item(item_id, item):
            # Skip alignment checking of entailing properties or SVAs
            if not self.should_check(item):
                print(f"[INFO]: Skipping Alignment Checking for ID - {item_id}")
                return

            # Gets the natural language text depending on which alignment loop
            if self.input_attr == "sva":
                nl_text = getattr(item, "nl_summary")
            else:
                nl_text = getattr(item, "text")

            retrieved_context = None
            retrieved_sources = None
            if self.rag_enabled(state):
                retrieved_context, retrieved_sources = self.retrieve_context(
                    state=state,
                    query=self.retrieval_query(state, item, nl_text),
                    knowledge_base_names=knowledge_base_names,
                )
                fallback_file_ids = self.fallback_file_ids_for_knowledge_bases(
                    state=state,
                    knowledge_base_names=knowledge_base_names,
                )
                if fallback_file_ids:
                    input_text = self.input_prefix() + self.property_text(state, item, nl_text)
                    prompt_file_id = fallback_file_ids
                    retrieved_sources = (retrieved_sources or []) + [{
                        "fallback": "direct_file_attachment",
                        "file_ids": fallback_file_ids,
                    }]
                else:
                    input_text = self.with_retrieved_context(
                        state=state,
                        input_prompt=self.input_prefix() + self.property_text(state, item, nl_text),
                        retrieved_context=retrieved_context,
                    )
                    prompt_file_id = False
            else:
                input_text = self.input_prefix() + self.property_text(state, item, nl_text)
                prompt_file_id = file_id

            # Generate k number of reasoning paths
            paths = []
            counts = {0: 0, 1: 0, 2: 0}
            verdict = 2
            #print(f"Reasoning Path: {floor(state.context.settings.REASONING_PATH_NUM / 2)}")
            for i in range(self.reasoning_path_num(state)):
                response = self.prompt(
                    state=state,
                    sys_prompt=self.system_prompt(),
                    input_prompt=input_text,
                    file_id=prompt_file_id
                )
                output = response.output_text
                paths.append(response)
                with self.item_lock():
                    self.reasoning_tokens += response.usage.output_tokens_details.reasoning_tokens
                #print(f"\nRESPONSE:\n{response}\n")
                
                output = parse_verdict(output)
                if output is not None:
                    counts[output] += 1
                    #print(f"Output: {output}")
                    if counts[output] > floor(self.reasoning_path_num(state) / 2):
                        verdict = output
                        break
            else:
                verdict = max(counts, key=lambda k: (counts[k], k == 2))
            """
            # Generate k number of reasoning paths
            paths = []
            for i in range(state.context.settings.REASONING_PATH_NUM):
                response = self.prompt(
                    state=state,
                    sys_prompt=prompt.ALIGN_PROMPT,
                    input_prompt=prompt.ALIGN_CHECK_INPUT+nl_text,
                    file_id=file_id
                )
                output = path.output_text
                match = re.search(r'(0|1)', output.strip())
                if match:
                    output = int(match.group(1))
                
                paths.append(response)
                with self.item_lock():
                    self.reasoning_tokens += response.usage.output_tokens_details.reasoning_tokens

            """
            #print(paths)

            # Run majority checking on reasoning paths
            print(f"ID: {item_id} - {item.original_text}\nVerdict: {verdict}\n")

            # Save output text and reasoning traces
            output_text = ""
            reasoning = ""
            
            for path in paths:
                output_text = output_text + path.output_text + "\n"
                for i in path.output:
                    if i.type == "reasoning" and i.summary:
                        reasoning += str(i.summary[0]) + "\n"
                        with self.item_lock():
                            self.reasoning_traces += 1
            #print(self.reasoning_traces)
            #print(reasoning)
            #print(output_text)
            
            self.record_verdict(item, verdict)

            result = sc.StageResult(
                stage=self.name,
                output_text=output_text,
                reasoning=reasoning,
                final_verdict=verdict,
                retrieved_context=retrieved_context,
                retrieved_sources=retrieved_sources,
                knowledge_bases=knowledge_base_names,
                check_level=self.check_level,
            )
            #print(result)

            item.set_result(result)
            
            
    
        self.for_each_item(state, dictionary.items(), check_item, "Running Self-Consistency")

    def majority_check(self, state, paths):
        contradicts = 0
        entails = 0
        unknown = 0
        
        for path in paths:
            output = parse_verdict(path.output_text)
            if output is None:
                print("Invalid path")
                continue

            if output == 0:
                contradicts += 1
            elif output == 1:
                entails += 1
            elif output == 2:
                unknown += 1
        
        if entails > contradicts and entails > unknown:
            return 1
        if unknown >= entails and unknown >= contradicts:
            return 2

        return 0

    def align_score(self, state):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")
        
        entails = 0
        contradicts = 0
        unknown = 0
        
        for item_id, item in dictionary.items():
            try: 
                verdict = item.verdict
                if verdict == 1:
                    entails += 1
                elif verdict == 0:
                    contradicts += 1
                elif verdict == 2:
                    unknown += 1
            except Exception as e:
                print(f"An error occurred: {e}")
        
        total = entails + contradicts + unknown
        score = entails / total if total else 0
        print("========== ALIGNMENT SCORE ==========")
        print(f"Alignment Score: {round(score, 2)}\n")
        print(f"Total: {total}")
        print(f"# of Entails: {entails}")
        print(f"# of Contradicts: {contradicts}")
        print(f"# of Unknown: {unknown}")
        print("=====================================\n")
        self.score = round(score, 2)

    def execute(self, state):
        if self.rag_enabled(state):
            file_id = None
            knowledge_base_names = self.source_knowledge_bases(state)
        else:
            file_id = self.source_file(state)
            knowledge_base_names = None
        
        if state.context.settings.USAGE_STATS:
            sc_start = time.time()

        # Counted before the pass runs: should_check() reads `verdict`, which
        # self_consistency is about to overwrite.
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        judged = getattr(self, "last_judged", None)
        acted_on = (len(judged) if judged is not None
                    else sum(1 for i in dictionary.values() if self.should_check(i)))

        self.self_consistency(state, file_id=file_id, knowledge_base_names=knowledge_base_names)

        if state.context.settings.USAGE_STATS:
            sc_end = time.time()
            print(f"Self Consistency Time: {sc_end - sc_start}")

        self.align_score(state)
        record_history(state, self.input_attr, self.name,
                       f"{self.check_level} alignment check", acted_on)
        self.iteration += 1
        #print(state.properties)
        #print(state.svas)

@dataclass
class InconsistencyAnalysis(Stage):
    iteration: int = 0
    def __init__(self, input_attr):
        self.input_attr = input_attr
        self.update_name()

    def should_refine(self, item):
        """Which items this refiner acts on.

        The specification refiner takes what the SPEC pass contradicted. Items
        the RTL pass contradicted are excluded here and handled by
        RTLInconsistencyAnalysis, which retrieves the RTL alongside the spec:
        refining an RTL-derived verdict with spec-only evidence would discard
        the very context that produced it.
        """
        return item.verdict == 0 and getattr(item, "verdict_level", None) != "rtl"

    def inconsistency_purpose(self):
        return "inconsistency"

    def system_prompts(self):
        """(analysis prompt, refine prompt, analysis input prefix) for this level."""
        if self.input_attr == "sva":
            return (prompt.SVA_INCONSISTENCY_SYSTEM_PROMPT,
                    prompt.SVA_REFINE_SYSTEM_PROMPT,
                    prompt.INCONSISTENCY_CHECK_INPUT)
        return (prompt.PROPERTY_INCONSISTENCY_SYSTEM_PROMPT,
                prompt.PROPERTY_REFINE_SYSTEM_PROMPT,
                prompt.INCONSISTENCY_CHECK_INPUT)

    def feedback_query(self, item, nl_text, reasoning):
        """Text used to retrieve evidence for the feedback step."""
        return f"{nl_text}\n{reasoning}"

    # `// module=<name> guard=<cond>` carries the declaration context an
    # assertion was lifted from. Retrieval parses it to scope chunks to the
    # declaring module and to resolve port aliases, so an assertion that loses
    # it retrieves worse on every later pass. The refine prompt asks for the
    # assertion alone and the model duly drops the trailing comment, so it is
    # re-attached here rather than relied upon to survive regeneration.
    _ANNOTATION = re.compile(r"\s*//\s*module=.*$")

    def preserve_annotation(self, item, refined_text):
        refined = (refined_text or "").strip()
        if not refined:
            return refined_text
        source = getattr(item, "text", "") or getattr(item, "original_text", "") or ""
        annotation = self._ANNOTATION.search(source)
        if not annotation or self._ANNOTATION.search(refined):
            return refined
        return refined + "  " + annotation.group().strip()

    def update_name(self):
        if self.input_attr == "sva":
            self.name = "SVA_Inconsistency_Analysis_" + str(self.iteration)
        else:
            self.name = "Property_Inconsistency_Analysis_" + str(self.iteration)
            
    def save_results(self, state):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")

        filepath = self.results_dir/f"results_{self.iteration}.txt"
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"Iteration: {self.iteration}\n\n")

        for item_id, item in dictionary.items():
            if not self.should_refine(item):
                continue
            result = item.get_result()
            retrieved = f"\nRETRIEVED CONTEXT:\n{result.retrieved_context}\n" if result and result.retrieved_context else ""
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(f"ID {item.id} - Original:\n{item.original_text}\nREFINED:\n{item.text}\n{retrieved}\nFEEDBACK:\n{result.feedback}\n")
        
    def generate_feedback(self, state):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")

        if self.rag_enabled(state):
            spec_file = False
            knowledge_base_names = self.default_kb_names(state, purpose=self.inconsistency_purpose())
            print(f"\n[INFO]: Running Inconsistency Analysis with RAG knowledge bases: {knowledge_base_names}")
        else:
            spec_file = state.context.files["spec_file"]
            knowledge_base_names = None

        def analyse(item_id, item):
            item_file = spec_file
            if not self.should_refine(item):
                return

            stage_results = getattr(item, "results_by_stage")
            last_stage = next(reversed(stage_results.values()))
            reasoning = last_stage.reasoning

            system_prompt, _refine_prompt, check_input = self.system_prompts()
            if self.input_attr == "sva":
                nl_text = getattr(item, "nl_summary")
                sva_text = getattr(item, "text")
                input_prompt = f"{check_input}\nREASONING TRACES: {reasoning}\nNL PROPERTY: {nl_text}\nSVA: {sva_text}"
            else:
                nl_text = getattr(item, "text")
                input_prompt = f"{check_input}\nREASONING TRACES: {reasoning}\nNL PROPERTY: {nl_text}"

            retrieved_context = None
            retrieved_sources = None
            if self.rag_enabled(state):
                query = self.feedback_query(item, nl_text, reasoning)
                retrieved_context, retrieved_sources = self.retrieve_context(
                    state=state,
                    query=query,
                    knowledge_base_names=knowledge_base_names,
                )
                fallback_file_ids = self.fallback_file_ids_for_knowledge_bases(
                    state=state,
                    knowledge_base_names=knowledge_base_names,
                )
                if fallback_file_ids:
                    item_file = fallback_file_ids
                    retrieved_sources = (retrieved_sources or []) + [{
                        "fallback": "direct_file_attachment",
                        "file_ids": fallback_file_ids,
                    }]
                else:
                    input_prompt = self.with_retrieved_context(
                        state=state,
                        input_prompt=input_prompt,
                        retrieved_context=retrieved_context,
                    )

            response = self.prompt(
                state=state,
                sys_prompt=system_prompt,
                input_prompt=input_prompt,
                file_id=item_file,
                reasoning=True,
            )

            result = sc.StageResult(
                stage=self.name,
                feedback=response.output_text,
                retrieved_context=retrieved_context,
                retrieved_sources=retrieved_sources,
                knowledge_bases=knowledge_base_names,
            )
            #print(response.output_text)

            item.set_result(result)
            
        self.for_each_item(state, dictionary.items(), analyse, "Running Inconsistency Analysis")

    def refine(self, state):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")

        if self.rag_enabled(state):
            spec_file = False
            knowledge_base_names = self.default_kb_names(state, purpose=self.inconsistency_purpose())
        else:
            spec_file = state.context.files["spec_file"]
            knowledge_base_names = None

        def refine_item(item_id, item):
            item_file = spec_file
            if not self.should_refine(item):
                return

            stage_results = getattr(item, "results_by_stage")
            current_stage = next(reversed(stage_results.values()))
            feedback = current_stage.feedback

            _analysis_prompt, system_prompt, check_input = self.system_prompts()
            if self.input_attr == "sva":
                nl_text = getattr(item, "nl_summary")
                sva_text = getattr(item, "text")
                input_prompt = f"{check_input}\nFEEDBACK: {feedback}\nNL PROPERTY: {nl_text}\nSVA: {sva_text}"
            else:
                nl_text = getattr(item, "text")
                input_prompt = f"{check_input}\nFEEDBACK: {feedback}\nNL PROPERTY: {nl_text}"

            retrieved_context = getattr(current_stage, "retrieved_context", None)
            retrieved_sources = getattr(current_stage, "retrieved_sources", None)
            if self.rag_enabled(state):
                if not retrieved_context:
                    query = self.feedback_query(item, nl_text, feedback)
                    retrieved_context, retrieved_sources = self.retrieve_context(
                        state=state,
                        query=query,
                        knowledge_base_names=knowledge_base_names,
                    )
                fallback_file_ids = self.fallback_file_ids_for_knowledge_bases(
                    state=state,
                    knowledge_base_names=knowledge_base_names,
                )
                if fallback_file_ids:
                    item_file = fallback_file_ids
                    retrieved_sources = (retrieved_sources or []) + [{
                        "fallback": "direct_file_attachment",
                        "file_ids": fallback_file_ids,
                    }]
                else:
                    input_prompt = self.with_retrieved_context(
                        state=state,
                        input_prompt=input_prompt,
                        retrieved_context=retrieved_context,
                    )
                current_stage.retrieved_context = retrieved_context
                current_stage.retrieved_sources = retrieved_sources
                current_stage.knowledge_bases = knowledge_base_names

            response = self.prompt(
                state=state,
                sys_prompt=system_prompt,
                input_prompt=input_prompt,
                file_id=item_file,
                reasoning=False,
            )
            

            refined_text = self.preserve_annotation(item, response.output_text)
            current_stage.output_text = refined_text
            item.text = refined_text
            print(refined_text)

        self.for_each_item(state, dictionary.items(), refine_item, "Refining Inconsistencies")

    def execute(self, state):
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        acted_on = sum(1 for i in dictionary.values() if self.should_refine(i))
        self.generate_feedback(state)
        self.refine(state)
        # Refinement rewrites text; it does not re-judge. The distribution in
        # this row is therefore carried over from the pass before it, and the
        # next alignment row is where the rewrites show up.
        record_history(state, self.input_attr, self.name,
                       f"{self.check_level} refinement", acted_on,
                       note="rewrote assertions; verdicts unchanged until the next check")
        self.iteration += 1

@dataclass
class EvidenceExtraction(Stage):
    """Justify accepted assertions, and -- optionally -- document unresolved ones.

    By default this runs on ENTAILS(1) only: the stage exists to record why an
    accepted assertion is supported. EVIDENCE_VERDICTS widens it to
    CONTRADICTS(0) and/or UNKNOWN(2), which inverts the question for those
    items, so they are prompted with EVIDENCE_GAP_SYSTEM_PROMPT instead.

    The assertion bank stays ENTAILS-only regardless. It is indexed as the
    property_bank knowledge base and retrieved from during
    PROPERTY_BANK_ALIGNMENT, so an unresolved assertion written there would
    come back as though it had been accepted.
    """

    # Verdicts the extraction prompt is valid for. Everything else gets the
    # gap prompt; see EVIDENCE_VERDICTS in config/settings.py.
    _JUSTIFY = (1,)

    def __init__(self, input_attr):
        self.input_attr = input_attr
        if input_attr == "sva":
            self.name = "SVA_Evidence_Extraction"
        else:
            self.name = "Property_Evidence_Extraction"

    def verdicts(self, state):
        """Verdicts to extract for. Normalised: a bare int is accepted too."""
        configured = getattr(state.context.settings, "EVIDENCE_VERDICTS", (1,))
        if isinstance(configured, int):
            return (configured,)
        return tuple(configured) if configured else (1,)

    def save_results(self, state):
        print(self.input_attr)
        if self.input_attr == "sva":
            bank_path = self.results_dir/"sva_bank.txt"
            evidence_path = self.results_dir/"sva_evidence.txt"
            dictionary = getattr(state, "svas")
            print("Choosing SVAs\n")
        else:
            bank_path = self.results_dir/"property_bank.txt"
            evidence_path = self.results_dir/"property_evidence.txt"
            dictionary = getattr(state, "properties")
            print("Choosing Props\n")
        
        wanted = self.verdicts(state)
        for item_id, item in dictionary.items():
            if item.verdict not in wanted:
                continue

            result = item.get_result()
            # Only this stage's own output is evidence. Without this an item
            # whose extraction was skipped or errored would have the previous
            # stage's alignment-check text written out under "EVIDENCE:".
            if result is None or getattr(result, "stage", None) != self.name:
                continue

            if item.refined is not None:
                write = item.refined
            else:
                write = item.text

            # The bank is a retrieval corpus of accepted assertions, so it is
            # never widened by EVIDENCE_VERDICTS. See the class docstring.
            if item.verdict == 1:
                with open(bank_path, "a", encoding="utf-8") as f:
                    f.write(f"{write}\n")

            with open(evidence_path, "a", encoding="utf-8") as f:
                retrieved = f"RETRIEVED CONTEXT:\n{result.retrieved_context}\n\n" if result.retrieved_context else ""
                label = "EVIDENCE" if item.verdict in self._JUSTIFY else "EVIDENCE GAP"
                # LABELS is defined at module level below; resolved at call time.
                verdict_line = f"VERDICT: {LABELS.get(item.verdict, item.verdict)}\n"
                f.write(f"ID {item.id} - {write}\n{verdict_line}{retrieved}{label}:\n{result.output_text}\n\n")

    def execute(self, state):
        if self.input_attr == "sva":
            dictionary = getattr(state, "svas")
        else:
            dictionary = getattr(state, "properties")

        if self.rag_enabled(state):
            spec_file = False
            knowledge_base_names = self.default_kb_names(state, purpose="evidence")
            print(f"\n[INFO]: Running Evidence Extraction with RAG knowledge bases: {knowledge_base_names}")
        else:
            spec_file = state.context.files["spec_file"]
            knowledge_base_names = None

        wanted = self.verdicts(state)
        if wanted != self._JUSTIFY:
            print(f"[INFO]: Evidence extraction verdicts = {wanted}; non-ENTAILS "
                  "items use the gap prompt and are excluded from the bank")

        def extract(item_id, item):
            item_file = spec_file
            if item.verdict not in wanted:
                return

            stage_results = getattr(item, "results_by_stage")
            last_stage = next(reversed(stage_results.values()))
            reasoning = last_stage.reasoning

            # An accepted assertion is justified; anything else is documented.
            # The extraction prompt assumes its input is semantically
            # consistent and asks for quotes supporting it, which is the wrong
            # question -- and an invitation to invent one -- for an item the
            # checker could not confirm.
            justify = item.verdict in self._JUSTIFY
            system_prompt = (prompt.EVIDENCE_EXTRACTION_SYSTEM_PROMPT if justify
                             else prompt.EVIDENCE_GAP_SYSTEM_PROMPT)
            # The gap prompt is told the verdict it is explaining; the
            # extraction prompt is not, so ENTAILS input is byte-identical to
            # what it was before this setting existed.
            verdict_line = "" if justify else (
                f"\nRECORDED VERDICT: {LABELS.get(item.verdict, item.verdict)}")

            if self.input_attr == "sva":
                nl_text = getattr(item, "nl_summary")
                sva_text= getattr(item, "text")
                input_prompt = f"{prompt.EVIDENCE_EXTRACTION_INPUT}{verdict_line}\nREASONING TRACES: {reasoning}\nNL PROPERTY: {nl_text}\nSVA: {sva_text}"

            else:
                nl_text = getattr(item, "text")
                input_prompt = f"{prompt.EVIDENCE_EXTRACTION_INPUT}{verdict_line}\nREASONING TRACES: {reasoning}\nNL PROPERTY: {nl_text}"

            retrieved_context = None
            retrieved_sources = None
            if self.rag_enabled(state):
                retrieved_context, retrieved_sources = self.retrieve_context(
                    state=state,
                    # Prose matches the summary; code matches the assertion's
                    # own identifiers. A gap analysis is usually run against
                    # the RTL (see RAG_EVIDENCE_KB_NAMES), where a paraphrased
                    # query retrieves poorly, so name both. ENTAILS keeps the
                    # summary-only query it has always used.
                    query=(nl_text if justify or self.input_attr != "sva"
                           else f"{getattr(item, 'text', '') or ''}\n{nl_text}"),
                    knowledge_base_names=knowledge_base_names,
                )
                fallback_file_ids = self.fallback_file_ids_for_knowledge_bases(
                    state=state,
                    knowledge_base_names=knowledge_base_names,
                )
                if fallback_file_ids:
                    item_file = fallback_file_ids
                    retrieved_sources = (retrieved_sources or []) + [{
                        "fallback": "direct_file_attachment",
                        "file_ids": fallback_file_ids,
                    }]
                else:
                    input_prompt = self.with_retrieved_context(
                        state=state,
                        input_prompt=input_prompt,
                        retrieved_context=retrieved_context,
                    )

            response = self.prompt(
                state=state,
                sys_prompt=system_prompt,
                input_prompt=input_prompt,
                file_id=item_file,
                reasoning=False,
            )

            result = sc.StageResult(
                stage=self.name,
                output_text=response.output_text,
                retrieved_context=retrieved_context,
                retrieved_sources=retrieved_sources,
                knowledge_bases=knowledge_base_names,
            )
            #print(response.output_text)
            print(response.usage)

            item.set_result(result)

        self.for_each_item(state, dictionary.items(), extract, "Running Evidence Extraction")


@dataclass
class RTLAlignmentChecking(AlignmentChecking):
    """Second pass of hierarchical checking.

    The specification pass classifies every item as ENTAILS(1), CONTRADICTS(0)
    or UNKNOWN(2). An UNKNOWN means the spec is silent, ambiguous or incomplete
    for that behaviour, which usually points at an implementation detail. This
    stage re-checks only those UNKNOWNs against the RTL, which is the
    authoritative description of what the design actually does.

    Items the spec already resolved are never revisited, so the spec-only
    baseline stays intact. `item.spec_verdict` keeps the pre-RTL verdict and
    `item.verdict_level` records which level decided the current one.
    """

    check_level = "rtl"

    # Defined explicitly: @dataclass would otherwise generate an __init__ that
    # shadows AlignmentChecking's and skips update_name().
    def __init__(self, input_attr):
        self.input_attr = input_attr
        # True while re-judging refined items, so the pass does not also drag
        # along every item it already failed to resolve. Set in execute().
        self._recheck_only = False
        self.update_name()

    def update_name(self):
        if self.input_attr == "sva":
            self.name = "SVA_RTL_Alignment_Checking_" + str(self.iteration)
        else:
            self.name = "Property_RTL_Alignment_Checking_" + str(self.iteration)

    def should_check(self, item):
        """First pass: the spec-pass UNKNOWNs. Re-check passes: only what the
        refiner rewrote.

        A refined item carries a verdict of 0, so without `awaiting_rtl_recheck`
        the re-check would skip every item it just fixed. The `_recheck_only`
        guard is the other half: the items this pass left at UNKNOWN still match
        `verdict == 2`, and re-judging them each iteration would burn calls on
        text and evidence that have not changed, where the only thing that could
        move the verdict is model noise.
        """
        # An assertion naming signals the design does not have cannot be judged
        # against the RTL, whatever else is true of it. SignalValidation decides
        # this deterministically over the whole corpus; skipping here keeps the
        # spend off items whose only possible outcome is UNKNOWN.
        if getattr(item, "wellformed", None) is False:
            return False
        queued = getattr(item, "awaiting_rtl_recheck", False)
        if self._recheck_only:
            return queued
        return queued or item.verdict == 2

    def top_k(self, state):
        settings = state.context.settings
        return getattr(settings, "RTL_TOP_K", None) or settings.RAG_TOP_K

    def reasoning_path_num(self, state):
        settings = state.context.settings
        return getattr(settings, "RTL_REASONING_PATH_NUM", None) or settings.REASONING_PATH_NUM

    def property_text(self, state, item, nl_text):
        """State the SVA itself. The RTL check is code against code."""
        return getattr(item, "text", "") or nl_text

    def retrieval_query(self, state, item, nl_text):
        """RTL is code, so search it with the assertion's own identifiers.

        The NL summary paraphrases `sram_incr_wr_ptr` into English, which a
        lexical index cannot match back to the RTL. The SVA cites the exact
        identifier. Mode is set by RTL_QUERY_MODE.
        """
        mode = getattr(state.context.settings, "RTL_QUERY_MODE", "sva")
        sva_text = getattr(item, "text", "") or ""

        if mode == "summary":
            return nl_text
        if mode == "both":
            return sva_text + "\n" + nl_text
        return sva_text or nl_text

    def system_prompt(self):
        return prompt.RTL_ALIGN_PROMPT

    def input_prefix(self):
        return prompt.RTL_ALIGN_CHECK_INPUT

    def source_knowledge_bases(self, state):
        kb_names = self.default_kb_names(state, purpose="rtl")
        print(f"\n[INFO]: Running RTL Alignment Checking with RAG knowledge bases: {kb_names}")
        return kb_names

    def pending(self, state):
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        return [item for item in dictionary.values() if self.should_check(item)]

    def available(self, state):
        """Whether this pass can run: RTL knowledge base present and RAG on."""
        settings = state.context.settings

        if not self.rag_enabled(state):
            print(
                "[WARNING]: RTL checking needs RAG_ENABLED=True so the RTL can be retrieved "
                "per item; skipping the RTL pass."
            )
            return False

        kb_names = self.default_kb_names(state, purpose="rtl")
        missing = [n for n in kb_names if n not in state.context.knowledge_bases]
        if missing:
            print(
                f"[WARNING]: RTL knowledge base(s) {missing} not found; skipping the RTL pass. "
                f"Add RTL sources under designs/{state.context.design_name}/rtl or set RTL_PATHS."
            )
            return False

        return True

    def execute(self, state):
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        # Anything queued means the refiner ran, so this is a re-check.
        self._recheck_only = any(
            getattr(i, "awaiting_rtl_recheck", False) for i in dictionary.values())

        pending = self.pending(state)
        # What this pass actually judged, for reporting and for tests: the
        # selection depends on _recheck_only, which is only known here.
        self.last_judged = sorted(i.id for i in pending)

        if not pending:
            print("[INFO]: No UNKNOWN items left for the RTL pass; nothing to check")
            self.align_score(state)
            return

        if not self.available(state):
            return

        requeued = [i for i in pending if getattr(i, "awaiting_rtl_recheck", False)]
        if requeued:
            print(f"\n[INFO]: re-checking {len(requeued)} refined item(s) against the RTL")
        escalated = len(pending) - len(requeued)
        if escalated:
            print(f"\n[INFO]: {escalated} UNKNOWN item(s) escalated from the specification to the RTL")

        super().execute(state)

        # Clear the queue: these have now been re-judged, and leaving the flag
        # set would make every later pass re-check them forever.
        for item in pending:
            item.awaiting_rtl_recheck = False

    def align_score(self, state):
        """Report the spec baseline and the RTL delta separately."""
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")

        spec = {0: 0, 1: 0, 2: 0}
        rtl = {0: 0, 1: 0, 2: 0}

        for item in dictionary.values():
            spec_verdict = item.spec_verdict if item.spec_verdict is not None else item.verdict
            if spec_verdict in spec:
                spec[spec_verdict] += 1
            if item.verdict_level == "rtl" and item.verdict in rtl:
                rtl[item.verdict] += 1

        total = sum(spec.values())
        checked = sum(rtl.values())
        resolved = rtl[0] + rtl[1]

        spec_score = spec[1] / total if total else 0
        combined_entails = spec[1] + rtl[1]
        combined_score = combined_entails / total if total else 0

        print("========== HIERARCHICAL ALIGNMENT SCORE ==========")
        print(f"Total items: {total}\n")
        print("-- Pass 1: specification --")
        print(f"Alignment Score: {round(spec_score, 2)}")
        print(f"# of Entails: {spec[1]}")
        print(f"# of Contradicts: {spec[0]}")
        print(f"# of Unknown: {spec[2]}\n")
        print("-- Pass 2: RTL (spec-UNKNOWN items only) --")
        print(f"Checked against RTL: {checked}")
        print(f"Resolved by RTL: {resolved}")
        print(f"  -> Entails: {rtl[1]}")
        print(f"  -> Contradicts: {rtl[0]}   (spec-silent but RTL-contradicting)")
        print(f"Still Unknown: {rtl[2]}\n")
        print("-- Combined --")
        print(f"Alignment Score: {round(combined_score, 2)}  ({combined_entails}/{total} entails)")
        print(f"Remaining Unknown: {spec[2] - resolved}")
        print("==================================================\n")

        self.spec_score = round(spec_score, 2)
        self.rtl_resolved = resolved
        self.rtl_counts = dict(rtl)
        self.score = round(combined_score, 2)

    def save_results(self, state):
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        label = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN"}

        filepath = self.results_dir / f"rtl_results_{self.iteration}.txt"
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(
                f"Iteration: {self.iteration}\n"
                f"SPEC SCORE: {getattr(self, 'spec_score', 'n/a')}\n"
                f"COMBINED SCORE: {self.score}\n"
                f"RESOLVED BY RTL: {getattr(self, 'rtl_resolved', 0)}\n"
                f"Total Reasoning Paths: {self.reasoning_traces}\n"
                f"Total Reasoning Tokens: {self.reasoning_tokens}\n\n"
            )

            # Only items this pass actually looked at.
            for item in dictionary.values():
                if item.verdict_level != "rtl":
                    continue
                result = item.results_by_stage.get(self.name)
                reasoning = f"\nREASONING:\n{result.reasoning}" if result else ""
                retrieved = (
                    f"\nRETRIEVED RTL CONTEXT:\n{result.retrieved_context}\n"
                    if result and result.retrieved_context else ""
                )
                f.write(
                    f"ID {item.id} - {item.original_text}\n"
                    f"SPEC VERDICT: {label.get(item.spec_verdict, item.spec_verdict)}"
                    f"{reasoning}{retrieved}"
                    f"RTL VERDICT: {label.get(item.verdict, item.verdict)}\n\n"
                )

        Stage.save_results(self, state)


@dataclass
class SignalValidation(Stage):
    """Deterministic well-formedness check, run before the RTL pass.

    Neither alignment checking nor refinement: it makes no semantic judgement
    and calls no model. It answers one question the RTL pass structurally
    cannot -- does this assertion name signals the design actually has -- and
    records the answer beside the verdict rather than inside it.

    The RTL pass sees a retrieved subset of the design, so a name it cannot
    find is evidence about retrieval, not about the design; prompt.py's SIGNAL
    COVERAGE GATE therefore forces UNKNOWN and forbids the model from treating
    a near-miss as a typo. Checking the whole corpus here is what makes absence
    conclusive, and it keeps that judgement out of the model entirely.

    Four outcomes, written to `item.signal_status`:

      ok         every name found in the RTL as written
      repaired   names matched only case-insensitively; the text is rewritten
                 to the RTL's spelling and the original kept in
                 `text_before_repair`. Repair is deterministic and reversible,
                 and has to happen here: the coverage gate does a literal
                 lookup, so leaving a spec-cased name in place would trip it.
      spec_only  names the specification uses but this RTL does not -- spec
                 drift, or a configuration that was not built
      invented    names in neither source, i.e. a generator defect

    `verdict` is never touched. Malformedness is orthogonal: an item can be
    malformed against the RTL and still hold a legitimate spec verdict, and
    overloading `verdict` would break every call site that assumes 0/1/2.
    """

    check_level = "signal"

    def __init__(self, input_attr):
        self.input_attr = input_attr
        self.manifest = None
        self.spec_names = frozenset()
        self.update_name()

    def update_name(self):
        prefix = "SVA" if self.input_attr == "sva" else "Property"
        self.name = f"{prefix}_Signal_Validation"

    def should_check(self, item):
        """Everything the RTL pass would take: the spec-pass UNKNOWNs.

        Items the spec resolved never reach the RTL, so validating them would
        report defects that cost nothing and change no verdict.
        """
        return item.verdict == 2

    def classify(self, names):
        """(status, unresolved names, {written: declared}) for one item."""
        manifest = self.manifest
        unresolved, repairs = [], {}
        for name in sorted(names):
            if name in manifest["names"]:
                continue
            spellings = manifest["by_lower"].get(name.lower())
            if spellings:
                # Ambiguous only if the RTL itself spells it several ways;
                # pick deterministically so a rerun repairs identically.
                repairs[name] = sorted(spellings)[0]
            else:
                unresolved.append(name)

        if unresolved:
            in_spec = [n for n in unresolved if n.lower() in self.spec_names]
            return ("spec_only" if in_spec else "invented"), unresolved, repairs
        return ("repaired" if repairs else "ok"), [], repairs

    def execute(self, state):
        context = state.context
        files = []
        try:
            # Recursive, like the RTL index: openMSP430's peripherals are in
            # rtl/periph, and a flat listing flagged their signals as invented.
            files = [f for f in context.expand_paths(context.rtl_paths(), recursive=True)
                     if Path(f).suffix.lower() in providers.CODE_SUFFIXES]
        except FileNotFoundError:
            pass
        if not files:
            print("[WARNING]: No RTL found; skipping signal validation.")
            return

        self.manifest = providers.signal_manifest(files)
        self.spec_names = self._spec_vocabulary(context)
        print(f"[INFO]: Signal manifest: {len(self.manifest['names'])} name(s) "
              f"across {len(self.manifest['modules'])} module(s)")

        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        counts = {"ok": 0, "repaired": 0, "spec_only": 0, "invented": 0}

        for item_id, item in dictionary.items():
            if not self.should_check(item):
                continue
            text = item.refined or item.text
            names = providers.assertion_identifiers(text)
            if not names:
                continue
            status, unresolved, repairs = self.classify(names)

            if repairs:
                item.text_before_repair = text
                for written, declared in repairs.items():
                    text = re.sub(rf"\b{re.escape(written)}\b", declared, text)
                if item.refined:
                    item.refined = text
                else:
                    item.text = text

            item.signal_status = status
            item.unknown_signals = unresolved
            item.repaired_signals = repairs
            item.wellformed = status in ("ok", "repaired")
            counts[status] += 1

            item.set_result(sc.StageResult(
                stage=self.name,
                output_text=text,
                final_verdict=item.verdict,
                check_level=self.check_level,
                signal_status=status,
                unknown_signals=unresolved,
                repaired_signals=repairs,
            ))

        self.counts = counts
        total = sum(counts.values())
        print(f"\n-- Signal validation ({total} item(s) bound for the RTL pass) --")
        print(f"Well-formed: {counts['ok'] + counts['repaired']} "
              f"(repaired {counts['repaired']})")
        print(f"Malformed:   {counts['invented'] + counts['spec_only']} "
              f"(invented {counts['invented']}, spec-only {counts['spec_only']})")
        print("=" * 50)
        record_history(
            state, self.input_attr, self.name, "signal validation", total,
            repaired=counts["repaired"], invented=counts["invented"],
            spec_only=counts["spec_only"],
            note=(f"{counts['repaired']} repaired, "
                  f"{counts['invented'] + counts['spec_only']} malformed and "
                  f"withheld from the RTL pass"),
        )
        self._write_report(state, dictionary)

    def _spec_vocabulary(self, context):
        """Case-folded words the specification uses.

        Only to tell a generator defect from spec-versus-RTL drift; it never
        decides whether a signal exists. The spec is prose, and spec spellings
        are the cause of the case mismatches, not the authority on them.
        """
        spec_dir = Path(context.base_dir) / "spec"
        if not spec_dir.is_dir():
            return frozenset()
        words = set()
        for path in sorted(spec_dir.iterdir()):
            if not path.is_file():
                continue
            try:
                text = providers.extract_text(path)
            except Exception as exc:
                print(f"[WARNING]: Could not read {path.name} for spec vocabulary: {exc}")
                continue
            words |= {w.lower() for w in providers._IDENTIFIER_RE.findall(text)}
        return frozenset(words)

    def _write_report(self, state, dictionary):
        path = state.context.run_dir / "signal_validation.txt"
        malformed = [i for i in dictionary.values()
                     if i.wellformed is False]
        repaired = [i for i in dictionary.values()
                    if i.signal_status == "repaired"]
        with open(path, "w", encoding="utf-8") as f:
            f.write("Signal validation: assertions checked against the whole RTL\n")
            f.write("symbol table before the RTL pass. Malformed items name signals\n")
            f.write("the design does not have, so the RTL cannot judge them; they are\n")
            f.write("reported rather than refined, and their spec verdict is untouched.\n\n")
            f.write(f"Repaired (case matched the RTL): {len(repaired)}\n")
            for item in repaired:
                fixes = ", ".join(f"{k} -> {v}" for k, v in item.repaired_signals.items())
                f.write(f"  ID {item.id}: {fixes}\n")
            f.write(f"\nMalformed: {len(malformed)}\n")
            for item in malformed:
                f.write(f"  ID {item.id} [{item.signal_status}] "
                        f"missing: {', '.join(item.unknown_signals)}\n"
                        f"    {item.original_text}\n")
        print(f"[INFO]: Signal validation report -> {path}")


@dataclass
class RTLInconsistencyAnalysis(InconsistencyAnalysis):
    """Refinement for assertions the RTL pass contradicted.

    The specification refiner (InconsistencyAnalysis) handles what the SPEC pass
    contradicted, using the spec alone. This handles what the RTL pass
    contradicted, and retrieves the specification AND the RTL together: the item
    reached the RTL pass precisely because the spec could not resolve it, so
    refining it spec-only would discard the evidence that produced the verdict,
    while dropping the spec would let the assertion drift toward whatever the
    implementation happens to do.

    RTL-pass UNKNOWNs are deliberately NOT refined. An UNKNOWN there means the
    deciding logic was not in the retrieved RTL, so there is no evidence for a
    refiner to act on and rewriting the assertion would be invention. Those
    items are written to rtl_manual_review.txt for a human to look at.
    """

    def __init__(self, input_attr):
        self.input_attr = input_attr
        self.update_name()

    def update_name(self):
        if self.input_attr == "sva":
            self.name = "SVA_RTL_Inconsistency_Analysis_" + str(self.iteration)
        else:
            self.name = "Property_RTL_Inconsistency_Analysis_" + str(self.iteration)

    # Labels this stage's history row. Nothing else reads check_level on a
    # refiner -- only the alignment stages use it for verdict provenance.
    check_level = "rtl"

    def should_refine(self, item):
        """Only what the RTL pass itself contradicted.

        `verdict_level` distinguishes this from a spec-level CONTRADICTS, which
        the specification refiner already handled with spec-only evidence.
        """
        return item.verdict == 0 and getattr(item, "verdict_level", None) == "rtl"

    def inconsistency_purpose(self):
        return "rtl_inconsistency"

    def system_prompts(self):
        if self.input_attr == "sva":
            return (prompt.SVA_RTL_INCONSISTENCY_SYSTEM_PROMPT,
                    prompt.SVA_REFINE_SYSTEM_PROMPT,
                    prompt.RTL_INCONSISTENCY_CHECK_INPUT)
        return (prompt.PROPERTY_INCONSISTENCY_SYSTEM_PROMPT,
                prompt.PROPERTY_REFINE_SYSTEM_PROMPT,
                prompt.RTL_INCONSISTENCY_CHECK_INPUT)

    def feedback_query(self, item, nl_text, reasoning):
        """Search both knowledge bases with the assertion's own identifiers.

        The spec refiner queries with the NL summary, which is right for prose.
        Here the RTL is half the corpus, and the summary paraphrases
        `sram_incr_wr_ptr` into English that a lexical index cannot match back to
        the code. Leading with the SVA keeps the identifiers verbatim; the
        summary and reasoning still follow, for the prose half.
        """
        sva_text = getattr(item, "text", "") or ""
        return "\n".join(p for p in (sva_text, nl_text, reasoning) if p)

    def top_k(self, state):
        """Two corpora share this budget, so use the larger RTL setting."""
        settings = state.context.settings
        return getattr(settings, "RTL_TOP_K", None) or settings.RAG_TOP_K

    def pending(self, state):
        dictionary = getattr(state, "svas" if self.input_attr == "sva" else "properties")
        return [item for item in dictionary.values() if self.should_refine(item)]

    def execute(self, state):
        pending = self.pending(state)
        if not pending:
            print("[INFO]: No RTL-contradicted items to refine")
            self.iteration += 1
            return

        print(f"\n[INFO]: refining {len(pending)} item(s) contradicted by the RTL")
        super().execute(state)

        # Queue them for re-checking: the RTL pass takes spec-UNKNOWNs only, and
        # these now carry a verdict, so they need the flag to be picked up again.
        for item in pending:
            item.awaiting_rtl_recheck = True
            item.rtl_refine_rounds += 1


LABELS = {0: "CONTRADICTS", 1: "ENTAILS", 2: "UNKNOWN", None: "NOT CHECKED"}


def record_history(state, input_attr, stage, action, acted_on, **extra):
    """Append one step to the run's ordered history.

    Called by every stage that changes verdicts or assertion text. `acted_on` is
    how many items the step touched; the distribution recorded alongside it is
    over ALL items, so successive rows are directly comparable even though each
    step only touches a subset.
    """
    history = getattr(state, "history", None)
    if history is None:
        history = []
        setattr(state, "history", history)

    items = list(getattr(state, "svas" if input_attr == "sva" else "properties").values())
    counts = {"ENTAILS": 0, "CONTRADICTS": 0, "UNKNOWN": 0, "NOT CHECKED": 0}
    for i in items:
        counts[LABELS[i.verdict if i.verdict in (0, 1, 2) else None]] += 1
    total = len(items) or 1

    history.append({
        "step": len(history) + 1,
        "stage": stage,
        "action": action,
        "acted_on": acted_on,
        "entails": counts["ENTAILS"],
        "contradicts": counts["CONTRADICTS"],
        "unknown": counts["UNKNOWN"],
        "not_checked": counts["NOT CHECKED"],
        "score": round(counts["ENTAILS"] / total, 4),
        **extra,
    })


def write_iteration_summary(state, input_attr="sva"):
    """Write the ordered per-iteration log to iteration_summary.txt.

    One row per stage execution, in the order it ran, with the verdict
    distribution after it. Reading down the `score` column shows what each
    iteration actually bought.
    """
    history = getattr(state, "history", None)
    if not history:
        return None

    width = max(len(h["stage"]) for h in history)
    lines = ["Per-iteration summary", ""]
    lines.append("One row per stage execution, in order. Counts are over all items;")
    lines.append("'acted on' is how many that step touched.\n")
    header = (f"{'#':>2}  {'stage':{width}}  {'action':22}{'acted on':>9}"
              f"{'ENT':>7}{'CON':>7}{'UNK':>7}{'score':>8}")
    lines.append(header)
    lines.append("-" * len(header))
    prev = None
    for h in history:
        delta = "" if prev is None else f"  ({h['score'] - prev:+.4f})"
        lines.append(f"{h['step']:>2}  {h['stage']:{width}}  {h['action']:22}"
                     f"{h['acted_on']:>9}{h['entails']:>7}{h['contradicts']:>7}"
                     f"{h['unknown']:>7}{h['score']:>8.4f}{delta}")
        prev = h["score"]
    lines.append("-" * len(header))

    first, last = history[0], history[-1]
    lines.append(f"\nScore after the first pass: {first['score']:.4f}")
    lines.append(f"Score at the end:           {last['score']:.4f}")
    lines.append(f"Net change:                 {last['score'] - first['score']:+.4f}")

    for h in history:
        if h["action"] != "signal validation":
            continue
        checked = h["acted_on"]
        malformed = h.get("invented", 0) + h.get("spec_only", 0)
        wellformed = checked - malformed
        lines.append(f"\nSignal validation (step {h['step']}), over the "
                     f"{checked} item(s) bound for the RTL pass:")
        lines.append(f"  well-formed, checked against the RTL : {wellformed}")
        lines.append(f"    of which case-repaired             : {h.get('repaired', 0)}")
        lines.append(f"  malformed, withheld from the RTL pass: {malformed}")
        lines.append(f"    invented  (in neither RTL nor spec): {h.get('invented', 0)}")
        lines.append(f"    spec-only (in the spec, not the RTL): {h.get('spec_only', 0)}")

    refine_rows = [h for h in history if h["action"].endswith("refinement")]
    if refine_rows:
        lines.append("\nRefinement per round:")
        for h in refine_rows:
            lines.append(f"  step {h['step']:>2}  {h['stage']:{width}}  "
                         f"rewrote {h['acted_on']} assertion(s)")
        lines.append(f"  total rewrites: {sum(h['acted_on'] for h in refine_rows)}")

    extras = [h for h in history if h.get("note")]
    if extras:
        lines.append("\nNotes:")
        for h in extras:
            lines.append(f"  step {h['step']}: {h['note']}")

    text = "\n".join(lines) + "\n"
    path = state.context.run_dir / "iteration_summary.txt"
    path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"[INFO]: Iteration summary -> {path}")
    return history


def write_baseline_comparison(state, input_attr="sva"):
    """Baseline versus final: the assertions as generated, and as they ended up.

    Baseline is the FIRST specification pass -- every assertion as the generator
    emitted it, before any refinement. Final is the verdict after the spec loop,
    the RTL pass and however many RTL refinement rounds ran. The two are what a
    before/after comparison of the method needs, and neither survives in
    `verdict` or `spec_verdict`, both of which are overwritten in place.
    """
    dictionary = getattr(state, "svas" if input_attr == "sva" else "properties")
    items = list(dictionary.values())
    total = len(items)
    if not total:
        return None

    def tally(get):
        counts = {0: 0, 1: 0, 2: 0, None: 0}
        for i in items:
            counts[get(i) if get(i) in (0, 1, 2) else None] += 1
        return counts

    baseline = tally(lambda i: i.initial_spec_verdict)
    final = tally(lambda i: i.verdict)
    refined_spec = sum(1 for i in items if i.original_text != (i.refined or i.text))
    refined_rtl = sum(1 for i in items if i.rtl_refine_rounds)
    rounds = sum(i.rtl_refine_rounds for i in items)
    malformed = sum(1 for i in items if i.wellformed is False)

    moved = {}
    for i in items:
        moved[(LABELS[i.initial_spec_verdict if i.initial_spec_verdict in (0, 1, 2) else None],
               LABELS[i.verdict if i.verdict in (0, 1, 2) else None])] = moved.get(
            (LABELS[i.initial_spec_verdict if i.initial_spec_verdict in (0, 1, 2) else None],
             LABELS[i.verdict if i.verdict in (0, 1, 2) else None]), 0) + 1

    lines = []
    lines.append("Baseline vs final\n")
    lines.append("Baseline: the first specification pass, on each assertion as generated.")
    lines.append("Final:    after the spec loop, the RTL pass, and RTL refinement.\n")
    lines.append(f"{'':14}{'baseline':>12}{'final':>12}{'delta':>12}")
    for v in (1, 0, 2, None):
        if baseline[v] or final[v]:
            lines.append(f"{LABELS[v]:14}{baseline[v]:12}{final[v]:12}{final[v]-baseline[v]:+12}")
    lines.append(f"{'TOTAL':14}{total:12}{total:12}")
    lines.append(f"\nAlignment score: {baseline[1]/total:.4f} -> {final[1]/total:.4f}")
    lines.append(f"\nAssertions rewritten by the spec refiner: {refined_spec}")
    lines.append(f"Assertions rewritten by the RTL refiner:  {refined_rtl} "
                 f"({rounds} round(s) in total)")
    lines.append(f"Malformed, skipped by the RTL pass:       {malformed}")
    lines.append("\nTransitions (baseline -> final), most common first:")
    for (a, b), n in sorted(moved.items(), key=lambda kv: -kv[1]):
        if n:
            lines.append(f"  {a:12} -> {b:12} {n:6}" + ("   (unchanged)" if a == b else ""))

    text = "\n".join(lines) + "\n"
    path = state.context.run_dir / "baseline_vs_final.txt"
    path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"[INFO]: Baseline comparison -> {path}")
    return {"baseline": {LABELS[k]: v for k, v in baseline.items()},
            "final": {LABELS[k]: v for k, v in final.items()},
            "baseline_score": round(baseline[1] / total, 4),
            "final_score": round(final[1] / total, 4),
            "refined_by_spec": refined_spec, "refined_by_rtl": refined_rtl,
            "rtl_refine_rounds": rounds, "malformed": malformed}


def write_manual_review(state, input_attr="sva"):
    """Record RTL-pass UNKNOWNs for human review.

    These are the items no automated stage can resolve: the specification was
    silent and the retrieved RTL did not contain the deciding logic. Refining
    them would mean rewriting an assertion against absent evidence, so they are
    surfaced rather than guessed at.
    """
    dictionary = getattr(state, "svas" if input_attr == "sva" else "properties")
    unresolved = [i for i in dictionary.values()
                  if i.verdict == 2 and getattr(i, "verdict_level", None) == "rtl"]

    path = state.context.run_dir / "rtl_manual_review.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("Items unresolved after both the specification and RTL passes.\n")
        f.write("The spec was silent and the retrieved RTL did not contain the\n")
        f.write("deciding logic, so these are surfaced rather than refined.\n\n")
        if not unresolved:
            f.write("None.\n")
        for item in unresolved:
            result = item.get_result()
            reasoning = getattr(result, "reasoning", "") if result else ""
            f.write(f"{'=' * 70}\nID {item.id}\n")
            f.write(f"ORIGINAL:\n{item.original_text}\n")
            if item.text != item.original_text:
                f.write(f"CURRENT:\n{item.text}\n")
            f.write(f"SPEC VERDICT: {item.spec_verdict}\n")
            f.write(f"REASONING:\n{reasoning}\n\n")

    print(f"[INFO]: {len(unresolved)} item(s) need manual review -> {path}")
    return unresolved

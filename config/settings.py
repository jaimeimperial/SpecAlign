from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict
from dotenv import load_dotenv
from pathlib import Path
import json
import os

load_dotenv()

# Modify the values here to change default settings
@dataclass
class RunConfig:
    # API provider: "openrouter", "openai", or "anthropic"
    PROVIDER: str = "openrouter"

    # Model id. For OpenRouter this must be namespaced, e.g. "openai/gpt-5",
    # "anthropic/claude-sonnet-4.5", "deepseek/deepseek-r1".
    # For PROVIDER="openai", drop the namespace, e.g. "gpt-5".
    MODEL: str = "moonshotai/kimi-k2.6"
    REASONING_STRENGTH: str = "medium"
    OPENAI_API_KEY: Optional[str] = None

    # OpenRouter credentials and metadata. The key falls back to the
    # OPENROUTER_API_KEY environment variable.
    OPENROUTER_API_KEY: Optional[str] = None
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # Optional attribution headers shown on openrouter.ai/rankings
    OPENROUTER_SITE_URL: Optional[str] = None
    OPENROUTER_APP_NAME: Optional[str] = None

    # Extra JSON body merged into every OpenRouter request, e.g.
    # {"provider": {"order": ["anthropic"]}} to pin an upstream provider.
    OPENROUTER_EXTRA_BODY: Optional[Dict] = None

    # ---------------- Anthropic (PROVIDER="anthropic") ----------------
    # Key falls back to the ANTHROPIC_API_KEY, then CLAUDE_API_KEY, environment
    # variables.
    ANTHROPIC_API_KEY: Optional[str] = None

    # Used when PROVIDER="anthropic" and MODEL is still the OpenRouter default.
    # To pick a different Claude model, set MODEL to its id, e.g. "claude-sonnet-5".
    ANTHROPIC_MODEL: str = "claude-opus-5"

    # Per-call output cap. Thinking counts against it, so too low a value
    # truncates reasoning and returns an empty reply (stop_reason "max_tokens").
    ANTHROPIC_MAX_TOKENS: int = 16000

    # Server-side refusal fallbacks: "default" lets Anthropic re-run a declined
    # request on its recommended fallback model; None turns fallbacks off, which
    # keeps every verdict on the requested model.
    ANTHROPIC_FALLBACKS: Optional[object] = "default"

    # SDK retries for 408/409/429/5xx. Parallel items make 429s more likely.
    # Retries for the SDK's own transient handling, and the floor for the
    # streaming retry loop. Raised from 5 after a single 529 "overloaded_error"
    # ended two designs mid-run: the endpoint recovers, but only if something
    # waits for it.
    ANTHROPIC_MAX_RETRIES: int = 8

    # OpenRouter has no Files API, so files attached by id are extracted locally
    # and inlined as text. This caps how much of a file is inlined per call.
    MAX_ATTACHED_FILE_CHARS: int = 120000

    # ---------------- Batch mode (PROVIDER="openrouter") ----------------
    # OpenRouter exposes batch variants of many models under a ":batch" suffix,
    # priced at half the interactive rate (claude-opus-5: $2.50/$12.50 per M
    # against $5/$25). The request and response shapes are unchanged -- the
    # trade is latency, since a batch request queues rather than streaming back
    # promptly. Setting this appends ":batch" to MODEL when it is not already
    # there, so the same MODEL works either way.
    BATCH_MODE: bool = False

    # Seconds to wait for a single request. None picks a default from the model:
    # BATCH_TIMEOUT for a ":batch" model, REQUEST_TIMEOUT otherwise. The SDK's
    # own 600s default is too short for a queued batch request and surfaces as a
    # timeout on work that was going to succeed.
    REQUEST_TIMEOUT: Optional[float] = 600.0
    # Matches the completion window the API actually promises: every batch
    # object comes back with "completion_window": "24h" and expires_at set to
    # created_at + 86400. A shorter value abandons jobs well inside their
    # contract -- fine while batches return in minutes, fatal the first time
    # the queue runs slow. Giving up is no longer
    # destructive either: the batch is journalled and its results can be
    # collected afterwards (tools/collect_batches.py), so a shorter override is
    # a scheduling choice rather than a decision to discard paid work.
    BATCH_TIMEOUT: Optional[float] = 86400.0

    # Ask the provider to cache the repeated prompt prefix. Off by default
    # because a cache WRITE costs more than an uncached token -- it only pays
    # back when the prefix is reused, and batch requests queue for longer than
    # the 5-minute cache lifetime, so it does not combine with BATCH_MODE.
    PROMPT_CACHING: bool = False

    # Cache lifetime: "5m" (default) or "1h". A hit refreshes the clock, so 5m
    # is enough for back-to-back interactive calls. It is NOT enough for batch,
    # whose rounds are usually further apart -- there the entry expires before the
    # next round reads it, and the write premium buys nothing. "1h" costs more
    # to write ($8/M vs $5/M interactive, $4/M vs $2.50/M batch) and is what
    # makes caching survive from one batch round to the next.
    PROMPT_CACHE_TTL: str = "5m"

    # Which parts of the prompt carry a cache breakpoint:
    #   "system"          the shared system prompt only
    #   "system+context"  also the per-item user block
    # Caching changes billing, never content -- the full prompt is sent and
    # processed either way. The per-item block only pays when that exact text
    # repeats, i.e. across an item's reasoning paths run back-to-back. In batch
    # the paths execute in parallel inside one job, so nothing can read what
    # another is writing, and the block is billed at the write premium and never
    # read: in batch, "system+context" costs more than no caching at all, while
    # "system" still pays for itself.
    PROMPT_CACHE_SCOPE: str = "system"

    # Transient-failure retries for the OpenRouter client.
    OPENROUTER_MAX_RETRIES: int = 5

    # Seconds the batch queue waits for the request stream to go quiet before
    # submitting. Worker threads enqueue at slightly different moments, so
    # flushing on the first arrival would send batches of one.
    BATCH_FLUSH_IDLE: float = 5.0

    # Requests per job, and how often to poll a submitted job.
    BATCH_MAX_SIZE: int = 2000
    BATCH_POLL_INTERVAL: float = 20.0

    # Cap for a batched request. Reasoning tokens count against it, so too low
    # truncates the reply and the verdict is lost.
    BATCH_MAX_TOKENS: int = 32000

    # Send a request whose batch was submitted but never collected. A batch is
    # billed at creation, so such a request is already paid for and resending
    # it buys the same answer twice -- refused by default. Set this only to
    # deliberately abandon a stuck batch and pay for the work again.
    BATCH_RESUBMIT_PAID: bool = False

    # Lowest effort to request where the pipeline would otherwise turn reasoning
    # off entirely (the NL-summary step does). Some endpoints refuse to have it
    # disabled -- claude-opus-5.5:batch rejects the whole batch with "Reasoning
    # is mandatory for this endpoint and cannot be disabled" -- so on those,
    # asking for the least reasoning available is the only way through. None
    # keeps the original behaviour of disabling it outright.
    REASONING_MIN_EFFORT: Optional[str] = None

    # Enable Evaluation Mode on SVAs
    EVALUATION: bool = False

    # Enable Evidence Extraction for Evaluation.
    #
    # NOTE: this only gates the stage in EVALUATION mode. The ordinary SVA
    # pipeline (RunManager.sva_alignment) runs evidence extraction
    # unconditionally, so EVIDENCE=False does not switch it off there.
    EVIDENCE: bool = False

    # Verdicts that evidence extraction runs on: ENTAILS(1), CONTRADICTS(0),
    # UNKNOWN(2). Default (1,) is the historical behaviour -- justify what was
    # accepted, and nothing else.
    #
    # Including 0 or 2 changes what the stage is for. Instead of justifying an
    # accepted assertion it records why one was not accepted, so those items
    # get EVIDENCE_GAP_SYSTEM_PROMPT rather than
    # EVIDENCE_EXTRACTION_SYSTEM_PROMPT. The latter is written for "a
    # semantically consistent natural language property" and asks for quotes
    # that justify it; pointed at an abstention it invites a fabricated
    # justification -- the same hazard that keeps RTL-pass UNKNOWNs out of the
    # refiner (see RTL_REFINEMENT).
    #
    # The assertion bank is NOT widened by this. sva_bank.txt and
    # property_bank.txt are indexed as the property_bank knowledge base and
    # retrieved from during PROPERTY_BANK_ALIGNMENT, so they stay ENTAILS-only
    # whatever this is set to; otherwise unresolved assertions would be fed
    # back into retrieval as though they had been accepted.
    #
    # Pair this with RAG_EVIDENCE_KB_NAMES. Evidence extraction retrieves from
    # the spec knowledge base by default, but an RTL-pass UNKNOWN was decided
    # against the RTL, so a gap analysis that only sees the spec will report
    # the wrong absences. For UNKNOWN set RAG_EVIDENCE_KB_NAMES=["rtl"] (or
    # ["spec", "rtl"]).
    EVIDENCE_VERDICTS: tuple = (1,)


    # Enable Property Alignment Loop
    PROPERTY_ALIGNMENT: bool = True
    
    # Property Alignment Loop Iterations
    PROPERTY_ITERATIONS: int = 3

    # Enable SVA Alignment Loop
    SVA_ALIGNMENT: bool = True
    
    # SVA Alignment Loop Iterations, set to 1 for evaluation
    SVA_ITERATIONS: int = 3

    # Compare to Property Bank instead of Spec
    PROPERTY_BANK_ALIGNMENT: bool = True

    # Specify the number of reasoning paths to generate for self-consistency checking
    REASONING_PATH_NUM: int = 3

    # Items checked concurrently. Each item's reasoning paths still run one at a
    # time, so the self-consistency early exit is kept. 1 = fully sequential.
    ITEM_WORKERS: int = 4

    # Enable token usage stats to be printed by stage
    USAGE_STATS: bool = False

    # Deterministic well-formedness check before the RTL pass: does each
    # assertion name signals the RTL actually contains? Case-only mismatches
    # are repaired to the RTL's spelling; anything unresolvable is marked
    # malformed and skipped by the RTL pass instead of being judged UNKNOWN.
    # No model calls. Requires RTL_CHECKING.
    SIGNAL_VALIDATION: bool = True

    # ---------------- Hierarchical RTL checking ----------------
    # Optional second pass. After the specification pass, every item still
    # marked UNKNOWN is re-checked against the RTL implementation, on the
    # assumption that a spec-silent property is implementation-specific.
    # Requires RTL sources (see RTL_PATHS). Items resolved as ENTAILS or
    # CONTRADICTS by the spec pass are never re-checked.
    RTL_CHECKING: bool = False

    # Where the RTL lives. None means designs/<design_name>/rtl.
    # Accepts a path or a list of paths, absolute or design-relative.
    RTL_PATHS: Optional[object] = None

    # Remove verification code from the RTL before indexing it: `ASSERT*/`ASSUME*/
    # `COVER* macros, native assert/assume/cover/restrict statements,
    # property/sequence/checker declarations, and `ifdef INC_ASSERT / `ifndef
    # SYNTHESIS branches.
    #
    # Golden assertions are lifted from this RTL. Indexed as-is, retrieval puts an
    # assertion's own text into its context (and, for a mutant, its unmutated
    # original), so the RTL pass could match rather than reason. Stripping also
    # raises driver-code coverage, because assertion chunks otherwise displace
    # implementation chunks.
    # The stripped copies and a manifest are written into each run directory.
    RTL_STRIP_ASSERTIONS: bool = True

    # Knowledge base name for the RTL sources
    RAG_RTL_KB_NAME: str = "rtl"

    # Knowledge bases used by the RTL pass. None means [RAG_RTL_KB_NAME].
    RTL_KB_NAMES: Optional[List[str]] = None

    # Chunks retrieved per item during the RTL pass. None reuses RAG_TOP_K.
    # RTL needs more context than prose. 15 is the knee of the measured curve:
    # signal-driver coverage rises up to a top_k of 15 and then flattens, so
    # more chunks mostly add context without adding the driving logic.
    RTL_TOP_K: Optional[int] = 15

    # Reasoning paths for the RTL pass. None reuses REASONING_PATH_NUM.
    RTL_REASONING_PATH_NUM: Optional[int] = None

    # Refine assertions the RTL pass contradicts, then re-check them.
    #
    # Only CONTRADICTS is refined here. An RTL-pass UNKNOWN means the deciding
    # logic was not in the retrieved RTL, so there is nothing for a refiner to
    # act on -- rewriting an assertion against evidence that is absent invents
    # behaviour. Those items are written to rtl_manual_review.txt instead.
    RTL_REFINEMENT: bool = True

    # Refine/re-check rounds after the RTL pass. The loop exits early once no
    # RTL-contradicted items remain.
    RTL_ITERATIONS: int = 3

    # Knowledge bases for the RTL refiner. None means the spec KB plus the RTL
    # KBs: an item that reached the RTL pass was judged with RTL in context, so
    # refining it spec-only would discard the evidence that produced the
    # verdict, but the specification is still what the assertion must align to.
    RAG_RTL_INCONSISTENCY_KB_NAMES: Optional[List[str]] = None

    # What text searches the RTL knowledge base:
    #   "sva"     - the assertion itself (exact RTL identifiers)  [default]
    #   "summary" - the generated NL summary (paraphrased, weaker for code)
    #   "both"    - assertion followed by summary
    RTL_QUERY_MODE: str = "sva"

    # Signal-anchored retrieval over HDL knowledge bases. Chunks that *declare
    # or drive* a signal named in the query are force-included regardless of
    # rank, because a one-line `assign err_o = ...` scores poorly against a
    # query naming several other signals yet is the deciding evidence.
    # Has no effect on prose knowledge bases: no driver map is built for them.
    RAG_SIGNAL_ANCHORING: bool = True

    # Enable retrieval-augmented generation over project knowledge bases
    RAG_ENABLED: bool = True

    # Number of retrieved chunks to inject into each prompt
    RAG_TOP_K: int = 6

    # Optional minimum relevance score for retrieved chunks. Set to None to keep all top-k chunks.
    RAG_SCORE_THRESHOLD: Optional[float] = None

    # Maximum vector-store search query length. OpenAI currently rejects queries over 4096 chars.
    RAG_QUERY_MAX_CHARS: int = 4096

    # Local chunking for the OpenRouter knowledge bases. OpenRouter has no
    # vector stores, so documents are chunked and indexed in-process instead.
    # Ignored when PROVIDER is "openai".
    RAG_CHUNK_CHARS: int = 1200
    RAG_CHUNK_OVERLAP: int = 200

    # Default knowledge-base names used by the workflow
    RAG_SPEC_KB_NAME: str = "spec"
    RAG_PROPERTY_BANK_KB_NAME: str = "property_bank"

    # Property alignment checks against these KBs by default
    RAG_PROPERTY_KB_NAMES: List[str] = field(default_factory=lambda: ["spec"])

    # SVA alignment uses property_bank when PROPERTY_BANK_ALIGNMENT is true, otherwise spec.
    # Set this list manually to override that behavior, e.g. ["spec", "protocol_notes"].
    RAG_SVA_KB_NAMES: Optional[List[str]] = None

    # Inconsistency/refinement/evidence stages use spec plus any extra KBs by default.
    RAG_INCONSISTENCY_KB_NAMES: Optional[List[str]] = None
    RAG_EVIDENCE_KB_NAMES: Optional[List[str]] = None

    # Extra KBs are appended to the stage defaults. Use this for notes, errata, papers, etc.
    RAG_EXTRA_KB_NAMES: List[str] = field(default_factory=list)

    # Tell the model to make decisions only from retrieved passages.
    RAG_STRICT_CONTEXT: bool = True

    def __post_init__(self):
        # Validates PROVIDER and enforces the RAG-only rule below.
        if self.RTL_CHECKING and not self.RAG_ENABLED:
            raise ValueError(
                "RTL_CHECKING=True requires RAG_ENABLED=True. The RTL pass retrieves the "
                "relevant RTL per item; without RAG there is no way to scope it."
            )

        if self.rag_only() and not self.RAG_ENABLED:
            raise ValueError(
                f"PROVIDER='{self.provider()}' requires RAG_ENABLED=True. This integration "
                "has no Files API, so the non-RAG path would inline the entire reference "
                "document into every model call. Set RAG_ENABLED=True, or use "
                "PROVIDER='openai'."
            )

        if self.BATCH_MODE and self.provider() != "openrouter":
            raise ValueError(
                f"BATCH_MODE=True is only supported with PROVIDER='openrouter', which "
                f"exposes ':batch' model variants at half price. PROVIDER="
                f"'{self.provider()}' has no equivalent here, and silently ignoring the "
                "flag would bill the interactive rate while the run claimed otherwise."
            )

        if self.provider() == "anthropic":
            default_model = type(self).__dataclass_fields__["MODEL"].default
            if self.MODEL == default_model:
                self.MODEL = self.ANTHROPIC_MODEL
            elif "/" in self.MODEL:
                raise ValueError(
                    f"MODEL='{self.MODEL}' is an OpenRouter-style id. With "
                    "PROVIDER='anthropic', use a Claude model id such as 'claude-opus-5'."
                )

    def rag_only(self) -> bool:
        """True when retrieval is the only way to reach reference material.

        OpenRouter has no Files API, so there is no server-side document to
        attach by id and no attachment fallback to drop back to.
        """
        return self.provider() in ("openrouter", "anthropic")

    def model_id(self) -> str:
        """The model id to send, with the batch suffix applied when asked for.

        Kept out of MODEL itself so a run's settings still record which model
        was used, independently of how it was billed, and so BATCH_MODE can be
        toggled without rewriting the model id.
        """
        model = self.MODEL
        if self.BATCH_MODE and self.provider() == "openrouter" and not model.endswith(":batch"):
            model = f"{model}:batch"
        return model

    def batch_mode(self) -> bool:
        """Whether requests will be billed and queued as batch."""
        return self.provider() == "openrouter" and self.model_id().endswith(":batch")

    def request_timeout(self) -> Optional[float]:
        """Seconds to allow one request. Batch queues, so it needs far longer."""
        if self.batch_mode():
            return self.BATCH_TIMEOUT if self.BATCH_TIMEOUT is not None else 7200.0
        return self.REQUEST_TIMEOUT

    def save(self, path: Path):
        safe_dict = asdict(self)
        for secret in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
            safe_dict.pop(secret, None)
        path.write_text(
            json.dumps(safe_dict, indent=2),
            encoding="utf-8"
        )

    def provider(self) -> str:
        provider = (self.PROVIDER or "openai").strip().lower()
        if provider not in ("openai", "openrouter", "anthropic"):
            raise ValueError(
                f"Unknown PROVIDER '{self.PROVIDER}'. Supported providers: 'openai', "
                "'openrouter', 'anthropic'."
            )
        return provider

    def resolve_api_key(self) -> str:
        """
        Returns the API key for the configured provider, from config or environment.
        """
        if self.provider() == "anthropic":
            return (
                self.ANTHROPIC_API_KEY
                or os.getenv("ANTHROPIC_API_KEY")
                or os.getenv("CLAUDE_API_KEY")
                or self._raise_missing_key("ANTHROPIC_API_KEY (or CLAUDE_API_KEY)")
            )

        if self.provider() == "openrouter":
            return (
                self.OPENROUTER_API_KEY
                or os.getenv("OPENROUTER_API_KEY")
                or self._raise_missing_key("OPENROUTER_API_KEY")
            )

        return (
            self.OPENAI_API_KEY
            or os.getenv("OPENAI_API_KEY")
            or self._raise_missing_key("OPENAI_API_KEY")
        )

    @staticmethod
    def _raise_missing_key(name: str = "OPENAI_API_KEY"):
        raise RuntimeError(f"{name} not found in config or environment.")

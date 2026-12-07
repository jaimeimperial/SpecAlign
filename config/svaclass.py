from dataclasses import dataclass, asdict, field
from pathlib import Path
import os
from typing import Optional, List, Dict, Any


import pandas as pd
import json
import pickle
        
@dataclass
class SVAIR:
    clock: str    
    antecedent: str
    consequent: str
    raw: str
    body: Optional[str] = None
    disable_iff: Optional[str] = None
    op: Optional[str] = None
    temporal: Optional[str] = None

    def __str__(self):
        return f"clock={self.clock}, antecedent={self.antecedent}, consequent={self.consequent}, raw={self.raw}, body={self.body}, disable_iff={self.disable_iff}, op={self.op}, temporal={self.temporal}\n"

@dataclass
class StageResult:
    stage: Optional[str] = None
    output_text: Optional[List[str]] = None
    reasoning: Optional[List[str]] = None
    feedback: Optional[List[str]] = None
    final_verdict: Optional[int] = None
    retrieved_context: Optional[str] = None
    retrieved_sources: Optional[List[Dict[str, Any]]] = None
    knowledge_bases: Optional[List[str]] = None
    # Which reference level decided this result: "spec", "rtl", or "signal"
    # for the deterministic signal-validation pass.
    check_level: Optional[str] = None

    # Populated by SignalValidation only; None on every model-driven stage.
    signal_status: Optional[str] = None
    unknown_signals: Optional[List[str]] = None
    repaired_signals: Optional[Dict[str, str]] = None

@dataclass
class Item:
    id: int
    text: str
    original_text: str
    refined: Optional[str] = None
    verdict: Optional[int] = None

    # Verdict from the specification pass, snapshotted before the RTL pass may
    # overwrite `verdict`. Rewritten by EVERY spec pass, so after refinement it
    # holds the last spec verdict, not the first -- use `initial_spec_verdict`
    # for the untouched baseline.
    spec_verdict: Optional[int] = None

    # ---- write-once baselines, for before/after comparison ----
    # The first specification pass's verdict, on the assertion as generated:
    # set once and never overwritten, so refinement cannot erase the baseline.
    initial_spec_verdict: Optional[int] = None

    # The first RTL pass's verdict, before RTL refinement rewrote anything.
    initial_rtl_verdict: Optional[int] = None

    # How many times the RTL refiner rewrote this item.
    rtl_refine_rounds: int = 0

    # Which reference level produced the current verdict: "spec" or "rtl"
    verdict_level: Optional[str] = None

    # Set by the RTL refiner to queue an item for re-checking. The RTL pass
    # otherwise takes only spec-UNKNOWNs, and a refined item already carries a
    # verdict of 0, so without this flag it would be skipped on the re-check.
    awaiting_rtl_recheck: bool = False

    # ---- signal validation (set by SignalValidation, before the RTL pass) ----
    # Whether every signal the item names exists in the RTL. Orthogonal to
    # `verdict`: an item can be malformed against the RTL and still hold a
    # legitimate spec verdict, so this deliberately does not live in `verdict`.
    # None means the check has not run.
    wellformed: Optional[bool] = None

    # How the item came out of the check:
    #   "ok"        every name found in the RTL as written
    #   "repaired"  names matched only case-insensitively; text was rewritten
    #   "invented"  names in neither the RTL nor the specification
    #   "spec_only" names in the specification but absent from this RTL
    signal_status: Optional[str] = None

    # Names that could not be resolved to RTL signals, and the case repairs
    # that were applied, as {name as written: name as declared}.
    unknown_signals: List[str] = field(default_factory=list)
    repaired_signals: Dict[str, str] = field(default_factory=dict)

    # `text` before case repair rewrote it, so the repair stays reversible and
    # auditable. Mirrors original_text/refined.
    text_before_repair: Optional[str] = None

    results_by_stage: Dict[str, StageResult] = field(default_factory=dict)

    def set_result(self, result: StageResult) -> None:
        self.results_by_stage[result.stage] = result

    def get_result(self, stage: Optional[str] = None) -> Optional[StageResult]:
        """Result for `stage`, or the most recent one when stage is None."""
        stage_results = self.results_by_stage
        if stage is not None:
            return stage_results.get(stage)
        if not stage_results:
            return None
        return next(reversed(stage_results.values()))

    def verdict_at(self, stage: str) -> Optional[int]:
        """The verdict `stage` recorded, independent of the current `verdict`.

        Named `verdict_at` rather than `verdict`: `verdict` is a dataclass field
        assigned per item, so a method of that name was shadowed the moment
        record_verdict() ran and could never be called.
        """
        r = self.get_result(stage)
        return None if r is None else r.final_verdict

    def has_verdict(self, stage: str, verdict: int) -> bool:
        return self.verdict_at(stage) == verdict

@dataclass
class SVA(Item):
    nl_summary: Optional[str] = None
    

@dataclass
class Property(Item):
    source_location: Optional[str] = None

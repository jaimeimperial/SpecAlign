import config.svaclass as sc
import config.settings as setting
import config.stages as stg
import config.providers as providers
import pickle
import copy
import json

from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict, field
from pathlib import Path
from datetime import datetime
from fpdf import FPDF


import os
import pandas as pd

import importlib

importlib.reload(stg)
importlib.reload(setting)
importlib.reload(sc)
importlib.reload(providers)

@dataclass
class RunContext:
    design_name: str
    settings: setting.RunConfig
    run_dir: Path
    base_dir: Path
    client: Optional[object] = None
    files: Optional[dict] = field(default_factory=dict)
    knowledge_bases: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def __post_init__(self):
        self.base_dir = Path(os.path.abspath(f"./designs/{self.design_name}/"))
        self.ensure_client()

    def ensure_client(self):
        if not self.client:
            self.client = providers.build_client(self.settings)
            model = self.settings.model_id()
            note = " (batch: half price, queued)" if self.settings.batch_mode() else ""
            print(f"[INFO]: Using provider '{self.settings.provider()}' with model '{model}'{note}")

    def upload_file(self, folderpath: Path, filename: str):
        if not folderpath.exists():
            raise FileNotFoundError(f"Folder does not exist: {folderpath}")

        if not folderpath.is_dir():
            raise NotADirectoryError(f"Not a directory: {folderpath}")
            
        for filepath in folderpath.iterdir():
            self.upload(filepath, filename)
                
    def upload(self, filepath, filename):
        filepath = Path(filepath)
        if filepath.is_file():
            with open(filepath, "rb") as f:
                file_obj = self.client.files.create(
                    file=f,
                    purpose="user_data"
                )
            print(file_obj.filename, "Successfully Uploaded")
            self.files[filename] = file_obj.id
            return file_obj.id
        return None

    def resolve_path(self, path: str | Path) -> Path:
        path = Path(path)
        if path.is_absolute():
            return path

        design_path = Path(self.base_dir) / path
        if design_path.exists():
            return design_path

        return Path(os.path.abspath(path))

    def expand_paths(self, paths: str | Path | List[str | Path],
                     recursive: bool = False) -> List[Path]:
        """Files under each path. Directories are listed one level deep unless
        recursive=True, which RTL needs: openMSP430 keeps its peripherals in
        rtl/periph, and a flat listing hid them from both the RTL index and
        signal validation. Spec folders stay flat, since their subfolders
        (e.g. spec/extras) are set aside on purpose. Hidden folders such as
        .ipynb_checkpoints are skipped either way.
        """
        if isinstance(paths, (str, Path)):
            paths = [paths]

        files = []
        for path in paths:
            resolved = self.resolve_path(path)
            if not resolved.exists():
                raise FileNotFoundError(f"Knowledge-base path does not exist: {resolved}")

            if resolved.is_dir():
                found = resolved.rglob("*") if recursive else resolved.iterdir()
                files.extend(sorted(
                    p for p in found if p.is_file() and not any(
                        part.startswith(".") for part in p.relative_to(resolved).parts)))
            else:
                files.append(resolved)

        if not files:
            raise FileNotFoundError("No files found for knowledge base.")

        return files

    def extract_pdf_text(self, filepath: Path, kb_name: str) -> Path:
        try:
            from PyPDF2 import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF indexing failed and PyPDF2 is not installed, so SpecAlign cannot "
                "create a text fallback. Install PyPDF2 or provide a .txt version of the PDF."
            ) from exc

        reader = PdfReader(str(filepath))
        if getattr(reader, "is_encrypted", False):
            raise RuntimeError(f"Cannot create text fallback for encrypted PDF: {filepath}")

        output_dir = Path(self.run_dir) / "knowledge_base_sources" / kb_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{filepath.stem}.txt"

        chunks = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                chunks.append(f"[SOURCE: {filepath.name} | PAGE: {page_num}]\n{text.strip()}")

        if not chunks:
            raise RuntimeError(
                f"PDF indexing failed and no extractable text was found in fallback extraction: {filepath}"
            )

        output_path.write_text("\n\n".join(chunks), encoding="utf-8")
        print(f"[INFO]: Extracted PDF text fallback for '{filepath.name}' to {output_path}")
        return output_path

    def upload_to_vector_store(self, vector_store_id: str, filepath: Path):
        with open(filepath, "rb") as f:
            return self.client.vector_stores.files.upload_and_poll(
                vector_store_id=vector_store_id,
                file=f,
            )

    def vector_file_metadata(self, filepath: Path, vector_file, source_path: Optional[Path] = None):
        last_error = getattr(vector_file, "last_error", None)
        return {
            "path": str(filepath),
            "source_path": str(source_path) if source_path else None,
            "vector_store_file_id": getattr(vector_file, "id", None),
            "file_id": getattr(vector_file, "file_id", None),
            "status": getattr(vector_file, "status", None),
            "last_error": str(last_error) if last_error else None,
        }

    def create_knowledge_base(
        self,
        name: str,
        paths: str | Path | List[str | Path],
        fallback_file_ids: Optional[List[str]] = None,
        recursive: bool = False,
    ) -> str:
        files = self.expand_paths(paths, recursive=recursive)
        vector_store = self.client.vector_stores.create(
            name=f"{self.design_name}:{name}"
        )

        uploaded_files = []
        fallback_file_ids = fallback_file_ids or []
        for filepath in files:
            vector_file = self.upload_to_vector_store(vector_store.id, filepath)
            status = getattr(vector_file, "status", None)
            last_error = getattr(vector_file, "last_error", None)
            metadata = self.vector_file_metadata(filepath, vector_file)
            uploaded_files.append(metadata)

            if status == "failed" and fallback_file_ids:
                metadata["fallback_file_ids"] = fallback_file_ids
                self.knowledge_bases[name] = {
                    "vector_store_id": vector_store.id,
                    "files": uploaded_files,
                    "fallback_file_ids": fallback_file_ids,
                    "fallback_reason": str(last_error) if last_error else "vector-store indexing failed",
                }
                self.save_knowledge_bases()
                print(
                    f"[WARNING]: Failed to index '{filepath}' into knowledge base '{name}'. "
                    "Falling back to direct file attachment."
                )
                continue

            if status == "failed" and filepath.suffix.lower() == ".pdf":
                fallback_path = self.extract_pdf_text(filepath, name)
                fallback_file = self.upload_to_vector_store(vector_store.id, fallback_path)
                fallback_status = getattr(fallback_file, "status", None)
                fallback_metadata = self.vector_file_metadata(
                    fallback_path,
                    fallback_file,
                    source_path=filepath,
                )
                uploaded_files.append(fallback_metadata)

                if fallback_status != "failed":
                    print(f"[INFO]: Added {fallback_path.name} to knowledge base '{name}' as PDF text fallback")
                    continue

                last_error = getattr(fallback_file, "last_error", None)

            if getattr(vector_file, "status", None) == "failed":
                self.knowledge_bases[name] = {
                    "vector_store_id": vector_store.id,
                    "files": uploaded_files,
                }
                self.save_knowledge_bases()
                raise RuntimeError(
                    f"Failed to index '{filepath}' into knowledge base '{name}'. "
                    f"Vector-store status is failed. Last error: {last_error}"
                )

            print(f"[INFO]: Added {filepath.name} to knowledge base '{name}'")

        self.knowledge_bases[name] = {
            "vector_store_id": vector_store.id,
            "files": uploaded_files,
            "fallback_file_ids": fallback_file_ids,
        }
        self.save_knowledge_bases()
        return vector_store.id

    def rtl_paths(self):
        """Resolve where the RTL lives: RTL_PATHS, else designs/<design>/rtl."""
        configured = getattr(self.settings, "RTL_PATHS", None)
        if configured:
            return configured
        return Path(self.base_dir) / "rtl"

    def create_rtl_knowledge_base(self) -> Optional[str]:
        """Index the RTL sources for the hierarchical RTL pass.

        Optional by design: a missing rtl folder warns and disables the pass
        rather than failing the run, so a design without RTL still works.
        """
        paths = self.rtl_paths()
        name = self.settings.RAG_RTL_KB_NAME

        try:
            files = self.expand_paths(paths, recursive=True)
        except FileNotFoundError:
            print(
                f"[WARNING]: RTL_CHECKING is enabled but no RTL sources were found at {paths}. "
                "The RTL pass will be skipped. Add RTL files there or set RTL_PATHS."
            )
            return None

        print(f"[INFO]: Building RTL knowledge base from {len(files)} file(s)")
        if getattr(self.settings, "RTL_STRIP_ASSERTIONS", False):
            paths = self.strip_rtl_assertions(files)
        return self.create_knowledge_base(name=name, paths=paths, recursive=True)

    def strip_rtl_assertions(self, files: List[Path]) -> List[Path]:
        """Write assertion-free copies of the RTL for indexing; return their paths.

        Copies go into the run directory so the exact RTL the model could see is
        kept with the run, and are built before indexing so every provider --
        including OpenAI's hosted vector stores -- receives the stripped text.
        Filenames are preserved: retrieval scopes chunks to a module by filename.
        A manifest records what was removed, and indexing is refused if any
        assertion survives.
        """
        kb_name = self.settings.RAG_RTL_KB_NAME
        out_dir = Path(self.run_dir) / "knowledge_base_sources" / f"{kb_name}_stripped"
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest = {"files": {}, "total_removed": 0, "remaining": 0}
        stripped = []
        for index, src in enumerate(files):
            dest = out_dir / src.name
            if dest.exists():
                # Same basename from two RTL_PATHS entries: keep both, keep the name.
                dest = out_dir / f"dup{index}" / src.name
                dest.parent.mkdir(parents=True, exist_ok=True)

            if src.suffix.lower() in providers.CODE_SUFFIXES:
                text = src.read_text(encoding="utf-8", errors="replace")
                clean, stats = providers.strip_assertions(text)
                remaining = providers.count_assertions(clean)
                dest.write_text(clean, encoding="utf-8")
                manifest["files"][str(src)] = {**stats, "remaining": remaining}
                manifest["total_removed"] += stats["assertions"]
                manifest["remaining"] += remaining
            else:
                dest.write_bytes(src.read_bytes())
            stripped.append(dest)

        (Path(self.run_dir) / "rtl_assertion_strip.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")

        if manifest["remaining"]:
            raise RuntimeError(
                f"{manifest['remaining']} assertion(s) survived stripping; refusing to index "
                f"RTL the model could copy from. See {Path(self.run_dir) / 'rtl_assertion_strip.json'}"
            )
        print(f"[INFO]: Stripped {manifest['total_removed']} assertion(s) from the RTL before indexing")
        return stripped

    def save_knowledge_bases(self):
        if not self.run_dir:
            return
        path = Path(self.run_dir) / "knowledge_bases.json"
        path.write_text(json.dumps(self.knowledge_bases, indent=2), encoding="utf-8")

    def knowledge_base_ids(self, names: List[str]) -> List[str]:
        vector_store_ids = []
        missing = []

        for name in names:
            kb = self.knowledge_bases.get(name)
            if kb and kb.get("vector_store_id"):
                vector_store_ids.append(kb["vector_store_id"])
            else:
                missing.append(name)

        if missing:
            raise KeyError(f"Knowledge base(s) not found: {', '.join(missing)}")

        return vector_store_ids
@dataclass
class RunState:
    context: RunContext
    svas: Dict[int, sc.SVA] = field(default_factory=dict)
    properties: Dict[int, sc.Property] = field(default_factory=dict)

    # Ordered log of what each stage did and the verdict distribution it left
    # behind. Every stage overwrites verdicts in place, so without this the run
    # only ever exposes its end state; this is what makes the progression
    # across iterations recoverable. Appended by stages.record_history().
    history: List[Dict[str, Any]] = field(default_factory=list)
    
    def __getstate__(self):
        state = self.__dict__.copy()

        context_copy = copy.copy(self.context)
        context_copy.client = None
        context_copy.settings = copy.copy(self.context.settings)
        context_copy.settings.OPENAI_API_KEY = None
        context_copy.settings.OPENROUTER_API_KEY = None
        state["context"] = context_copy
        return state

    def __setstate(self, state):
        self.__dict__.update(state)
        self.context.ensure_client()
    
    def add_sva(self, sva: "SVA") -> None:
        self.svas[sva.item_id] = sva

    def load_from_text(self, folderpath: Path = None, dest: int = 0): # 0 is property, 1 is SVA
        if not folderpath:
            if dest == 0:
                folderpath = Path(self.context.base_dir) / "plans"
            else:
                folderpath = Path(self.context.base_dir) / "sva"
        files = [p for p in folderpath.iterdir() if p.is_file()]
        path = Path(files[0])
        text = path.read_text(encoding="utf-8")
        items = [line.strip() for line in text.splitlines() if line.strip()]
        if len(items) == 0:
            print("Error Extracting from .txt file")
            exit()

        if dest == 0:
            for i, item in enumerate(items):
                prop = sc.Property(id=i, text=item, original_text=item)
                self.properties[i] = prop
        elif dest == 1:
            for i, item in enumerate(items):
                sva = sc.SVA(id=i, text=item, original_text=item)
                self.svas[i] = sva

    def get_sva(self, sva_id: str) -> Optional["SVA"]:
        return self.svas.get(sva_id)

    def all_svas(self) -> List["SVA"]:
        return list(self.svas.values())
    
    def add_property(self, prop: "Property") -> None:
        self.properties[prop.item_id] = prop

    def get_property(self, prop_id: str) -> Optional["Property"]:
        return self.properties.get(prop_id)

    def all_properties(self) -> List["Property"]:
        return list(self.properties.values())

    def contradictory(self, stage: str) -> List["SVA"]:
        """
        Return all SVAs marked CONTRADICTS in a given stage.
        Adjust verdict logic if using ints.
        """
        out = []
        for sva in self.svas.values():
            result = sva.get_result(stage)
            if result and result.verdict == "CONTRADICTS":
                out.append(sva)
        return out

    def with_verdict(self, stage: str, verdict: int) -> List["SVA"]:
        return [
            sva for sva in self.svas.values()
            if sva.get_result(stage)
            and sva.get_result(stage).verdict == verdict
        ]

    def save(self, filepath: Path) -> None:
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath: str | Path) -> "RunState":
        filepath = Path(os.path.abspath(filepath))
        with open(filepath, "rb") as f:
            return pickle.load(f)
        

@dataclass
class RunManager:
    run_state: Optional[RunState] = None
    designs_root: Path = Path(os.path.abspath("./designs"))
    property_stages: Optional[List] = None
    sva_stages: Optional[List] = None

    def __init__(self):
        self.property_stages = [
            stg.AlignmentChecking(input_attr="prop"),
            stg.InconsistencyAnalysis(input_attr="prop"),
            stg.EvidenceExtraction(input_attr="prop"),
        ]

        self.sva_stages = [
            stg.AlignmentChecking(input_attr="sva"),
            stg.InconsistencyAnalysis(input_attr="sva"),
            stg.EvidenceExtraction(input_attr="sva"),
        ]

        # Optional second pass of hierarchical checking, run after the spec loop.
        self.rtl_stages = {
            "prop": stg.RTLAlignmentChecking(input_attr="prop"),
            "sva": stg.RTLAlignmentChecking(input_attr="sva"),
        }

        # Refinement for what the RTL pass contradicts. Separate from the spec
        # refiner because it retrieves the RTL alongside the specification.
        self.rtl_refine_stages = {
            "prop": stg.RTLInconsistencyAnalysis(input_attr="prop"),
            "sva": stg.RTLInconsistencyAnalysis(input_attr="sva"),
        }

        # Deterministic pre-pass to the RTL stage. Neither checking nor
        # refinement: it calls no model and sets no verdict.
        self.signal_stages = {
            "prop": stg.SignalValidation(input_attr="prop"),
            "sva": stg.SignalValidation(input_attr="sva"),
        }
    
    def create_run(self, design_name: str, settings: Optional[setting.RunConfig] = None, run_tag: Optional[str] = None):
        date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_dir = self.designs_root / design_name
        run_id = (f"{run_tag}_" if run_tag else "") + f"{date}"
        run_dir = base_dir / "runs" / run_id

        # parents=True: a fresh checkout has no runs/ folder yet.
        run_dir.mkdir(parents=True)

        if settings is None:
            settings = setting.RunConfig()
        settings.save(run_dir / "run_settings.json")

        ctx = RunContext(
            design_name=design_name,
            settings=settings,
            run_dir=run_dir,
            base_dir=base_dir,
        )

        # OpenRouter has no Files API, so retrieval is the only reference path.
        # Skip the upload entirely rather than registering an attachment fallback
        # that could never be used.
        if settings.rag_only():
            print("[INFO]: RAG-only provider; skipping spec file upload")
            spec_fallback_ids = None
        else:
            ctx.upload_file(folderpath=Path(base_dir/"spec"), filename="spec_file")
            spec_fallback_ids = [ctx.files["spec_file"]] if "spec_file" in ctx.files else None

        if settings.RAG_ENABLED:
            ctx.create_knowledge_base(
                name=settings.RAG_SPEC_KB_NAME,
                paths=Path(base_dir / "spec"),
                fallback_file_ids=spec_fallback_ids,
            )

        if settings.RTL_CHECKING:
            ctx.create_rtl_knowledge_base()

        self.run_state = RunState(context=ctx)

    def create_knowledge_base(
        self,
        name: str,
        paths: str | Path | List[str | Path],
        fallback_file_ids: Optional[List[str]] = None,
    ) -> str:
        if self.run_state is None:
            raise RuntimeError("Create a run before creating knowledge bases.")
        return self.run_state.context.create_knowledge_base(
            name=name,
            paths=paths,
            fallback_file_ids=fallback_file_ids,
        )

    def convert_to_pdf(self, prop_bank):
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Arial", size=8)
        with open(prop_bank, 'r', encoding='utf-8') as f:
            for line in f:
                text = line.rstrip().encode("latin-1", "ignore").decode("latin-1")
                pdf.cell(0, 10, txt=text, ln=True)
        print(self.run_state.context.run_dir/"Property_Evidence_Extraction"/"property_bank.pdf")
        pdf.output(self.run_state.context.run_dir/"Property_Evidence_Extraction"/"property_bank.pdf")
        
        
    
    def property_alignment(self):
        # Load properties from file
        self.run_state.load_from_text(dest=0)
        
        # Run Alignment Checking Loop
        for __ in range(self.run_state.context.settings.PROPERTY_ITERATIONS):
            self.property_stages[0].run(self.run_state)
            if self.property_stages[0].score == 1.00:
                break
            self.property_stages[1].run(self.run_state)
        if self.property_stages[0].score != 1.00:
            self.property_stages[0].run(self.run_state)
        self.rtl_alignment("prop")
        self.property_stages[2].run(self.run_state)
        stg.write_iteration_summary(self.run_state, "prop")
        stg.write_baseline_comparison(self.run_state, "prop")
        #self.run_state.save(self.run_state.context.run_dir/"run_state.pkl")"""
        
    def sva_alignment(self):
        # Load SVAs from file
        self.run_state.load_from_text(dest=1)
        
        for __ in range(self.run_state.context.settings.SVA_ITERATIONS):
            self.sva_stages[0].run(self.run_state)
            if self.sva_stages[0].score == 1.00:
                break
            self.sva_stages[1].run(self.run_state)
        if self.sva_stages[0].score != 1.00:
            self.sva_stages[0].run(self.run_state)

        self.rtl_alignment("sva")

        self.sva_stages[2].run(self.run_state)
        stg.write_iteration_summary(self.run_state, "sva")
        stg.write_baseline_comparison(self.run_state, "sva")
        #self.run_state.save(self.run_state.context.run_dir/"run_state.pkl")

    def rtl_alignment(self, input_attr):
        """Hierarchical pass 2: re-check spec-UNKNOWN items against the RTL,
        then refine and re-check whatever the RTL contradicts.

        No-op unless RTL_CHECKING is enabled. Items the specification already
        resolved are never revisited, so the spec-only score stays intact.

        The refinement loop mirrors the spec loop, with one deliberate
        asymmetry: only CONTRADICTS is refined. An RTL-pass UNKNOWN means the
        deciding logic was not in the retrieved RTL, so there is nothing to
        refine against and rewriting the assertion would be invention. Those
        items go to rtl_manual_review.txt instead.
        """
        settings = self.run_state.context.settings
        if not settings.RTL_CHECKING:
            return None

        # Well-formedness first: an assertion naming signals the design does not
        # have has no truth value against the RTL, and the RTL pass cannot tell
        # that from a retrieval miss. Runs before the pass it gates, and leaves
        # every spec verdict alone.
        if getattr(settings, "SIGNAL_VALIDATION", False):
            self.signal_stages[input_attr].run(self.run_state)

        stage = self.rtl_stages[input_attr]
        stage.run(self.run_state)

        if getattr(settings, "RTL_REFINEMENT", False):
            refiner = self.rtl_refine_stages[input_attr]
            for _ in range(getattr(settings, "RTL_ITERATIONS", 3)):
                if not refiner.pending(self.run_state):
                    break                      # nothing contradicted; done
                refiner.run(self.run_state)
                stage.run(self.run_state)      # re-judge what was just refined

        stg.write_manual_review(self.run_state, input_attr)
        return stage

    def evaluation(self):
        self.run_state.load_from_text(dest=1)
        
        self.sva_stages[0].run(self.run_state)
        self.rtl_alignment("sva")
        if self.run_state.context.settings.EVIDENCE:
                self.sva_stages[2].run(self.run_state)

    def prop_bank(self, filepath=None):
        if filepath:
            prop_bank_path = Path(filepath)
            print(self.run_state.context.run_dir)
        else:
            prop_bank_path = Path(self.run_state.context.run_dir/"Property_Evidence_Extraction")
        prop_bank_txt = Path(prop_bank_path/"property_bank.txt")
        settings = self.run_state.context.settings

        # The PDF conversion exists only to produce something uploadable. On a
        # RAG-only provider the knowledge base is built from the .txt directly,
        # so skip the round trip through PDF.
        if settings.rag_only():
            print("[INFO]: RAG-only provider; indexing property_bank.txt without PDF conversion")
            prop_bank_fallback_ids = None
        else:
            self.convert_to_pdf(prop_bank_txt)
            self.run_state.context.upload(filepath=Path(prop_bank_path/"property_bank.pdf"), filename="prop_bank")
            prop_bank_fallback_ids = (
                [self.run_state.context.files["prop_bank"]]
                if "prop_bank" in self.run_state.context.files else None
            )

        if settings.RAG_ENABLED:
            self.run_state.context.create_knowledge_base(
                name=settings.RAG_PROPERTY_BANK_KB_NAME,
                paths=prop_bank_txt,
                fallback_file_ids=prop_bank_fallback_ids,
            )

    def run(self):
        settings = self.run_state.context.settings
        if settings.EVALUATION:
            self.evaluation()
        else:
            if settings.PROPERTY_ALIGNMENT:
                self.property_alignment()
    
                if settings.PROPERTY_BANK_ALIGNMENT:
                    self.prop_bank()
    
            if settings.SVA_ALIGNMENT:
                self.sva_alignment()

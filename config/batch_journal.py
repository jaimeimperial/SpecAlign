"""Durable record of submitted batches, and a cache of the responses they return.

A batch job is paid for the moment it is created. Before this, a client that
stopped waiting -- because the queue was slow, or the run was interrupted --
lost it: the batch id lived only in a log line, and nothing could fetch the
results afterwards. The error even said "can be collected later" while no code
could do that.

Two files make resuming possible:

  journal.jsonl   one line per submitted batch: its id, model, endpoint and the
                  cache key of every request in it. Written immediately after
                  creation, before any waiting, so a process killed mid-poll
                  still leaves a complete record.

  responses/      one JSON file per completed request, named by cache key.
                  A run consults this before calling the model, so work already
                  paid for is never bought twice.

CACHE KEYS AND SELF-CONSISTENCY

The key is the hash of the request body plus an occurrence index. The index is
essential: self-consistency sends the SAME body k times and relies on sampling
variance between the replies. Keying on the body alone would hand every path
the one cached answer and collapse a k-way vote into a single opinion.

The index is per-body, not global, so it stays stable no matter how items
interleave across worker threads: all k requests for one item are issued
sequentially by the thread that owns it, so that body's counter advances
1, 2, ... k in the same order on every run.
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / ".batch_cache"


def body_hash(model: str, body: Dict[str, Any]) -> str:
    """Stable hash of a request. Same inputs -> same key, across processes."""
    blob = json.dumps({"model": model, "body": body}, sort_keys=True,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


class BatchJournal:
    """Append-only batch record plus a content-addressed response cache."""

    def __init__(self, root: Optional[Path] = None, log=print):
        self.root = Path(root or os.environ.get("BATCH_CACHE_DIR") or DEFAULT_ROOT)
        self.responses = self.root / "responses"
        self.journal_path = self.root / "journal.jsonl"
        self.responses.mkdir(parents=True, exist_ok=True)
        self.log = log
        self._lock = threading.Lock()
        self._occurrence: Dict[str, int] = {}

    # ---- keys -------------------------------------------------------------

    def next_key(self, model: str, body: Dict[str, Any]) -> str:
        """Key for the next request with this body. See the module docstring."""
        h = body_hash(model, body)
        with self._lock:
            n = self._occurrence.get(h, 0)
            self._occurrence[h] = n + 1
        return f"{h}-{n}"

    # ---- response cache ---------------------------------------------------

    def _path(self, key: str) -> Path:
        return self.responses / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None       # a half-written file is a miss, never a crash

    def put(self, key: str, payload: Dict[str, Any]) -> None:
        tmp = self._path(key).with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self._path(key))     # atomic: no torn reads
        except OSError as exc:
            self.log(f"[BATCH]: could not cache {key}: {exc}")

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    # ---- journal ----------------------------------------------------------

    def record(self, batch_id: str, model: str, endpoint: str, entries) -> None:
        """Note a submitted batch. Called right after create, before waiting."""
        row = {"batch_id": batch_id, "model": model, "endpoint": endpoint,
               "created": time.time(), "collected": False,
               "requests": [{"custom_id": e["custom_id"], "cache_key": e["cache_key"]}
                            for e in entries]}
        with self._lock:
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def rows(self):
        if not self.journal_path.exists():
            return []
        out = []
        for line in self.journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    def pending(self):
        """Journalled batches with at least one request not yet in the cache."""
        return [r for r in self.rows()
                if any(not self.has(q["cache_key"]) for q in r["requests"])]

    def paid_keys(self):
        """Keys already bought: sitting in a submitted batch, results not in yet.

        A batch is billed when it is created, not when it is collected. Until
        its results arrive those requests have no cached response, so they look
        exactly like requests that were never sent -- and a resumed run happily
        sends them again. That is how a retry loop pays twice and finishes
        nothing: the resent requests duplicate batches that are still in
        flight, and are billed again.

        Checked only after the response cache misses, so a request whose result
        HAS arrived is served from the cache and never consults this.
        """
        keys = set()
        for r in self.rows():
            if r.get("collected"):
                continue                     # its keys are in the cache already
            for q in r["requests"]:
                if not self.has(q["cache_key"]):
                    keys.add(q["cache_key"])
        return keys

    def mark_collected(self, batch_id: str) -> None:
        """Rewrite the journal with this batch marked done.

        The journal is small -- one line per batch -- so a rewrite costs
        nothing and keeps the file a plain readable record.
        """
        rows = self.rows()
        for r in rows:
            if r["batch_id"] == batch_id:
                r["collected"] = True
        tmp = self.journal_path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows),
                           encoding="utf-8")
            os.replace(tmp, self.journal_path)

"""Batch execution for OpenRouter, behind the synchronous client interface.

OpenRouter bills ":batch" model variants at half the interactive rate
(claude-opus-5: $2.50/$12.50 per M against $5/$25), but they are rejected by
/chat/completions and must go through /batches, which is asynchronous.

The pipeline is synchronous: every stage calls `responses.create()` for one item
and blocks, ITEM_WORKERS items at a time. Rather than fork every stage into a
collect-then-submit shape, this keeps that contract and moves the batching
underneath it: `create()` enqueues a request and blocks on a future, a flusher
thread submits whatever has accumulated once the queue goes quiet, and the
futures resolve together when the batch returns.

Self-consistency still works. Each item's reasoning paths stay sequential, so
the first path of every item queues and flushes as one batch, then the second
path of whichever items disagreed flushes as the next, and so on.

The one thing callers must change is ITEM_WORKERS: with four worker threads only
four requests are ever in flight, so batches would be four deep. Batch mode wants
it near the item count -- the threads are only ever blocked on a future.

Contract, established against the live API (it is not OpenAI's batch shape):
  POST /batches   body keys IN ORDER: endpoint, model, requests[{custom_id, body}]
  GET  /batches/{id}   404s for a few seconds after creation, then is consistent
  status: validating -> in_progress -> completed / failed / expired / cancelled
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future
from typing import Any, Dict, List, Optional

from config.batch_journal import BatchJournal

DEFAULT_ENDPOINT = "/v1/chat/completions"


def objectify(value):
    """Turn parsed JSON into attribute-access objects.

    `_wrap_response` reads results with getattr, so batch results -- which
    arrive as plain dicts -- have to look like SDK models before it sees them.
    """
    if isinstance(value, dict):
        return _Obj({k: objectify(v) for k, v in value.items()})
    if isinstance(value, list):
        return [objectify(v) for v in value]
    return value


class _Obj:
    __slots__ = ("_d",)

    def __init__(self, d):
        object.__setattr__(self, "_d", d)

    def __getattr__(self, name):
        try:
            return self._d[name]
        except KeyError:
            return None

    def get(self, name, default=None):
        return self._d.get(name, default)

    def __contains__(self, name):
        return name in self._d

    def __repr__(self):
        return f"_Obj({self._d!r})"


class BatchError(RuntimeError):
    """A batch job, or one request inside it, did not succeed.

    `status` carries the HTTP status when the failure came from a response, so
    callers can tell a transient upstream error from a permanent one without
    parsing the message.
    """

    def __init__(self, message, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class BatchQueue:
    """Collects requests, submits them as one job, resolves futures on return."""

    def __init__(self, api_key: str, base_url: str, *,
                 endpoint: str = DEFAULT_ENDPOINT,
                 flush_idle: float = 3.0,
                 max_size: int = 2000,
                 poll_interval: float = 20.0,
                 timeout: float = 86400.0,
                 headers: Optional[Dict[str, str]] = None,
                 journal: Optional[BatchJournal] = None,
                 resubmit_paid: bool = False,
                 log=print):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.flush_idle = flush_idle
        self.max_size = max_size
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.headers = dict(headers or {})
        self.log = log
        # Every submitted batch is recorded here, and every response it returns
        # is cached, so a run that stops waiting can be resumed without paying
        # again. See config/batch_journal.py.
        self.journal = journal if journal is not None else BatchJournal(log=log)
        self.reused = 0
        # Requests whose batch is still in flight are already paid for; sending
        # them again buys the same answer twice. Refused unless explicitly
        # allowed. Loaded once -- the set only ever shrinks as results land,
        # and a landed result is served from the cache before this is consulted.
        self.resubmit_paid = resubmit_paid
        self.blocked = 0
        self._paid: Optional[set] = None

        self._pending: List[Dict[str, Any]] = []
        self._cond = threading.Condition()
        self._counter = 0
        self._closed = False
        self._last_add = 0.0
        self._batches = 0
        self._worker = threading.Thread(target=self._run, name="batch-flusher",
                                        daemon=True)
        self._worker.start()

    # ---- public -----------------------------------------------------------

    def submit(self, body: Dict[str, Any]) -> Future:
        future: Future = Future()
        # A cached response means this exact request was already submitted and
        # paid for by an earlier run. The occurrence index in the key keeps the
        # k reasoning paths of one item distinct, so a resumed vote is the same
        # k opinions rather than one answer repeated.
        key = self.journal.next_key(body.get("model", ""), body)
        cached = self.journal.get(key)
        if cached is not None:
            self.reused += 1
            future.set_result(objectify(cached))
            return future

        if not self.resubmit_paid:
            if self._paid is None:
                self._paid = self.journal.paid_keys()
                if self._paid:
                    self.log(f"[BATCH]: {len(self._paid)} request(s) are in a "
                             f"batch that has not been collected; they will "
                             f"not be bought again")
            if key in self._paid:
                self.blocked += 1
                raise BatchError(
                    f"request {key} is already in a submitted batch and has "
                    f"been paid for, but its results are not in yet. Sending "
                    f"it again would buy the same answer twice. Collect first "
                    f"(`python tools/collect_batches.py --wait 3600`) and "
                    f"re-run; if the batch is stuck and you accept paying "
                    f"again, set BATCH_RESUBMIT_PAID=True.")

        with self._cond:
            if self._closed:
                raise BatchError("batch queue is closed")
            self._counter += 1
            self._pending.append({"custom_id": f"req-{self._counter}",
                                  "cache_key": key,
                                  "body": body, "future": future})
            self._last_add = time.time()
            self._cond.notify_all()
        return future

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def batches_submitted(self) -> int:
        return self._batches

    # ---- flusher ----------------------------------------------------------

    def _run(self):
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait(timeout=1.0)
                if self._closed and not self._pending:
                    return
                # Wait for the queue to go quiet. Worker threads enqueue at
                # slightly different moments; flushing on the first arrival
                # would send batches of one.
                while not self._closed:
                    quiet = time.time() - self._last_add
                    if quiet >= self.flush_idle or len(self._pending) >= self.max_size:
                        break
                    self._cond.wait(timeout=max(0.05, self.flush_idle - quiet))
                batch, self._pending = self._pending, []

            if batch:
                try:
                    self._process(batch)
                except Exception as exc:                    # noqa: BLE001
                    for entry in batch:
                        if not entry["future"].done():
                            entry["future"].set_exception(exc)

    def _process(self, batch: List[Dict[str, Any]]):
        self._batches += 1
        model = batch[0]["body"].get("model")
        self.log(f"[BATCH]: submitting {len(batch)} request(s) to {model}")

        created = self._post("/batches", self._payload(batch, model))
        batch_id = created.get("id")
        if not batch_id:
            raise BatchError(f"no batch id in create response: {created}")

        # Recorded BEFORE waiting: the job is billable from creation, so a
        # process killed mid-poll must still leave enough to collect it.
        self.journal.record(batch_id, model, self.endpoint, batch)

        results = self._await(batch_id, len(batch))
        by_id = {entry["custom_id"]: entry for entry in batch}
        seen = 0
        for item in results:
            entry = by_id.pop(item.get("custom_id"), None)
            if entry is None:
                continue
            seen += 1
            try:
                body = self._body_of(item)
                self.journal.put(entry["cache_key"], body)
                entry["future"].set_result(objectify(body))
            except Exception as exc:                        # noqa: BLE001
                entry["future"].set_exception(exc)
        for entry in by_id.values():
            entry["future"].set_exception(
                BatchError(f"batch {batch_id} returned no result for "
                           f"{entry['custom_id']}"))
        self.log(f"[BATCH]: batch {batch_id} resolved {seen}/{len(batch)} request(s)")
        if seen == len(batch):
            self.journal.mark_collected(batch_id)

    def _payload(self, batch, model):
        # Key order matters: the API rejects `requests` before `endpoint`/`model`.
        payload: Dict[str, Any] = {}
        payload["endpoint"] = self.endpoint
        payload["model"] = model
        payload["requests"] = [{"custom_id": e["custom_id"], "body": e["body"]}
                               for e in batch]
        return payload

    def _await(self, batch_id: str, expected: int) -> List[Dict[str, Any]]:
        start = time.time()
        # The job is not immediately retrievable after creation.
        grace = 60.0
        last_status = None
        poll_errors = 0
        while True:
            try:
                job = self._get(f"/batches/{batch_id}")
                poll_errors = 0
            except BatchError as exc:
                # A failed poll says nothing about the job, which is running
                # server-side and already paid for. Abandoning it on one bad
                # response would throw that away -- so keep polling through
                # transient upstream errors, and through the window after
                # creation when the job is not yet retrievable.
                if exc.status == 404 and time.time() - start < grace:
                    time.sleep(2.0)
                    continue
                poll_errors += 1
                transient = exc.status in (408, 429, 500, 502, 503, 504) or exc.status is None
                if not transient or poll_errors > 20:
                    raise
                delay = min(2 ** poll_errors, 60)
                self.log(f"[BATCH]: poll of {batch_id} failed "
                         f"(HTTP {exc.status}); retry {poll_errors}/20 in {delay}s")
                time.sleep(delay)
                continue

            status = job.get("status")
            if status != last_status:
                self.log(f"[BATCH]: {batch_id} {status} "
                         f"{job.get('request_counts') or ''}")
                last_status = status

            if status in ("completed", "ended"):
                return self._results_of(job, batch_id)
            if status in ("failed", "expired", "cancelled", "canceled"):
                raise BatchError(f"batch {batch_id} {status}: {job.get('error')}")

            if time.time() - start > self.timeout:
                raise BatchError(
                    f"batch {batch_id} still {status} after {self.timeout:.0f}s; "
                    f"the job continues server-side -- collect it later with "
                    f"`python tools/collect_batches.py`, then re-run to reuse "
                    f"the results")
            time.sleep(self.poll_interval)

    def _results_of(self, job, batch_id) -> List[Dict[str, Any]]:
        results = job.get("results")
        if isinstance(results, list):
            return results
        if isinstance(results, str) and results.startswith("http"):
            return self._read_jsonl(results)
        for key in ("results_url", "output_file_id"):
            ref = job.get(key)
            if isinstance(ref, str) and ref.startswith("http"):
                return self._read_jsonl(ref)
            if ref:
                raw = self._get_raw(f"/files/{ref}/content")
                return [json.loads(line) for line in raw.splitlines() if line.strip()]
        raise BatchError(f"batch {batch_id} completed with no results field: "
                         f"{list(job)}")

    def _body_of(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """One batch result item -> the PLAIN response body it carries.

        Kept plain rather than objectified so the same value can be written to
        the response cache as JSON and rebuilt by a later run.

        Two shapes are accepted: OpenAI's {response: {status_code, body}} and
        Anthropic's {result: {type, message}}. Which one arrives depends on the
        adapter OpenRouter routes through, and it is cheaper to accept both than
        to depend on that.
        """
        if "response" in item:
            response = item["response"] or {}
            code = response.get("status_code", 200)
            body = response.get("body") or {}
            if code and int(code) >= 400:
                raise BatchError(f"request {item.get('custom_id')} failed "
                                 f"({code}): {str(body)[:300]}")
            return body

        result = item.get("result") or {}
        kind = result.get("type")
        if kind in (None, "succeeded", "success"):
            return result.get("message") or result.get("body") or result
        raise BatchError(f"request {item.get('custom_id')} {kind}: "
                         f"{str(result.get('error') or result)[:300]}")

    def _response_of(self, item: Dict[str, Any]):
        return objectify(self._body_of(item))

    # ---- http -------------------------------------------------------------

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json", **self.headers}

    def _post(self, path, body):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data, method="POST",
                                     headers=self._headers())
        return self._send(req)

    def _get(self, path):
        req = urllib.request.Request(self.base_url + path, headers=self._headers())
        return self._send(req)

    def _get_raw(self, path):
        req = urllib.request.Request(self.base_url + path, headers=self._headers())
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read().decode("utf-8", "replace")

    def _read_jsonl(self, url):
        req = urllib.request.Request(url, headers=self._headers())
        with urllib.request.urlopen(req, timeout=300) as r:
            text = r.read().decode("utf-8", "replace")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def _send(self, req):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            raise BatchError(f"{e.code} from {req.full_url}: {detail}",
                             status=e.code) from None
        except urllib.error.URLError as e:
            raise BatchError(f"network error calling {req.full_url}: {e}") from None


class BatchingResponses:
    """`responses.create()` that routes through a BatchQueue.

    Mirrors providers._Responses so stages cannot tell the difference: same
    arguments, same wrapped return value, same exceptions on failure.
    """

    def __init__(self, client, queue: BatchQueue, max_tokens: int = 32000):
        from config.providers import _Responses

        self._client = client
        self._queue = queue
        self.max_tokens = max_tokens
        # Reused rather than reimplemented: flattening turns the Responses-API
        # content parts stages build -- including input_file parts, which have
        # to be resolved to inlined text -- into a chat message string. Two
        # copies of that would drift.
        self._shape = _Responses(client)

    def create(self, model: str, input, instructions: Optional[str] = None,
               reasoning: Optional[dict] = None, **kwargs):
        from config.providers import _wrap_response

        cache = (self._client.cache_control()
                 if getattr(self._client, "cache_prompts", False) else None)

        messages = []
        if instructions:
            # Batch rounds are usually further apart than the 5-minute default
            # lifetime, so caching only pays here with PROMPT_CACHE_TTL="1h".
            # At 5m the entry is written, expires, and is written again.
            if cache:
                messages.append({"role": "system", "content": [
                    {"type": "text", "text": instructions, "cache_control": cache}]})
            else:
                messages.append({"role": "system", "content": instructions})
        if isinstance(input, str):
            messages.append({"role": "user", "content": input})
        else:
            for message in input:
                if isinstance(message, dict):
                    role = message.get("role", "user")
                    content = message.get("content", "")
                else:
                    role = getattr(message, "role", "user")
                    content = getattr(message, "content", "")
                messages.append({"role": role,
                                 "content": self._shape._flatten_content(content)})

        # Second breakpoint on the last user block: an item's reasoning paths
        # resend the retrieved context byte-for-byte, and in batch they land in
        # the same job, so the first read is warm.
        if (cache and getattr(self._client, "cache_scope", "system") == "system+context"
                and messages):
            last = messages[-1]
            if isinstance(last.get("content"), str) and last["content"]:
                last["content"] = [{"type": "text", "text": last["content"],
                                    "cache_control": cache}]

        body: Dict[str, Any] = {"model": model, "messages": messages}
        # Anthropic-backed batch requires an explicit cap, and reasoning tokens
        # count against it -- too low truncates the reply and loses the verdict.
        body["max_tokens"] = kwargs.pop("max_tokens", self.max_tokens)

        if reasoning is not None:
            effort = reasoning.get("effort")
            body["reasoning"] = {"effort": effort} if effort else {"enabled": False}
        for key, value in (self._client.extra_body or {}).items():
            body.setdefault(key, value)
        body.update(kwargs)

        future = self._queue.submit(body)
        completion = future.result()
        error = getattr(completion, "error", None)
        if error and not getattr(completion, "choices", None):
            raise BatchError(f"OpenRouter returned an error: {error}")
        return _wrap_response(completion)

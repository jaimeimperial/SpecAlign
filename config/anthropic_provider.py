"""Anthropic (Claude) provider, used when PROVIDER="anthropic".

Calls Claude through the official `anthropic` SDK and adapts the result to the
Responses-API shape stages.py reads (`output_text`, `output[*].summary`,
`usage.output_tokens_details.reasoning_tokens`). Reference documents go through
the same in-process chunking and retrieval as OpenRouter (LocalRAGClient), so the
pipeline is RAG-only on this provider too.

Kept out of providers.py so the openai/openrouter paths never import the
anthropic SDK.
"""
from typing import Any, Optional

import anthropic

from config.providers import LocalRAGClient, _Responses, _Shim

# Server-side refusal fallbacks. The scalar "default" form and the array form
# are gated by different beta headers, and pairing either header with the other
# form is a 400.
FALLBACK_BETA_DEFAULT = "server-side-fallback-2026-07-01"
FALLBACK_BETA_ARRAY = "server-side-fallback-2026-06-01"

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# Current models reject sampling parameters with a 400.
_SAMPLING_PARAMS = ("temperature", "top_p", "top_k")


def effort_for(requested: Optional[str]) -> str:
    """Map the pipeline's reasoning strength onto Claude's `output_config.effort`.

    Callers pass {"effort": None} to mean "no reasoning" (summaries, refinement,
    evidence extraction). That maps to "low" rather than disabling thinking: on
    Claude Opus 5, disabled thinking can leak internal tags into the visible
    reply, and the verdict parser regex-searches that reply for a 0/1/2 digit.
    Low effort cuts the cost without that failure mode.
    """
    if not requested:
        return "low"
    level = str(requested).strip().lower()
    if level in ("minimal", "none"):
        return "low"
    if level not in EFFORT_LEVELS:
        raise ValueError(
            f"Unsupported REASONING_STRENGTH '{requested}' for Anthropic; "
            f"use one of {', '.join(EFFORT_LEVELS)}."
        )
    return level


def wrap_message(message) -> _Shim:
    """Wrap a Claude Message in the Responses-API shape stages.py reads."""
    text_parts, thinking_parts = [], []
    fell_back = False
    for block in getattr(message, "content", None) or []:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text_parts.append(block.text)
        elif block_type == "thinking" and getattr(block, "thinking", ""):
            thinking_parts.append(block.thinking)
        elif block_type == "fallback":
            fell_back = True

    usage = getattr(message, "usage", None)
    # A sticky follow-up served by the fallback model carries no fallback block;
    # usage.iterations is what records it.
    iterations = getattr(usage, "iterations", None) or []
    if any(getattr(entry, "type", None) == "fallback_message" for entry in iterations):
        fell_back = True

    output_text = "".join(text_parts)
    stop_reason = getattr(message, "stop_reason", None)

    if stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        print(f"[WARNING]: Claude declined the request (refusal, category={category}); "
              "treating the reply as empty")
        # Any partial output before a mid-stream refusal is not a complete answer.
        output_text = ""
    elif stop_reason == "max_tokens":
        print("[WARNING]: Claude hit ANTHROPIC_MAX_TOKENS before finishing; "
              "raise it if replies come back empty or cut off")

    if fell_back:
        # Worth surfacing in an experiment: the verdict came from a different model.
        print(f"[INFO]: request was served by fallback model {getattr(message, 'model', None)}")

    reasoning = "\n".join(thinking_parts)
    output = []
    if reasoning:
        output.append(_Shim(type="reasoning", summary=[reasoning], content=None))
    output.append(_Shim(
        type="message",
        summary=None,
        role="assistant",
        content=[_Shim(type="output_text", text=output_text)],
    ))

    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    details = getattr(usage, "output_tokens_details", None)
    thinking_tokens = (getattr(details, "thinking_tokens", 0) or 0) if details else 0

    return _Shim(
        id=getattr(message, "id", None),
        model=getattr(message, "model", None),
        output_text=output_text,
        output=output,
        stop_reason=stop_reason,
        fell_back=fell_back,
        usage=_Shim(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            output_tokens_details=_Shim(reasoning_tokens=thinking_tokens),
            input_tokens_details=_Shim(
                cached_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0),
        ),
        raw=message,
    )


class _AnthropicResponses(_Responses):
    """Translates Responses-API calls into Claude Messages API calls."""

    def create(self, model: str, input, instructions: Optional[str] = None,
               reasoning: Optional[dict] = None, **kwargs):
        for name in _SAMPLING_PARAMS:
            kwargs.pop(name, None)

        system_parts = [instructions] if instructions else []
        messages = []
        items = [{"role": "user", "content": input}] if isinstance(input, str) else input
        for message in items:
            if isinstance(message, dict):
                role = message.get("role", "user")
                content = message.get("content", "")
            else:
                role = getattr(message, "role", "user")
                content = getattr(message, "content", "")
            text = self._flatten_content(content)
            if role in ("system", "developer"):
                system_parts.append(text)
                continue
            messages.append({"role": "assistant" if role == "assistant" else "user",
                             "content": text})

        params: dict = {
            "model": model,
            "max_tokens": self._client.max_tokens,
            "messages": messages,
        }
        if system_parts:
            params["system"] = "\n\n".join(part for part in system_parts if part)

        # Haiku 4.5 takes neither adaptive thinking nor effort.
        if not model.startswith("claude-haiku"):
            # "summarized" makes the reasoning readable. The default on current
            # models returns empty thinking text, which would leave the reasoning
            # traces the inconsistency analysis reads blank. Billing is the same.
            params["thinking"] = {"type": "adaptive", "display": "summarized"}
            requested = reasoning.get("effort") if reasoning else None
            params["output_config"] = {"effort": effort_for(requested)}

        fallbacks = self._client.fallbacks
        if fallbacks:
            params["fallbacks"] = fallbacks
            params["betas"] = [FALLBACK_BETA_DEFAULT if fallbacks == "default"
                               else FALLBACK_BETA_ARRAY]

        params.update(kwargs)

        # Always stream. The SDK refuses a non-streaming request whose max_tokens
        # is large enough that the call could exceed 10 minutes -- 32000 is over
        # that line -- and streaming also avoids HTTP timeouts while Claude
        # thinks. The final message is the same object either way.
        #
        # Retry dropped streams here. The SDK's own retries cover failures before
        # the response starts, but once a stream is open a mid-flight disconnect
        # surfaces as httpx2.RemoteProtocolError and is not retried, so one such
        # drop would end a whole design mid-run. Genuine request errors
        # (bad model, auth, invalid parameters) are not in this list and still
        # fail immediately.
        import time

        import random

        transient = [anthropic.APIConnectionError, anthropic.APITimeoutError,
                     anthropic.InternalServerError]
        try:
            import httpx2
            transient += [httpx2.RemoteProtocolError, httpx2.ReadError,
                          httpx2.ConnectError]
        except ImportError:
            pass
        transient = tuple(transient)

        # Statuses worth trying again: capacity and rate limiting, not client
        # error. 529 "overloaded_error" is the important one -- this SDK raises
        # it as a bare APIStatusError rather than InternalServerError, so the
        # class list above never caught it, and a single 529 was enough to end a
        # design mid-run. A 400 (invalid request, exhausted credit) is not here:
        # retrying it only wastes time on an error that will not clear.
        retry_statuses = {408, 409, 425, 429, 500, 502, 503, 504, 529}

        def is_transient(exc):
            if isinstance(exc, transient):
                return True
            status = getattr(exc, "status_code", None)
            if status in retry_statuses:
                return True
            # Some gateways report overload with a non-5xx status; trust the
            # error body's own type when it says so.
            body = getattr(exc, "body", None)
            if isinstance(body, dict):
                kind = (body.get("error") or {}).get("type")
                if kind in ("overloaded_error", "rate_limit_error", "api_error"):
                    return True
            return False

        def retry_after(exc, fallback):
            """Honour Retry-After when the server sends one."""
            response = getattr(exc, "response", None)
            header = getattr(response, "headers", {}) or {}
            for key in ("retry-after", "Retry-After"):
                if key in header:
                    try:
                        return max(float(header[key]), fallback)
                    except (TypeError, ValueError):
                        break
            return fallback

        attempts = int(getattr(self._client, "stream_attempts", 0) or 6)
        for attempt in range(attempts):
            try:
                with self._client.raw.beta.messages.stream(**params) as stream:
                    return wrap_message(stream.get_final_message())
            except Exception as exc:
                if not is_transient(exc) or attempt == attempts - 1:
                    raise
                # Exponential backoff with jitter, capped: ITEM_WORKERS threads
                # all retrying in lockstep would re-hit an overloaded endpoint
                # together and fail again.
                delay = min(2 ** attempt, 60) + random.uniform(0, 1.5)
                delay = min(retry_after(exc, delay), 120)
                print(f"[WARNING]: stream failed ({type(exc).__name__}"
                      f"{f' {exc.status_code}' if getattr(exc, 'status_code', None) else ''}); "
                      f"retry {attempt + 1}/{attempts - 1} in {delay:.1f}s")
                time.sleep(delay)


def check_brotli_compatible() -> None:
    """Fail fast when the installed Brotli is too old for the anthropic SDK.

    anthropic 1.x sends requests through httpx2, which decodes Brotli-compressed
    responses with `process(data, output_buffer_limit=...)`. Brotli before 1.2.0
    (1.0.9 ships with Anaconda) rejects that keyword, and the SDK reports the
    resulting TypeError as a generic "Connection error" after the API has already
    answered -- which looks like a network problem and is not one.

    Mirrors httpx2's own selection: `brotli` first, then `brotlicffi`, and the
    `decompress` method when present, otherwise `process`.
    """
    try:
        import brotli
    except ImportError:
        try:
            import brotlicffi as brotli
        except ImportError:
            return  # no Brotli: httpx2 does not request Brotli-compressed responses

    decompressor = brotli.Decompressor()
    if hasattr(decompressor, "decompress"):
        decompress = decompressor.decompress
    else:
        decompress = decompressor.process

    try:
        decompress(b"", output_buffer_limit=1)
    except TypeError:
        version = getattr(brotli, "__version__", "unknown")
        raise RuntimeError(
            f"Installed Brotli ({version}) is too old for the anthropic SDK: httpx2 "
            "decodes compressed responses with output_buffer_limit=..., which this "
            "version rejects, so every request would fail with 'Connection error'. "
            "Upgrade with: pip install -U \"Brotli>=1.2.0\""
        ) from None
    except Exception:
        pass  # the keyword was accepted; anything else is not a signature problem


class AnthropicClient(LocalRAGClient):
    """OpenAI-shaped client backed by the Claude API plus local files and RAG."""

    def __init__(
        self,
        api_key: str,
        max_tokens: int = 16000,
        fallbacks: Any = "default",
        max_retries: int = 5,
        **local_rag: Any,
    ):
        check_brotli_compatible()
        super().__init__(**local_rag)
        # The SDK retries 408/409/429/5xx and connection errors itself. Parallel
        # items make 429s more likely, hence more retries than the default 2.
        self.raw = anthropic.Anthropic(api_key=api_key, max_retries=max_retries)
        # Attempts for the streaming retry loop, which covers what the SDK's own
        # retries cannot: failures after a stream has opened, and 529s this SDK
        # surfaces as a bare APIStatusError.
        self.stream_attempts = max(max_retries + 1, 3)
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self.responses = _AnthropicResponses(self)

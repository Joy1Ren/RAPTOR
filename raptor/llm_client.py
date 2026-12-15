"""The LLM client interface the agents use, and `RoutedClient`, its default."""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any, Protocol

from openai import APIError, RateLimitError

from raptor import routing
from raptor.pricing import token_cost

RATE_LIMIT_RETRIES = 6


class LLMClient(Protocol):
    def generate(self, system: str, messages: list[dict]) -> Any: ...


# {placeholder: value} filled into every plan-operator LLM call (see set_prompt_fill).
_PROMPT_FILL: dict[str, str] = {}


def set_prompt_fill(values: dict[str, str]) -> None:
    """Fill these placeholders in every plan-operator LLM call (e.g. SummHay's [N_insights])."""
    _PROMPT_FILL.clear()
    _PROMPT_FILL.update(values)


def fill_prompt(messages: list[dict], values: dict[str, str]) -> list[dict]:
    """`messages` with each placeholder in their text replaced by its value."""
    def fill(text: str) -> str:
        for token, value in values.items():
            text = text.replace(token, value)
        return text

    filled = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            content = fill(content)
        elif isinstance(content, list):
            content = [{**part, "text": fill(part["text"])} if isinstance(part.get("text"), str) else part
                       for part in content]
        filled.append({**message, "content": content})
    return filled


def retry_on_rate_limit(call, rate_limit_errors):
    """`call()`, retried on a 429 after 4·2^n s (capped at 120 s), at most RATE_LIMIT_RETRIES
    times."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return call()
        except rate_limit_errors as e:
            routing.exit_if_out_of_quota(e)
            if attempt == RATE_LIMIT_RETRIES:
                raise
            time.sleep(min(4 * 2**attempt, 120))


def patch_litellm_routing() -> None:
    """Route every litellm call through routing.py and quiet litellm's banners."""
    import litellm as _litellm

    _litellm.suppress_debug_info = True
    _litellm.drop_params = True  # OpenRouter rejects reasoning_effort for Google models
    if getattr(_litellm, "_raptor_routing_patched", False):
        return
    _orig_completion = _litellm.completion

    def _routed_completion(model, **kwargs):
        if _PROMPT_FILL and "messages" in kwargs:
            kwargs["messages"] = fill_prompt(kwargs["messages"], _PROMPT_FILL)
        # pz turns any exception into an empty answer without retrying, and litellm retries without
        # waiting, so 429s get exponential backoff here.
        kwargs.setdefault("num_retries", 3)
        routed_model, kwargs = routing.litellm_call(model, kwargs)
        response = retry_on_rate_limit(
            lambda: _orig_completion(model=routed_model, **kwargs), _litellm.RateLimitError)
        # An empty reply would make pz drop the call's usage; as "" it is costed, then fails to
        # parse.
        if response.choices and response.choices[0].message.content is None:
            response.choices[0].message.content = ""
            logging.getLogger("palimpzest").error(
                f"{model} replied with no text (finish_reason={response.choices[0].finish_reason!r})")
        return response

    _litellm.completion = _routed_completion
    _litellm._raptor_routing_patched = True


# Deadline for one OpenRouter request; keep-alive bytes would otherwise let a silent model hang
# forever.
REQUEST_TIMEOUT_S = 300
REQUEST_RETRIES = 2
# Retryable errors arriving inside an open stream, where the SDK's retries no longer apply.
TRANSIENT_STREAM_ERRORS = ("rate_limit_exceeded", "server_error")


class RoutedClient:
    """`LLMClient` over the openai SDK, sent to the API routing.py picks for `model`.
    `reasoning_summary=True` uses OpenAI's Responses API to get a reasoning summary."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        reasoning_effort: str | None = None,  # "minimal" | "low" | "medium" | "high"
        reasoning_summary: bool = False,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.reasoning_effort = reasoning_effort
        self.total_cost_usd = 0.0
        self._direct = routing.is_direct(model)
        self._use_responses = self._direct and reasoning_summary
        self._api_model, base_url, routed_key = routing.endpoint(model)
        # Slightly longer than the deadline, so the deadline fires first.
        self._client = OpenAI(base_url=base_url, api_key=api_key or routed_key, timeout=REQUEST_TIMEOUT_S + 5)

    def _cost_usd(self, resp: Any) -> float:
        usage = resp.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return token_cost(
            self.model,
            usage.prompt_tokens,
            usage.completion_tokens,
            cached_tokens=getattr(details, "cached_tokens", 0) or 0,
        )

    def generate(self, system: str, messages: list[dict],
                 response_format: dict | None = None) -> tuple[str, str | None, dict[str, Any]]:
        """`response_format` is passed to the API as is, e.g. a strict JSON schema."""
        if self._use_responses and response_format:
            raise ValueError("response_format is not supported with reasoning_summary=True")
        # An empty system prompt sends none, for callers reproducing a user-only prompt.
        msgs = [{"role": "system", "content": system}, *messages] if system else list(messages)
        extra_body: dict = {}
        if self._direct:
            if self.reasoning_effort:
                extra_body["reasoning_effort"] = self.reasoning_effort
        else:
            if self.reasoning_effort:
                extra_body["reasoning"] = {"effort": self.reasoning_effort}
            # Unpinned, OpenRouter sometimes routes gpt-6.1-sol to a provider that never answers.
            if self.model.startswith("openai/"):
                extra_body["provider"] = {"order": ["openai"], "allow_fallbacks": False}
        for attempt in range(REQUEST_RETRIES + 1):
            try:
                content, reasoning, usage = self._stream_once(msgs, extra_body, response_format)
                break
            except RateLimitError as e:
                routing.exit_if_out_of_quota(e)
                raise
            except TimeoutError:
                if attempt == REQUEST_RETRIES:
                    raise
                print(f"[RoutedClient] {self.model}: no answer within {REQUEST_TIMEOUT_S}s, "
                      f"retrying ({attempt + 1}/{REQUEST_RETRIES})", flush=True)
            except APIError as e:
                # A streamed error keeps its code out of its message.
                routing.exit_if_out_of_quota(f"{e.code}: {e}")
                if not self._use_responses or e.code not in TRANSIENT_STREAM_ERRORS or attempt == REQUEST_RETRIES:
                    raise
                print(f"[RoutedClient] {self.model}: {e.code}: {e}, "
                      f"retrying ({attempt + 1}/{REQUEST_RETRIES})", flush=True)
                time.sleep(4 * 2**attempt)
        cost_usd = self._cost_usd(SimpleNamespace(usage=usage))
        self.total_cost_usd += cost_usd
        details = getattr(usage, "prompt_tokens_details", None)
        return content, reasoning, {
            "cost_usd": cost_usd,
            "prompt_tokens": usage.prompt_tokens,
            "cached_tokens": getattr(details, "cached_tokens", 0) or 0,
            "completion_tokens": usage.completion_tokens,
        }

    def _stream_once(self, msgs: list[dict], extra_body: dict,
                     response_format: dict | None = None) -> tuple[str, str | None, Any]:
        """One streamed request, closed from a timer if it outlives REQUEST_TIMEOUT_S, since the SDK
        silently skips keep-alive bytes. No temperature is sent."""
        if self._use_responses:
            stream = self._client.responses.create(
                model=self._api_model,
                input=msgs,
                reasoning={"summary": "auto",
                           **({"effort": self.reasoning_effort} if self.reasoning_effort else {})},
                store=False,   # on by default here, unlike Chat Completions
                stream=True,
            )
        else:
            stream = self._client.chat.completions.create(
                model=self._api_model,
                messages=msgs,
                extra_body=extra_body or None,
                stream=True,
                stream_options={"include_usage": True},
                **({"response_format": response_format} if response_format else {}),
            )
        read = self._read_responses if self._use_responses else self._read_chat
        timed_out = threading.Event()

        def abandon():
            timed_out.set()
            stream.close()

        timer = threading.Timer(REQUEST_TIMEOUT_S, abandon)
        timer.start()
        try:
            content, reasoning, usage = read(stream)
        except Exception:
            if timed_out.is_set():
                raise TimeoutError(f"{self.model}: no answer within {REQUEST_TIMEOUT_S}s") from None
            raise
        finally:
            timer.cancel()
            stream.close()
        if timed_out.is_set():
            raise TimeoutError(f"{self.model}: no answer within {REQUEST_TIMEOUT_S}s")
        if usage is None:
            raise RuntimeError(f"{self.model}: stream ended without usage")
        return content, reasoning, usage

    @staticmethod
    def _read_chat(stream: Any) -> tuple[str, str | None, Any]:
        content, reasoning, usage = [], [], None
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            if chunk.choices:
                delta = chunk.choices[0].delta
                content.append(delta.content or "")
                reasoning.append((getattr(delta, "model_extra", None) or {}).get("reasoning") or "")
        return "".join(content), "".join(reasoning) or None, usage

    @staticmethod
    def _read_responses(stream: Any) -> tuple[str, str | None, Any]:
        """A Responses API stream, with its usage under Chat Completions' names. A summary comes in
        parts, each sent whole in its own event."""
        content, summary, usage = [], [], None
        for event in stream:
            if event.type == "response.output_text.delta":
                content.append(event.delta)
            elif event.type == "response.reasoning_summary_text.done":
                summary.append(event.text)
            elif event.type in ("response.completed", "response.incomplete"):
                if u := event.response.usage:
                    usage = SimpleNamespace(prompt_tokens=u.input_tokens, completion_tokens=u.output_tokens,
                                            prompt_tokens_details=u.input_tokens_details)
            elif event.type in ("response.failed", "error"):
                error = event.response.error if event.type == "response.failed" else event
                raise APIError(getattr(error, "message", None) or "the response failed",
                               request=stream.response.request,
                               body={"code": getattr(error, "code", None)})
        return "".join(content), "\n\n".join(summary) or None, usage

from __future__ import annotations

import os
import sys

import litellm

OPENROUTER = ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")
# provider -> (environment variable holding its key, OpenAI-compatible base URL)
DIRECT = {
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
}

# OpenAI rejects these on a reasoning model; OpenRouter silently dropped them.
_OPENAI_REASONING_UNSUPPORTED = (
    "temperature", "top_p", "logprobs", "top_logprobs", "presence_penalty", "frequency_penalty", "logit_bias",
)


def _split(model: str) -> tuple[str, str, str]:
    model = model.removeprefix("openrouter/")
    provider, _, name = model.partition("/")
    return model, provider, name


def is_direct(model: str) -> bool:
    return _split(model)[1] in DIRECT


def check_keys() -> None:
    """Fail now if a key in the table is unset: otherwise every call on that route fails, and pz
    turns each failure into an empty answer."""
    missing = [env for env, _ in (OPENROUTER, *DIRECT.values()) if not os.environ.get(env)]
    if missing:
        sys.exit(f"Not set in the environment: {', '.join(missing)}")


def endpoint(model: str) -> tuple[str, str, str]:
    """(model name as its API knows it, base URL, API key) for an OpenAI-compatible client."""
    model, provider, name = _split(model)
    env, base_url = DIRECT.get(provider, OPENROUTER)
    return (name if provider in DIRECT else model), base_url, os.environ[env]


def _is_reasoning(name: str) -> bool:
    return litellm.model_cost.get(name, {}).get("supports_reasoning", True)


def litellm_call(model: str, kwargs: dict, effort: str | None = None) -> tuple[str, dict]:
    """The model string and kwargs for litellm.completion that send `model` down its route at
    reasoning `effort` (a `reasoning_effort` in kwargs takes precedence)."""
    name, base_url, api_key = endpoint(model)
    kwargs = {**kwargs, "api_base": base_url, "api_key": api_key}
    effort = kwargs.pop("reasoning_effort", None) or effort
    extra_body = dict(kwargs.get("extra_body") or {})
    if not is_direct(model):
        # litellm silently drops `reasoning_effort` for OpenRouter's Google and Anthropic models;
        # OpenRouter's own `reasoning` field reaches every provider.
        if effort:
            extra_body["reasoning"] = {"effort": effort}
        model = "openrouter/" + name
    else:
        if _is_reasoning(name):
            for param in _OPENAI_REASONING_UNSUPPORTED:
                kwargs.pop(param, None)
            if "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            # In the body: litellm drops `reasoning_effort` for gpt-6 models.
            if effort:
                extra_body["reasoning_effort"] = effort
        # OpenAI rejects function tools with a reasoning effort on /v1/chat/completions; litellm's
        # "responses/" prefix routes them to /v1/responses.
        if effort and _is_reasoning(name) and kwargs.get("tools"):
            model = "openai/responses/" + name
        else:
            model = "openai/" + name
    if extra_body:
        kwargs["extra_body"] = extra_body
    return model, kwargs


def exit_if_out_of_quota(error: object) -> None:
    """Exit the process on OpenAI's exhausted-balance 429, which would otherwise be retried and
    scored as wrong answers. os._exit, since worker threads swallow exceptions."""
    cause = error
    while cause is not None:
        if "insufficient_quota" in str(cause):
            print(f"\nOut of OpenAI credits (insufficient_quota), exiting:\n{cause}", file=sys.stderr, flush=True)
            os._exit(1)
        cause = getattr(cause, "__cause__", None) or getattr(cause, "__context__", None)

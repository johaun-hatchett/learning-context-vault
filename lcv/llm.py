from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import anthropic
from openai import OpenAI as Client
from openai import NOT_GIVEN


def extract_json(text: str) -> Dict[str, Any] | None:
    """Extract JSON object from text, handling nested braces.

    Args:
        text: Text that may contain a JSON object

    Returns:
        Parsed JSON dict or None if extraction fails
    """
    # First, try to find JSON code blocks
    code_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find JSON object by matching braces (handles nested objects)
    brace_count = 0
    start_idx = -1

    for i, char in enumerate(text):
        if char == '{':
            if brace_count == 0:
                start_idx = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_idx != -1:
                try:
                    json_str = text[start_idx:i+1]
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # Continue searching
                    start_idx = -1

    # If no JSON found, try parsing the whole text
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


@dataclass
class LLMConfig:
    """Model id plus optional routing / decoding settings.

    Passed into ``estimate_policies`` and similar entry points; the runnable
    :class:`LLM` is created internally via :func:`llm_factory`.
    """

    model: str
    instructions: Optional[str] = None
    reasoning_effort: Optional[str] = None
    name: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None


class LLM(ABC):
    """Runnable model built from an :class:`LLMConfig`: :class:`GPT`, :class:`Gemini`, or
    :class:`Claude`. ``run`` returns the response text and sets ``last_usage``."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.name = config.name or "agent"
        self.model = config.model
        self.reasoning_effort = config.reasoning_effort
        self.instructions = config.instructions
        self.last_usage: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        return f"{''.join(x.title() for x in self.name.split('_'))}(model={self.config.model})"

    @abstractmethod
    def run(
        self,
        prompt: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str: ...

    @classmethod
    def from_config(cls, config: LLMConfig) -> "LLM":
        return cls(config)


class _ChatCompletions(LLM):
    """OpenAI-compatible ``chat.completions.create`` call; subclasses pick the key and
    ``base_url`` (Gemini serves the same API from its own endpoint)."""

    BASE_URL: Optional[str] = None

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self.client = Client(
            api_key=self._api_key(),
            base_url=self.BASE_URL,
        )

    @abstractmethod
    def _api_key(self) -> Optional[str]: ...

    @staticmethod
    def _usage_to_dict(usage: Any) -> Optional[Dict[str, Any]]:
        if usage is None:
            return None
        if hasattr(usage, "model_dump"):
            data = usage.model_dump(exclude_none=True)
            return dict(data) if data else None
        out: Dict[str, Any] = {}
        for key in ("total_tokens", "prompt_tokens", "completion_tokens"):
            value = getattr(usage, key, None)
            if value is not None:
                out[key] = value
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            if hasattr(details, "model_dump"):
                out["completion_tokens_details"] = details.model_dump(exclude_none=True)
            else:
                reasoning = getattr(details, "reasoning_tokens", None)
                if reasoning is not None:
                    out["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        return out or None

    def run(
        self,
        prompt: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        messages = []
        if self.instructions:
            messages.append({"role": "system", "content": self.instructions})

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": prompt})

        self.last_usage = None
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    reasoning_effort=self.reasoning_effort or NOT_GIVEN,
                    messages=messages,
                )
                self.last_usage = self._usage_to_dict(getattr(response, "usage", None))
                return response.choices[0].message.content.strip()
            except Exception as e:  # pragma: no cover
                last_err = e
                time.sleep(min(2**attempt, 15))

        assert last_err is not None
        raise last_err


class GPT(_ChatCompletions):
    """OpenAI models through the OpenAI SDK."""

    def _api_key(self) -> Optional[str]:
        return self.config.openai_api_key or os.getenv("OPENAI_API_KEY")


class Gemini(_ChatCompletions):
    """Gemini models through Google's OpenAI-compatible endpoint."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    def _api_key(self) -> Optional[str]:
        return self.config.gemini_api_key or os.getenv("GEMINI_API_KEY")


class Claude(LLM):
    """Claude models through the Anthropic SDK's Messages API.

    ``reasoning_effort`` maps to ``output_config.effort`` (``low`` / ``medium`` / ``high`` /
    ``xhigh`` / ``max``); left unset, the model's own default applies. Thinking is not
    configured, so current models run adaptive thinking. Transient errors (429, 5xx,
    connection) are retried by the SDK; a refusal raises instead of returning empty text.
    """

    EFFORTS = ("low", "medium", "high", "xhigh", "max")
    MAX_TOKENS = 16000

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        if config.reasoning_effort is not None and config.reasoning_effort not in self.EFFORTS:
            raise ValueError(
                f"reasoning_effort={config.reasoning_effort!r} isn't a Claude effort level; "
                f"expected one of {self.EFFORTS}"
            )

        self.client = anthropic.Anthropic(
            api_key=config.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY"),
            max_retries=4,
        )

    @staticmethod
    def _usage_to_dict(usage: Any) -> Optional[Dict[str, Any]]:
        """Anthropic usage, plus the OpenAI-style token keys the trial logs read."""
        if usage is None:
            return None
        out: Dict[str, Any] = dict(usage.model_dump(exclude_none=True))
        prompt = sum(
            out.get(key) or 0
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        completion = out.get("output_tokens") or 0  # includes thinking tokens
        out.update(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        )
        thinking = (out.get("output_tokens_details") or {}).get("thinking_tokens")
        if thinking is not None:
            out["reasoning_tokens"] = thinking
        return out

    def run(
        self,
        prompt: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        messages: List[Dict[str, str]] = list(history or [])
        messages.append({"role": "user", "content": prompt})

        kwargs: Dict[str, Any] = {}
        if self.instructions:
            kwargs["system"] = self.instructions
        if self.reasoning_effort:
            kwargs["output_config"] = {"effort": self.reasoning_effort}

        self.last_usage = None
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.MAX_TOKENS,
            messages=messages,
            **kwargs,
        )
        self.last_usage = self._usage_to_dict(response.usage)
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise RuntimeError(f"{self.model} refused the request (category={category})")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def llm_factory(config: LLMConfig) -> LLM:
    """Pick the :class:`LLM` subclass from the model id (``claude-*``, ``gemini-*``, else GPT)."""
    if config.model.startswith("claude"):
        return Claude(config)
    if config.model.startswith("gemini"):
        return Gemini(config)
    return GPT(config)

"""Cached, resumable calls to the tutor model: one retrying request with a validated reply, and a hash for cache file names.

Moved from the forecasting study (studies/forecasting/src/collect.py), which now imports it from here."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import local

from openai import NOT_GIVEN

from lcv.llm import LLMConfig, llm_factory


def digest(*fields: object) -> str:
    """Short hash of the fields; used in cache file names so a changed prompt or setting means a new call."""
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()[:16]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrialError(RuntimeError):
    """Raised when every attempt at one call failed; ``audit`` holds the attempts."""

    def __init__(self, audit: list[dict]) -> None:
        self.audit = audit
        super().__init__(f"Trial failed after {len(audit)} study attempt(s): {audit[-1]['error']}, "
                         f"status={audit[-1]['status']}")


class Collector:
    """Sends one prompt to the tutor model and retries until ``decoder`` accepts the reply (at most ``attempts`` tries)."""

    def __init__(self, root: Path, model: str, *, timeout: float = 20,
                 effort: str | None = None, factory=llm_factory, attempts: int = 5) -> None:
        self.root, self.model, self.effort = root, model, effort
        self.timeout, self.factory, self.attempts = timeout, factory, attempts
        self.thread = local()

    def model_for(self, system: str):
        if not hasattr(self.thread, "models"):
            self.thread.models = {}
        if system not in self.thread.models:
            adapter = self.factory(LLMConfig(self.model, instructions=system, reasoning_effort=self.effort))
            if hasattr(adapter, "client"):
                adapter.client = adapter.client.with_options(timeout=self.timeout, max_retries=0)
            self.thread.models[system] = adapter
        return self.thread.models[system]

    def ask(self, system: str, text: str, decoder) -> tuple[object, list[dict]]:
        """Returns (decoded reply, audit of the attempts). ``decoder(raw_text)`` must raise ValueError to reject a reply."""
        adapter = self.model_for(system)
        audit = []
        for number in range(1, self.attempts + 1):
            start = time.perf_counter()
            raw, usage = None, None
            try:
                if hasattr(adapter, "_api_key"):
                    # Use the adapter's configured client without its retry loop.
                    response = adapter.client.chat.completions.create(
                        model=self.model, reasoning_effort=self.effort or NOT_GIVEN,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": text}],
                    )
                    usage = adapter._usage_to_dict(response.usage)
                    raw = response.choices[0].message.content or ""
                else:
                    raw = adapter.run(text)
                    usage = adapter.last_usage
                result = decoder(raw)
            except Exception as error:
                status = getattr(error, "status_code", None)
                audit.append({"attempt": number, "seconds": time.perf_counter() - start,
                              "usage": usage, "error": type(error).__name__, "status": status,
                              "raw": raw})
                if (status in {400, 401, 403, 404} or number == self.attempts
                        or getattr(error, "code", None) in {"credit_balance_exhausted", "insufficient_quota"}):
                    raise TrialError(audit) from error
                if not isinstance(error, ValueError):
                    time.sleep(min(number, 2))
            else:
                audit.append({"attempt": number, "seconds": time.perf_counter() - start,
                              "usage": usage, "raw": raw})
                return result, audit
        raise AssertionError("Attempt loop exhausted")

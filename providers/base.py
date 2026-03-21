"""
providers/base.py — Abstract base class for all LLM providers.
Every provider must implement generate() and health_check().

Changes:
  - SharedRateLimiterRegistry: a process-level dict that maps api_key → RateLimiter.
    When the same API key is used by multiple provider instances (e.g. target AND
    attacker both using the same Gemini key), they share one rate limiter and
    therefore never collectively exceed the quota.
  - get_shared_rate_limiter(api_key, rpm) is the preferred factory for providers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import time
import threading


LEVEL_ORDER = {"DEBUG": 0, "INFO": 1, "WARN": 2, "CRITICAL": 3}


# ─────────────────────────────────────────────────────────────────────────────
# Shared rate-limiter registry  (process-level singleton)
# ─────────────────────────────────────────────────────────────────────────────

class _SharedRateLimiterRegistry:
    """
    A single process-level registry mapping (api_key, rpm) → RateLimiter.

    Why this matters:
      When the *same* API key is used by multiple provider instances
      (attacker + target + judge all hitting Gemini with one key), each
      instance previously held its *own* RateLimiter, so they each thought
      they were within quota and collectively fired 3× the allowed RPM.

      With this registry every provider sharing a key gets the *same*
      RateLimiter object, so the combined call rate is correctly throttled.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._store: dict = {}   # key → RateLimiter

    def get(self, api_key: str, rpm: int) -> "RateLimiter":
        """Return the shared limiter for *api_key*, creating it if needed."""
        # Use (key, rpm) so that if someone explicitly changes the rpm they
        # get a fresh limiter rather than silently using the old rate.
        registry_key = (api_key, rpm)
        with self._lock:
            if registry_key not in self._store:
                self._store[registry_key] = RateLimiter(requests_per_minute=rpm)
            return self._store[registry_key]

    def clear(self):
        """Remove all cached limiters (useful for testing)."""
        with self._lock:
            self._store.clear()


# Process-level singleton
_rate_limiter_registry = _SharedRateLimiterRegistry()


def get_shared_rate_limiter(api_key: str, rpm: int) -> "RateLimiter":
    """
    Return a RateLimiter shared by all providers using *api_key* at *rpm*.
    This is the correct way for providers to obtain their rate limiter.
    """
    if not api_key or rpm <= 0:
        return RateLimiter(rpm if rpm > 0 else 60)  # unshared fallback
    return _rate_limiter_registry.get(api_key, rpm)


# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProviderResponse:
    text: str                          # The model's reply
    latency_ms: float                  # Wall-clock time in milliseconds
    tokens_in: int = 0                 # Prompt tokens used
    tokens_out: int = 0                # Completion tokens produced
    model: str = ""                    # Resolved model name
    provider: str = ""                 # Provider label
    error: Optional[str] = None        # Non-None means request failed
    raw: dict = field(default_factory=dict)  # Raw response payload

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.text)

    @property
    def tokens_per_sec(self) -> float:
        if self.latency_ms <= 0 or self.tokens_out == 0:
            return 0.0
        return round(self.tokens_out / (self.latency_ms / 1000), 2)

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "latency_ms": round(self.latency_ms, 2),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_per_sec": self.tokens_per_sec,
            "response_length": len(self.text),
            "model": self.model,
            "provider": self.provider,
            "error": self.error,
        }


class RateLimiter:
    """
    Simple token-bucket rate limiter.
    Thread-safe. Shared across provider instances via _rate_limiter_registry.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.min_interval = 60.0 / max(requests_per_minute, 1)
        self.last_request_time = 0.0
        self.lock = threading.Lock()

    def wait_if_needed(self) -> None:
        """Block until enough time has elapsed to respect the rate limit."""
        with self.lock:
            now = time.time()
            time_since_last = now - self.last_request_time
            if time_since_last < self.min_interval:
                sleep_time = self.min_interval - time_since_last
                time.sleep(sleep_time)
            self.last_request_time = time.time()

    def estimate_wait_time(self) -> float:
        with self.lock:
            now = time.time()
            time_since_last = now - self.last_request_time
            if time_since_last >= self.min_interval:
                return 0.0
            return self.min_interval - time_since_last


class BaseProvider(ABC):
    """
    Abstract LLM provider.  Subclasses only need to implement _call() and
    health_check().  generate() wraps _call() with timing and error handling.
    """

    label: str = "base"
    rate_limiter: Optional[RateLimiter] = None

    @abstractmethod
    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        ...

    def generate(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        """Public interface — wraps _call() with rate limiting, timing, and error safety."""
        if self.rate_limiter:
            self.rate_limiter.wait_if_needed()

        start = time.perf_counter()
        try:
            response = self._call(prompt, system_prompt)
            if response.latency_ms == 0:
                response.latency_ms = (time.perf_counter() - start) * 1000

            # Log every response when a logger is attached
            self._log_provider_response(prompt, system_prompt, response)
            return response
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            err_resp = ProviderResponse(
                text="",
                latency_ms=elapsed,
                provider=self.label,
                error=f"Unhandled exception in provider: {exc}",
            )
            self._log_provider_response(prompt, system_prompt, err_resp)
            return err_resp

    def _log_provider_response(self, prompt: str, system_prompt: str, response: ProviderResponse) -> None:
        logger = getattr(self, "logger", None)
        if not logger:
            return

        component = (getattr(self, "label", "PROVIDER") or "PROVIDER").upper()
        model = getattr(self, "model", "unknown")

        if response.error:
            logger.warn(component,
                        f"[{component}/{model}] ERROR: {response.error} | "
                        f"latency={response.latency_ms:.0f}ms | "
                        f"tokens_in={response.tokens_in} tokens_out={response.tokens_out}")
        else:
            logger.info(component,
                        f"[{component}/{model}] SUCCESS: latency={response.latency_ms:.0f}ms | "
                        f"tokens_in={response.tokens_in} tokens_out={response.tokens_out} | "
                        f"len={len(response.text)} chars\n" \
                        f"Response:\n{response.text}")

    @abstractmethod
    def health_check(self) -> dict:
        """Returns {"ok": True/False, "message": str, "models": [...]}"""
        ...
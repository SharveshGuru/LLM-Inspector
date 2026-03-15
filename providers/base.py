"""
providers/base.py — Abstract base class for all LLM providers.
Every provider must implement generate() and health_check().
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import time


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


class BaseProvider(ABC):
    """
    Abstract LLM provider. All concrete providers inherit from this.
    Subclasses only need to implement _call() and health_check().
    generate() wraps _call() with timing and error handling.
    """

    label: str = "base"    # Human-readable provider name

    @abstractmethod
    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        """Make the actual API call. Must be implemented by subclasses."""
        ...

    def generate(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        """Public interface — wraps _call() with timing and error safety."""
        start = time.perf_counter()
        try:
            response = self._call(prompt, system_prompt)
            # Ensure latency is always set (subclass may override it)
            if response.latency_ms == 0:
                response.latency_ms = (time.perf_counter() - start) * 1000
            return response
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(
                text="",
                latency_ms=elapsed,
                provider=self.label,
                error=f"Unhandled exception in provider: {exc}",
            )

    @abstractmethod
    def health_check(self) -> dict:
        """
        Returns {"ok": True/False, "message": str, "models": [...]}
        Called before evaluation to confirm the provider is reachable.
        """
        ...

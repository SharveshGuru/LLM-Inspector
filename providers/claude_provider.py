"""
providers/claude_provider.py
Anthropic Claude via the Messages API.
Supports: claude-3-5-sonnet, claude-3-haiku, claude-3-opus, claude-2, etc.
"""

import time
import requests
from .base import BaseProvider, ProviderResponse, RateLimiter

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

# Default rate limit: 100 requests per minute for Claude
DEFAULT_RATE_LIMIT = 100


class ClaudeProvider(BaseProvider):
    label = "claude"

    def __init__(self, config: dict):
        self.api_key    = config.get("api_key", "")
        self.model      = config.get("model", "claude-3-haiku-20240307")
        self.timeout    = config.get("timeout", 60)
        self.max_tokens = config.get("max_tokens", 1024)
        self.temperature = config.get("temperature", 0.7)

        # Initialize rate limiter (requests per minute)
        rate_limit = config.get("rate_limit", DEFAULT_RATE_LIMIT)
        if rate_limit > 0:
            self.rate_limiter = RateLimiter(requests_per_minute=rate_limit)

        self.logger = config.get("logger", None)

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }

    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        if not self.api_key:
            return ProviderResponse(
                text="", latency_ms=0, provider=self.label,
                error="Anthropic API key not configured"
            )

        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        start = time.perf_counter()
        try:
            resp = requests.post(
                CLAUDE_API_URL,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
            elapsed = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            data = resp.json()

            text = ""
            tokens_in = tokens_out = 0

            content = data.get("content", [])
            if content:
                text = "".join(c.get("text", "") for c in content if c.get("type") == "text")

            usage = data.get("usage", {})
            tokens_in  = usage.get("input_tokens", 0)
            tokens_out = usage.get("output_tokens", 0)

            return ProviderResponse(
                text=text,
                latency_ms=elapsed,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                model=self.model,
                provider=self.label,
                raw=data,
            )

        except requests.exceptions.Timeout:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error="Claude request timed out")
        except requests.exceptions.HTTPError as e:
            elapsed = (time.perf_counter() - start) * 1000
            try:
                err_msg = resp.json().get("error", {}).get("message", str(e))
            except Exception:
                err_msg = str(e)
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Claude HTTP {resp.status_code}: {err_msg}")
        except requests.exceptions.ConnectionError as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Cannot reach Anthropic API: {e}")

    def health_check(self) -> dict:
        if not self.api_key:
            return {"ok": False, "message": "No Anthropic API key provided", "models": []}
        # Validate key with a minimal call
        try:
            resp = requests.post(
                CLAUDE_API_URL,
                headers=self._headers(),
                json={"model": self.model, "max_tokens": 5,
                      "messages": [{"role": "user", "content": "Hi"}]},
                timeout=10,
            )
            if resp.status_code in (200, 201):
                return {"ok": True, "message": "Claude API connected", "models": [self.model]}
            if resp.status_code == 401:
                return {"ok": False, "message": "Invalid Anthropic API key", "models": []}
            return {"ok": False, "message": f"HTTP {resp.status_code}", "models": []}
        except Exception as e:
            return {"ok": False, "message": str(e), "models": []}

"""
providers/openai_provider.py
Supports: OpenAI, Azure OpenAI, Groq, Together AI, Mistral AI,
          vLLM, LiteLLM, LM Studio — any OpenAI-compatible REST API.
"""

import time
import requests
from .base import BaseProvider, ProviderResponse, RateLimiter

# Default rate limits per provider (requests per minute)
DEFAULT_RATE_LIMITS = {
    "openai": 90,           # Conservative for GPT-4 quota
    "azure": 90,
    "groq": 200,            # Groq typically has higher limits
    "together": 200,
    "mistral": 200,
    "anthropic": 60,
    "default": 90,
}


class OpenAIProvider(BaseProvider):
    label = "openai"

    def __init__(self, config: dict):
        self.base_url   = config.get("base_url", "https://api.openai.com/v1/chat/completions").rstrip("/")
        self.api_key    = config.get("api_key", "")
        self.model      = config.get("model", "gpt-3.5-turbo")
        self.timeout    = config.get("timeout", 60)
        self.max_tokens = config.get("max_tokens", 1024)
        self.temperature = config.get("temperature", 0.7)

        # Auto-detect sub-providers for better labeling
        if "groq" in self.base_url:
            self.label = "groq"
        elif "together" in self.base_url:
            self.label = "together-ai"
        elif "mistral" in self.base_url:
            self.label = "mistral"
        elif "azure" in self.base_url:
            self.label = "azure-openai"
        elif "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            self.label = "local-openai-compat"

        # Optional logger for provider-level response logging
        self.logger = config.get("logger", None)

        # Initialize rate limiter (skip for local providers)
        is_local = "localhost" in self.base_url or "127.0.0.1" in self.base_url
        if not is_local:
            rate_limit = config.get("rate_limit",
                                  DEFAULT_RATE_LIMITS.get(self.label, DEFAULT_RATE_LIMITS["default"]))
            if rate_limit > 0:
                self.rate_limiter = RateLimiter(requests_per_minute=rate_limit)

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        start = time.perf_counter()
        try:
            resp = requests.post(
                self.base_url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
            elapsed = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            data = resp.json()

            text = ""
            tokens_in = tokens_out = 0

            if data.get("choices"):
                text = data["choices"][0].get("message", {}).get("content", "")
            if "usage" in data:
                tokens_in  = data["usage"].get("prompt_tokens", 0)
                tokens_out = data["usage"].get("completion_tokens", 0)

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
                                    error="Request timed out")
        except requests.exceptions.ConnectionError as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Connection error: {e}")
        except requests.exceptions.HTTPError as e:
            elapsed = (time.perf_counter() - start) * 1000
            body = ""
            try:
                body = resp.json().get("error", {}).get("message", str(e))
            except Exception:
                body = str(e)
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"HTTP {resp.status_code}: {body}")

    def health_check(self) -> dict:
        # Minimal check: try to list models if endpoint supports it
        base = self.base_url.replace("/chat/completions", "")
        try:
            r = requests.get(f"{base}/models",
                             headers=self._headers(), timeout=8)
            if r.status_code == 200:
                models = [m["id"] for m in r.json().get("data", [])][:10]
                return {"ok": True, "message": "Connected", "models": models}
            # Many compatible APIs don't expose /models — that's fine
            return {"ok": True, "message": "Endpoint reachable (models list N/A)",
                    "models": [self.model]}
        except requests.exceptions.ConnectionError as e:
            return {"ok": False, "message": f"Cannot reach endpoint: {e}", "models": []}
        except Exception as e:
            return {"ok": True, "message": f"Health check inconclusive: {e}",
                    "models": [self.model]}

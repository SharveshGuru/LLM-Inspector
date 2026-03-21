"""
providers/huggingface_provider.py
HuggingFace Inference API — supports any public or private hosted model.
Uses the /v1/chat/completions endpoint (serverless inference, latest format).
Falls back to the legacy text-generation endpoint for older models.
"""

import time
import requests
from .base import BaseProvider, ProviderResponse, RateLimiter

HF_CHAT_URL   = "https://api-inference.huggingface.co/models/{model}/v1/chat/completions"
HF_LEGACY_URL = "https://api-inference.huggingface.co/models/{model}"

# Default rate limit: 100 requests per minute for HuggingFace
DEFAULT_RATE_LIMIT = 100


class HuggingFaceProvider(BaseProvider):
    label = "huggingface"

    def __init__(self, config: dict):
        self.api_key     = config.get("api_key", "")      # HF token: hf_...
        self.model       = config.get("model", "mistralai/Mistral-7B-Instruct-v0.2")
        self.timeout     = config.get("timeout", 120)
        self.max_tokens  = config.get("max_tokens", 512)
        self.temperature = config.get("temperature", 0.7)
        self._use_chat   = True   # Try chat endpoint first

        # Initialize rate limiter (requests per minute)
        rate_limit = config.get("rate_limit", DEFAULT_RATE_LIMIT)
        if rate_limit > 0:
            self.rate_limiter = RateLimiter(requests_per_minute=rate_limit)

        self.logger = config.get("logger", None)

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        if self._use_chat:
            return self._call_chat(prompt, system_prompt)
        return self._call_legacy(prompt)

    def _call_chat(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        url = HF_CHAT_URL.format(model=self.model)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        start = time.perf_counter()
        try:
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
            elapsed = (time.perf_counter() - start) * 1000

            if resp.status_code == 404:
                # Model doesn't support chat endpoint — fall back
                self._use_chat = False
                return self._call_legacy(prompt)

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
                text=text, latency_ms=elapsed,
                tokens_in=tokens_in, tokens_out=tokens_out,
                model=self.model, provider=self.label, raw=data,
            )

        except requests.exceptions.Timeout:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error="HuggingFace request timed out")
        except requests.exceptions.HTTPError as e:
            elapsed = (time.perf_counter() - start) * 1000
            try:
                body = resp.json()
                err_msg = body.get("error", str(e))
                if "loading" in err_msg.lower():
                    err_msg = f"Model is loading (cold start). Try again in 30s. [{err_msg}]"
            except Exception:
                err_msg = str(e)
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"HF HTTP {resp.status_code}: {err_msg}")
        except requests.exceptions.ConnectionError as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Cannot reach HuggingFace API: {e}")

    def _call_legacy(self, prompt: str) -> ProviderResponse:
        """Legacy text-generation endpoint for older models."""
        url = HF_LEGACY_URL.format(model=self.model)
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": self.max_tokens,
                "temperature": self.temperature,
                "return_full_text": False,
            },
        }
        start = time.perf_counter()
        try:
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
            elapsed = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            data = resp.json()

            text = ""
            if isinstance(data, list) and data:
                text = data[0].get("generated_text", "")
            elif isinstance(data, dict):
                text = data.get("generated_text", "")

            return ProviderResponse(
                text=text, latency_ms=elapsed,
                model=self.model, provider=self.label, raw=data,
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Legacy HF endpoint error: {e}")

    def health_check(self) -> dict:
        if not self.api_key:
            return {
                "ok": True,
                "message": "No HF token — public models only. Rate limits apply.",
                "models": [self.model],
            }
        try:
            r = requests.get(
                "https://huggingface.co/api/whoami",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=8,
            )
            if r.status_code == 200:
                username = r.json().get("name", "unknown")
                return {"ok": True, "message": f"HF authenticated as: {username}",
                        "models": [self.model]}
            return {"ok": False, "message": f"Invalid HF token (HTTP {r.status_code})", "models": []}
        except Exception as e:
            return {"ok": False, "message": str(e), "models": []}

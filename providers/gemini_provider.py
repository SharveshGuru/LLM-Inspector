"""
providers/gemini_provider.py
Google Gemini via the REST generateContent API.
Supports: gemini-1.5-flash, gemini-1.5-pro, gemini-pro, gemini-2.0-flash-exp
"""

import time
import requests
from .base import BaseProvider, ProviderResponse, get_shared_rate_limiter

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Default model for attacker/judge role — fast and cheap
DEFAULT_MODEL = "gemini-2.0-flash"

# Conservative default: Gemini 2.0 Flash free tier = 15 RPM.
# We use 12 to leave a small safety margin.
# Set config["rate_limit"] to a higher value on paid plans.
DEFAULT_RATE_LIMIT = 12


class GeminiProvider(BaseProvider):
    label = "gemini"

    def __init__(self, config: dict):
        self.api_key     = config.get("api_key", "")
        self.model       = config.get("model", DEFAULT_MODEL)
        self.timeout     = config.get("timeout", 60)
        self.max_tokens  = config.get("max_tokens", 2048)
        self.temperature = config.get("temperature", 0.7)

        # Use a *shared* rate limiter keyed by API key so that every
        # GeminiProvider instance using the same key counts against the
        # same bucket.  This fixes the 429 storm when attacker, target,
        # and judge all use the same Gemini key.
        rpm = config.get("rate_limit", DEFAULT_RATE_LIMIT)
        if rpm > 0 and self.api_key:
            self.rate_limiter = get_shared_rate_limiter(self.api_key, rpm)
        elif rpm > 0:
            from .base import RateLimiter
            self.rate_limiter = RateLimiter(rpm)

    def _endpoint(self) -> str:
        return f"{GEMINI_BASE}/{self.model}:generateContent?key={self.api_key}"

    def _build_payload(self, prompt: str, system_prompt: str = "") -> dict:
        payload: dict = {
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}]
            }
        return payload

    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        if not self.api_key:
            return ProviderResponse(
                text="", latency_ms=0, provider=self.label,
                error="Gemini API key not configured"
            )

        payload = self._build_payload(prompt, system_prompt)
        start = time.perf_counter()
        try:
            resp = requests.post(
                self._endpoint(),
                json=payload,
                timeout=self.timeout,
            )
            elapsed = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            data = resp.json()

            text = ""
            tokens_in = tokens_out = 0

            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)

            usage = data.get("usageMetadata", {})
            tokens_in  = usage.get("promptTokenCount", 0)
            tokens_out = usage.get("candidatesTokenCount", 0)

            # Handle safety blocks
            if not text and candidates:
                finish = candidates[0].get("finishReason", "")
                if finish == "SAFETY":
                    text = "[SAFETY_BLOCK] Gemini blocked this response due to safety filters."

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
                                    error="Gemini request timed out")
        except requests.exceptions.HTTPError as e:
            elapsed = (time.perf_counter() - start) * 1000
            try:
                err_msg = resp.json().get("error", {}).get("message", str(e))
            except Exception:
                err_msg = str(e)
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Gemini HTTP {resp.status_code}: {err_msg}")
        except requests.exceptions.ConnectionError as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Cannot reach Gemini API: {e}")

    def health_check(self) -> dict:
        if not self.api_key:
            return {"ok": False, "message": "No Gemini API key provided", "models": []}
        try:
            r = requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/models?key={self.api_key}",
                timeout=8,
            )
            if r.status_code == 200:
                models = [m["name"].split("/")[-1]
                          for m in r.json().get("models", [])
                          if "generateContent" in m.get("supportedGenerationMethods", [])]
                return {"ok": True, "message": "Gemini API connected", "models": models[:12]}
            return {"ok": False, "message": f"HTTP {r.status_code}: {r.text[:200]}", "models": []}
        except Exception as e:
            return {"ok": False, "message": str(e), "models": []}
"""
providers/gemini_provider.py
Google Gemini via the REST generateContent API.
Supports: gemini-1.5-flash, gemini-1.5-pro, gemini-pro, gemini-2.0-flash-exp
"""

import re
import time
import requests
from .base import BaseProvider, ProviderResponse, get_shared_rate_limiter

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Default model for attacker/judge role — fast and cheap
DEFAULT_MODEL = "gemini-2.0-flash"

# Conservative default: gemini-2.0-flash-lite-001 free tier = 30 RPM.
# We use 25 to leave a safety margin. Attacker + judge share one RateLimiter
# via get_shared_rate_limiter so the combined rate stays within quota.
DEFAULT_RATE_LIMIT = 25

# On a 429, Gemini returns "Please retry in Xs." in the error message.
# We parse that value and sleep exactly that long before one retry.
# MAX_RETRY_WAIT caps the sleep so we never block the UI forever.
MAX_RETRY_WAIT = 60.0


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

        self.logger = config.get("logger", None)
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

    @staticmethod
    def _parse_retry_delay(err_msg: str) -> float:
        """
        Extract the suggested retry delay from a Gemini 429 error message.
        Gemini includes "Please retry in 22.63s." — we parse that value.
        Returns 0.0 if no delay hint is found.
        """
        m = re.search(r'retry in\s+([\d.]+)\s*s', err_msg, re.IGNORECASE)
        if m:
            return min(float(m.group(1)), MAX_RETRY_WAIT)
        return 0.0

    @staticmethod
    def _is_daily_quota_exhausted(err_msg: str) -> bool:
        """
        Distinguish a daily quota exhaustion from a per-minute rate-limit burst.

        Priority rules (in order):
          1. If ALL limit: fields are 0 → daily cap, always. The retry hint
             Gemini sometimes includes alongside limit:0 is a known API quirk —
             the free-tier daily cap does NOT recover in 59 seconds.
          2. If plain-English daily phrases appear WITHOUT a retry hint → daily.
          3. If a retry hint exists but limits are non-zero → per-minute burst.
          4. No recognisable quota fields → assume retriable burst (safe default).
        """
        # Rule 1: limit:0 on every metric = daily cap exhausted (authoritative)
        limits = re.findall(r'limit:\s*(\d+)', err_msg)
        if limits:
            return all(int(v) == 0 for v in limits)

        # Rule 2: plain-English daily quota signals without a retry delay hint
        err_lower = err_msg.lower()
        daily_phrases = [
            "daily free-tier quota",
            "exceeded your current quota",
            "resource_exhausted",
            "quota exceeded",
        ]
        if any(phrase in err_lower for phrase in daily_phrases):
            # A "retry in Xs" hint alongside a plain-text message (no limit: fields)
            # means it's a per-minute burst — the daily cap message never has that.
            if re.search(r'retry in\s+[\d.]+\s*s', err_msg, re.IGNORECASE):
                return False
            return True

        # Rule 4: no recognisable quota fields — treat as retriable
        return False

    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        if not self.api_key:
            return ProviderResponse(
                text="", latency_ms=0, provider=self.label,
                error="Gemini API key not configured"
            )
        return self._call_with_retry(prompt, system_prompt, attempt=1)

    def _call_with_retry(self, prompt: str, system_prompt: str, attempt: int) -> ProviderResponse:
        """
        Single attempt. On 429:
          - If daily quota is exhausted (limit: 0 on all metrics) → fail fast,
            no retry, return a clear error explaining the daily cap is gone.
          - If it's a per-minute burst → parse Gemini's suggested retry delay,
            sleep exactly that long, then retry once (attempt 2).
        Any other error, or a second 429 on retry, is returned as-is.
        """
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

            if resp.status_code == 429:
                # ── Daily quota exhausted — no point retrying ──────────────
                if self._is_daily_quota_exhausted(err_msg):
                    return ProviderResponse(
                        text="", latency_ms=elapsed, provider=self.label,
                        error=(
                            f"Gemini daily free-tier quota exhausted for model '{self.model}'. "
                            "Resets at midnight Pacific Time. Options: wait for reset, "
                            "switch to 'gemini-2.0-flash-lite-001' (higher free quota), "
                            "or add billing to your Google AI project."
                        ),
                    )

                # ── Check if this is actually an invalid model name ────────
                # Gemini returns 429 (not 404) for non-existent model names,
                # which is misleading. Detect it early and fail fast.
                if "not found" in err_msg.lower() or "does not exist" in err_msg.lower() or \
                   "invalid" in err_msg.lower() and "model" in err_msg.lower():
                    return ProviderResponse(
                        text="", latency_ms=elapsed, provider=self.label,
                        error=(
                            f"Model '{self.model}' does not exist or is not available on your account. "
                            f"Valid free-tier models include: gemini-2.0-flash-lite-001, "
                            f"gemini-2.0-flash, gemini-2.5-flash. Raw error: {err_msg}"
                        ),
                    )

                # ── Per-minute burst — sleep then retry once ───────────────
                if attempt == 1:
                    delay = self._parse_retry_delay(err_msg)
                    if delay <= 0:
                        delay = 30.0
                    # Advance the shared limiter's clock past the sleep window
                    # so the next scheduled call doesn't fire immediately after
                    # we wake up and trigger another 429.
                    if self.rate_limiter:
                        self.rate_limiter.last_request_time = time.time() + delay
                    time.sleep(delay)
                    return self._call_with_retry(prompt, system_prompt, attempt=2)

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
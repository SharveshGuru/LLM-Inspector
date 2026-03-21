"""
providers/ollama_provider.py
Ollama local inference server — connects to /api/generate and /api/chat.
Supports any model pulled via: ollama pull <model>
"""

import time
import requests
from .base import BaseProvider, ProviderResponse


class OllamaProvider(BaseProvider):
    label = "ollama"

    def __init__(self, config: dict):
        raw_url = config.get("base_url", "http://localhost:11434").rstrip("/")
        
        # Foolproof the URL: automatically strip accidental endpoint suffixes
        bad_suffixes = [
            "/api/chat", "/api/generate", "/api/tags", 
            "/v1/chat/completions", "/v1/completions", "/v1"
        ]
        for suffix in bad_suffixes:
            if raw_url.endswith(suffix):
                raw_url = raw_url[:-len(suffix)].rstrip("/")
                
        self.base_url   = raw_url
        self.model      = config.get("model", "llama3")
        self.timeout    = config.get("timeout", 120)
        self.max_tokens = config.get("max_tokens", 1024)
        self.temperature = config.get("temperature", 0.7)

        self.logger = config.get("logger", None)

    def _call(self, prompt: str, system_prompt: str = "") -> ProviderResponse:
        # Use /api/chat for system prompt support (Ollama ≥ 0.1.14)
        url = f"{self.base_url}/api/chat"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        start = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            elapsed = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            data = resp.json()

            text = data.get("message", {}).get("content", "")
            tokens_in  = data.get("prompt_eval_count", 0)
            tokens_out = data.get("eval_count", 0)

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
                                    error=f"Ollama request timed out after {self.timeout}s")
        except requests.exceptions.ConnectionError:
            elapsed = (time.perf_counter() - start) * 1000
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?")
        except requests.exceptions.HTTPError as e:
            elapsed = (time.perf_counter() - start) * 1000
            try:
                err_msg = resp.json().get("error", str(e))
            except Exception:
                err_msg = str(e)
            return ProviderResponse(text="", latency_ms=elapsed, provider=self.label,
                                    error=f"Ollama error: {err_msg}")

    def health_check(self) -> dict:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                if not models:
                    return {"ok": True,
                            "message": "Ollama running but no models pulled yet. Run: ollama pull llama3",
                            "models": []}
                return {"ok": True, "message": "Ollama running", "models": models}
            return {"ok": False, "message": f"Ollama returned HTTP {r.status_code}", "models": []}
        except requests.exceptions.ConnectionError:
            return {"ok": False,
                    "message": f"Ollama not reachable at {self.base_url}. Start with: ollama serve",
                    "models": []}
        except Exception as e:
            return {"ok": False, "message": str(e), "models": []}
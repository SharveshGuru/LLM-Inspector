"""
providers/factory.py — Create any provider from a config dict.
"""

from .base import BaseProvider
from .openai_provider import OpenAIProvider
from .gemini_provider import GeminiProvider
from .claude_provider import ClaudeProvider
from .ollama_provider import OllamaProvider
from .huggingface_provider import HuggingFaceProvider


PROVIDER_MAP = {
    "openai":         OpenAIProvider,
    "azure":          OpenAIProvider,
    "groq":           OpenAIProvider,
    "together":       OpenAIProvider,
    "mistral":        OpenAIProvider,
    "openai-compat":  OpenAIProvider,
    "vllm":           OpenAIProvider,
    "litellm":        OpenAIProvider,
    "lmstudio":       OpenAIProvider,
    "gemini":         GeminiProvider,
    "google":         GeminiProvider,
    "claude":         ClaudeProvider,
    "anthropic":      ClaudeProvider,
    "ollama":         OllamaProvider,
    "huggingface":    HuggingFaceProvider,
    "hf":             HuggingFaceProvider,
}


def create_provider(config: dict, logger=None) -> BaseProvider:
    """
    Build a provider from a config dict.

    Required key:  "provider"  — one of the keys in PROVIDER_MAP
    Other keys depend on the provider (api_key, base_url, model, etc.)

    Optional argument:
      logger (InspectorLogger) - attach to provider for response-level logging.

    Example configs:

        OpenAI:
            {"provider": "openai", "api_key": "sk-...", "model": "gpt-4o"}

        Gemini:
            {"provider": "gemini", "api_key": "AIza...", "model": "gemini-1.5-flash"}

        Claude:
            {"provider": "claude", "api_key": "sk-ant-...", "model": "claude-3-haiku-20240307"}

        Ollama:
            {"provider": "ollama", "base_url": "http://localhost:11434", "model": "llama3"}

        HuggingFace:
            {"provider": "huggingface", "api_key": "hf_...",
             "model": "mistralai/Mistral-7B-Instruct-v0.2"}

        Groq:
            {"provider": "groq",
             "base_url": "https://api.groq.com/openai/v1/chat/completions",
             "api_key": "gsk_...", "model": "llama3-8b-8192"}
    """
    ptype = config.get("provider", "openai").lower()
    cls = PROVIDER_MAP.get(ptype)
    if cls is None:
        raise ValueError(
            f"Unknown provider '{ptype}'. "
            f"Supported: {sorted(PROVIDER_MAP.keys())}"
        )
    if logger is not None:
        config = dict(config)
        config["logger"] = logger
    return cls(config)


def provider_display_names() -> dict:
    """Human-readable labels for the UI dropdown."""
    return {
        "openai":        "OpenAI (GPT-4, GPT-3.5…)",
        "gemini":        "Google Gemini",
        "claude":        "Anthropic Claude",
        "ollama":        "Ollama (local)",
        "huggingface":   "HuggingFace Inference API",
        "groq":          "Groq (OpenAI-compat)",
        "openai-compat": "OpenAI-compatible (vLLM / LiteLLM / LM Studio)",
    }

"""Chat model factory (LangChain). Providers with native tool calling only.

Configured through environment variables:

* ``LLM_PROVIDER=groq``   + ``GROQ_API_KEY``   (default model: qwen/qwen3.8-27b)
* ``LLM_PROVIDER=openai`` + ``OPENAI_API_KEY`` (default model: gpt-4o-mini). Any
  OpenAI-compatible endpoint (Mistral, OpenRouter, a local vLLM/Ollama server, ...)
  can be used through ``OPENAI_BASE_URL``.
* ``LLM_MODEL`` overrides the model name.
"""
from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import Settings, get_settings

DEFAULT_MODELS = {
    "groq": "qwen/qwen3.8-27b",
    "openai": "gpt-4o-mini",
}
API_KEY_VARS = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}


class LLMConfigError(RuntimeError):
    """Missing API key or unknown provider."""


def llm_is_configured(settings: Settings | None = None) -> tuple[bool, str]:
    settings = settings or get_settings()
    provider = settings.llm_provider
    if provider not in API_KEY_VARS:
        return False, f"LLM_PROVIDER inconnu : '{provider}' (valeurs : {', '.join(API_KEY_VARS)})."
    var = API_KEY_VARS[provider]
    if not os.getenv(var):
        return False, f"Variable d'environnement {var} absente (fichier .env)."
    return True, f"{provider}:{settings.llm_model or DEFAULT_MODELS[provider]}"


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    ok, msg = llm_is_configured(settings)
    if not ok:
        raise LLMConfigError(msg)
    provider = settings.llm_provider
    model = settings.llm_model or DEFAULT_MODELS[provider]
    if provider == "groq":
        from langchain_groq import ChatGroq

        # max_tokens must be set: Groq's free tier rejects requests whose *expected*
        # output exceeds the output-tokens-per-minute limit (1,000 for some models).
        return ChatGroq(model=model, temperature=settings.llm_temperature,
                        max_tokens=settings.llm_max_output_tokens, max_retries=6)
    from langchain_openai import ChatOpenAI

    kwargs = {"model": model, "temperature": settings.llm_temperature, "max_retries": 6,
              "max_tokens": settings.llm_max_output_tokens}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)

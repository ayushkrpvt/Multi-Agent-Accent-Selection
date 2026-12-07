from __future__ import annotations

from functools import lru_cache

from langchain_ollama import ChatOllama

from config.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    OLLAMA_NUM_CTX,
    OLLAMA_REQUEST_TIMEOUT_SECONDS,
    OLLAMA_TEMPERATURE,
)


@lru_cache(maxsize=1)
def get_local_llm() -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_TEMPERATURE,
        num_ctx=OLLAMA_NUM_CTX,
        client_kwargs={
            "timeout": OLLAMA_REQUEST_TIMEOUT_SECONDS,
        },
    )

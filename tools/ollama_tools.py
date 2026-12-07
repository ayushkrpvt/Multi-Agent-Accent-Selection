"""
Shared Ollama helpers for Agents 3, 5 and 6.

The main improvement over the earlier version is `invoke_structured`:

1. The Pydantic schema is passed to Ollama as `format=<JSON schema>`.
   Ollama then constrains generation to that schema (structured outputs),
   so small local models such as llama3.2 can no longer return
   free text, Markdown, missing fields or invented field names.
2. An optional `repair` hook normalises the parsed dict before validation.
3. If validation still fails, the model is asked again with the exact
   validation error (up to OLLAMA_MAX_RETRIES times).
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from config.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_MAX_FIELD_CHARS,
    OLLAMA_MAX_RETRIES,
    OLLAMA_NUM_PREDICT,
    OLLAMA_REPEAT_PENALTY,
    OLLAMA_MODEL_NAME,
    OLLAMA_NUM_CTX,
    OLLAMA_REQUEST_TIMEOUT_SECONDS,
    OLLAMA_TEMPERATURE,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OllamaStructuredOutputError(RuntimeError):
    """Raised when Ollama cannot produce output matching the schema."""


@lru_cache(maxsize=4)
def get_local_llm(temperature: float = OLLAMA_TEMPERATURE) -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=OLLAMA_NUM_CTX,
        num_predict=OLLAMA_NUM_PREDICT,
        repeat_penalty=OLLAMA_REPEAT_PENALTY,
        client_kwargs={
            "timeout": OLLAMA_REQUEST_TIMEOUT_SECONDS,
        },
    )


def constrained_schema(schema: Type[BaseModel]) -> Dict[str, Any]:
    """
    JSON schema for Ollama's `format`, with a maxLength on every free-text
    string so the model cannot loop inside one field forever.
    """

    json_schema = schema.model_json_schema()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "string" and "enum" not in node and "const" not in node:
                node.setdefault("maxLength", OLLAMA_MAX_FIELD_CHARS)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json_schema)
    return json_schema


def response_text(response: Any) -> str:
    """Extract plain text from a LangChain chat response."""

    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()

    return str(content).strip()


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse one JSON object, tolerating code fences or extra text."""

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("The reply did not contain a JSON object.")
        parsed = json.loads(cleaned[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("The reply must be one JSON object.")

    return parsed


def _short_validation_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        lines = []
        for error in exc.errors()[:8]:
            location = ".".join(str(part) for part in error["loc"])
            lines.append(f"- {location}: {error['msg']}")
        return "\n".join(lines)
    return str(exc)[:600]


def friendly_ollama_error(exc: Exception) -> str:
    """Turn common Ollama connection errors into an actionable message."""

    text = str(exc)
    lowered = text.lower()

    if "connect" in lowered or "refused" in lowered:
        return (
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            "Start it with 'ollama serve' (or open the Ollama app)."
        )

    if "not found" in lowered and "model" in lowered:
        return (
            f"Ollama model '{OLLAMA_MODEL_NAME}' is not installed. "
            f"Run 'ollama pull {OLLAMA_MODEL_NAME}' or set OLLAMA_MODEL_NAME "
            "to a name shown by 'ollama list'."
        )

    if "timed out" in lowered or "timeout" in lowered:
        return (
            "Ollama took too long to answer. Increase "
            "OLLAMA_REQUEST_TIMEOUT_SECONDS in .env."
        )

    return text


def invoke_structured(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: Type[T],
    repair: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    agent_name: str = "agent",
    max_retries: int = OLLAMA_MAX_RETRIES,
) -> T:
    """
    Ask Ollama for a JSON object matching `schema` and return it validated.

    Raises:
        OllamaStructuredOutputError when every attempt fails.
    """

    format_schema = constrained_schema(schema)

    messages: List[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    last_error = "unknown error"

    for attempt in range(max_retries + 1):
        # Retries use a slightly higher temperature so the model does not
        # repeat exactly the same failing answer.
        temperature = OLLAMA_TEMPERATURE if attempt == 0 else 0.4
        llm = get_local_llm(temperature).bind(format=format_schema)
        try:
            response = llm.invoke(messages)
        except Exception as exc:
            raise OllamaStructuredOutputError(friendly_ollama_error(exc)) from exc

        text = response_text(response)

        try:
            parsed = parse_json_object(text)
            if repair is not None:
                parsed = repair(parsed)
            return schema.model_validate(parsed)

        except (ValueError, ValidationError) as exc:
            last_error = _short_validation_error(exc)
            logger.warning(
                "%s: attempt %s returned invalid output:\n%s",
                agent_name,
                attempt + 1,
                last_error,
            )
            messages = messages[:2] + [
                AIMessage(content=text[:4000]),
                HumanMessage(
                    content=(
                        "Your JSON did not match the required schema:\n"
                        f"{last_error}\n"
                        "Return the corrected JSON object only."
                    )
                ),
            ]

    raise OllamaStructuredOutputError(
        f"{agent_name}: Ollama output did not match the schema after "
        f"{max_retries + 1} attempts. Last error:\n{last_error}"
    )


def invoke_text(system_prompt: str, user_prompt: str) -> str:
    """Plain-text generation (used as a last-resort fallback)."""

    try:
        response = get_local_llm().invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
    except Exception as exc:
        raise OllamaStructuredOutputError(friendly_ollama_error(exc)) from exc

    return response_text(response)

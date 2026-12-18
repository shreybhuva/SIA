"""Provider-agnostic LLM ports, message DTOs, and bounded tool definitions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel

AttachmentKind = Literal["pdf", "image"]


@dataclass(frozen=True)
class Attachment:
    """Provider-neutral binary attachment (PDF or image) for multimodal chat models."""

    path: Path
    mime_type: str
    kind: AttachmentKind


@dataclass(frozen=True)
class ChatMessage:
    """Provider-neutral chat turn supporting text, attachments, and tool call linkage."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    attachments: list[Attachment] = field(default_factory=list)
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool invocation emitted by a chat model."""

    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolDefinition:
    """Tool schema and Python handler registered with a bounded AgentRunner."""

    name: str
    description: str
    parameters_schema: type[BaseModel]
    handler: Callable[[BaseModel], str]

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize into standard OpenAI/OpenRouter function-tool JSON schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema.model_json_schema(),
            },
        }


@dataclass(frozen=True)
class LLMUsage:
    """Token and latency accounting returned by a provider adapter."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    actual_cost_usd: float = 0.0
    latency_ms: float = 0.0
    model_used: str = ""
    fallback_from: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response from `ChatPort.complete`."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)


@dataclass(frozen=True)
class RankedItem:
    """Single document score returned by `RerankPort.rerank`."""

    index: int
    relevance_score: float


class ChatPort(Protocol):
    """Port for chat/reasoning and multimodal model completions."""

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        fallback_models: list[str] | None = None,
        tools: list[ToolDefinition] | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> ChatResponse:
        """Execute a chat completion with optional tool calls or JSON mode."""
        ...


class EmbedPort(Protocol):
    """Port for generating dense vector embeddings."""

    @property
    def model_id(self) -> str:
        """Configured embedding model identifier."""
        ...

    def embed(self, texts: list[str]) -> tuple[list[list[float]], LLMUsage]:
        """Return dense float vectors for `texts` and usage metadata."""
        ...


class RerankPort(Protocol):
    """Port for semantic query-document reranking."""

    @property
    def model_id(self) -> str:
        """Configured reranker model identifier."""
        ...

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> tuple[list[RankedItem], LLMUsage]:
        """Score and sort `documents` by relevance to `query`."""
        ...

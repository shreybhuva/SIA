"""Provider factory and deterministic mock adapters for offline testing."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

from sia.config import Settings
from sia.llm.openrouter import (
    LocalFallbackRerankAdapter,
    OpenAICompatibleChatAdapter,
    OpenAICompatibleEmbedAdapter,
    OpenRouterRerankAdapter,
    ResilientRerankAdapter,
)
from sia.llm.ports import (
    ChatMessage,
    ChatPort,
    ChatResponse,
    EmbedPort,
    LLMUsage,
    RerankPort,
    ToolDefinition,
)


class MockChatAdapter:
    """Deterministic offline ChatPort fake for unit tests and dry runs."""

    def __init__(self, responses: list[ChatResponse | str] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[list[ChatMessage]] = []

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
        self.calls.append(messages)
        if not self._responses:
            return ChatResponse(content="{}", usage=LLMUsage(model_used=model or "mock-chat"))
        next_item = self._responses.pop(0)
        if isinstance(next_item, ChatResponse):
            return next_item
        return ChatResponse(content=next_item, usage=LLMUsage(model_used=model or "mock-chat"))


class DeterministicHashEmbedAdapter:
    """Offline feature-hashing EmbedPort producing normalized fixed-dim vectors."""

    def __init__(self, dims: int = 128, model_name: str = "mock-hash-embed") -> None:
        self._dims = dims
        self._model_id = model_name

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, texts: list[str]) -> tuple[list[list[float]], LLMUsage]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dims
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self._dims
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors, LLMUsage(model_used=self._model_id)


class DryRunMockChatAdapter:
    """Schema-aware offline stub allowing `--provider mock` CLI/UI dry runs without API keys."""

    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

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
        self.calls.append(messages)
        user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
        sys_msg = messages[0].content if messages else ""
        if "RepoBoundaryAgent" in sys_msg or "repository root directories" in sys_msg:
            return ChatResponse(
                content=json.dumps({"repo_roots": ["."]}),
                usage=LLMUsage(model_used=model or "mock-chat"),
            )
        if "QueryDecomposer" in sys_msg or "sales asset discovery queries" in sys_msg:
            tokens = [t for t in re.findall(r"[A-Za-z0-9_-]{3,}", user_msg)]
            return ChatResponse(
                content=json.dumps({"semantic_intent": user_msg, "lexical_terms": tokens[:10]}),
                usage=LLMUsage(model_used=model or "mock-chat"),
            )

        # Ingestion subagent dry-run stub using filename/source lines from seed prompt.
        title_match = re.search(r"(?:File Name|Repo Name):\s*(.+)", user_msg)
        title = title_match.group(1).strip() if title_match else "Untitled Asset"
        er_match = re.search(r"\bER-\d{3,6}\b", user_msg, flags=re.IGNORECASE)
        purpose = "Pitch"
        if "Asset Type: repo" in user_msg:
            purpose = "Accelerator"
        elif "case study" in title.lower() or "cs_" in title.lower() or "_cs" in title.lower():
            purpose = "Case study"
        return ChatResponse(
            content=json.dumps(
                {
                    "er_number": er_match.group(0).upper() if er_match else None,
                    "title": title,
                    "region": "Global",
                    "access_level": "internal",
                    "status": "current",
                    "industry": ["Cross-Industry"],
                    "solution_area": [],
                    "persona": [],
                    "asset_purpose": purpose,
                    "business_problem": title,
                    "compact_summary": title,
                }
            ),
            usage=LLMUsage(model_used=model or "mock-chat"),
        )


@dataclass(frozen=True)
class LLMBundle:
    """Cohesive bundle of Chat, Vision, Embed, and Rerank ports built from Settings."""

    chat: ChatPort
    vision: ChatPort
    embed: EmbedPort
    rerank: RerankPort


def build_llm_bundle(settings: Settings) -> LLMBundle:
    """Construct provider ports from `Settings`, enforcing the `paid_model` guardrail."""
    if settings.llm_provider == "mock":
        mock_chat = DryRunMockChatAdapter()
        return LLMBundle(
            chat=mock_chat,
            vision=mock_chat,
            embed=DeterministicHashEmbedAdapter(),
            rerank=LocalFallbackRerankAdapter(),
        )

    if settings.llm_provider == "openrouter":
        for model_id in [
            settings.chat_model,
            *settings.chat_fallback_models,
            settings.vision_model,
            *settings.vision_fallback_models,
            settings.embed_model,
            settings.rerank_model,
        ]:
            settings.ensure_model_allowed(model_id, provider="openrouter")
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required when llm_provider='openrouter'.")

        chat = OpenAICompatibleChatAdapter(
            settings=settings,
            provider="openrouter",
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            default_model=settings.chat_model,
            fallback_models=settings.chat_fallback_models,
        )
        vision = OpenAICompatibleChatAdapter(
            settings=settings,
            provider="openrouter",
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            default_model=settings.vision_model,
            fallback_models=settings.vision_fallback_models,
        )
        embed = OpenAICompatibleEmbedAdapter(
            settings=settings,
            provider="openrouter",
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            model_id=settings.embed_model,
        )
        rerank = ResilientRerankAdapter(
            primary=OpenRouterRerankAdapter(
                settings=settings,
                api_key=settings.openrouter_api_key,
                model_id=settings.rerank_model,
            )
        )
        return LLMBundle(chat=chat, vision=vision, embed=embed, rerank=rerank)

    if settings.llm_provider == "openai":
        settings.ensure_model_allowed(settings.chat_model, provider="openai")
        settings.ensure_model_allowed(settings.embed_model, provider="openai")
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when llm_provider='openai'.")
        chat = OpenAICompatibleChatAdapter(
            settings=settings,
            provider="openai",
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            default_model=settings.chat_model,
            fallback_models=settings.chat_fallback_models,
        )
        vision = OpenAICompatibleChatAdapter(
            settings=settings,
            provider="openai",
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            default_model=settings.vision_model,
            fallback_models=settings.vision_fallback_models,
        )
        embed = OpenAICompatibleEmbedAdapter(
            settings=settings,
            provider="openai",
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model_id=settings.embed_model,
        )
        rerank: RerankPort = (
            ResilientRerankAdapter(
                primary=OpenRouterRerankAdapter(
                    settings=settings,
                    api_key=settings.openrouter_api_key,
                    model_id=settings.rerank_model,
                )
            )
            if settings.openrouter_api_key
            else LocalFallbackRerankAdapter()
        )
        return LLMBundle(chat=chat, vision=vision, embed=embed, rerank=rerank)

    raise ValueError(f"Unsupported llm_provider: {settings.llm_provider}")

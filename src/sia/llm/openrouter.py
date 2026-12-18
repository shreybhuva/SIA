"""OpenRouter and OpenAI-compatible HTTP adapters for ChatPort, EmbedPort, and RerankPort."""

from __future__ import annotations

import base64
import json
import math
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from sia.config import Settings
from sia.llm.ports import (
    Attachment,
    ChatMessage,
    ChatResponse,
    LLMUsage,
    RankedItem,
    RerankPort,
    ToolCallRequest,
    ToolDefinition,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    """Raised when an external LLM/embedding/rerank provider fails after retries."""


def _render_pdf_pages_base64(pdf_path: Path, max_pages: int = 5) -> list[str]:
    """Render up to `max_pages` PDF pages to base64 PNG strings using `pdftoppm`."""
    with tempfile.TemporaryDirectory(prefix="sia_pdf_") as tmp_dir:
        out_prefix = Path(tmp_dir) / "page"
        subprocess.run(
            ["pdftoppm", "-png", "-r", "150", "-l", str(max_pages), str(pdf_path), str(out_prefix)],
            check=True,
            capture_output=True,
            text=True,
        )
        pngs = sorted(Path(tmp_dir).glob("page-*.png"))
        return [base64.b64encode(p.read_bytes()).decode("ascii") for p in pngs]


def _serialize_attachments(
    attachments: list[Attachment],
    *,
    force_pdf_as_images: bool = False,
    pdf_render_max_pages: int = 5,
) -> list[dict[str, Any]]:
    """Serialize PDF/image attachments into Chat Completions multimodal content blocks."""
    parts: list[dict[str, Any]] = []
    for att in attachments:
        if att.kind == "image":
            b64 = base64.b64encode(att.path.read_bytes()).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{att.mime_type};base64,{b64}"},
                }
            )
        elif att.kind == "pdf":
            if force_pdf_as_images:
                for img_b64 in _render_pdf_pages_base64(att.path, max_pages=pdf_render_max_pages):
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        }
                    )
            else:
                b64 = base64.b64encode(att.path.read_bytes()).decode("ascii")
                parts.append(
                    {
                        "type": "file",
                        "file": {
                            "filename": att.path.name,
                            "file_data": f"data:application/pdf;base64,{b64}",
                        },
                    }
                )
    return parts


def _serialize_messages(
    messages: list[ChatMessage],
    *,
    force_pdf_as_images: bool = False,
    pdf_render_max_pages: int = 5,
) -> list[dict[str, Any]]:
    """Convert `ChatMessage` sequence into OpenAI/OpenRouter wire format."""
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if msg.attachments:
            content: Any = [{"type": "text", "text": msg.content}] + _serialize_attachments(
                msg.attachments,
                force_pdf_as_images=force_pdf_as_images,
                pdf_render_max_pages=pdf_render_max_pages,
            )
        else:
            content = msg.content

        entry: dict[str, Any] = {"role": msg.role, "content": content}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in msg.tool_calls
            ]
        if msg.tool_call_id:
            entry["tool_call_id"] = msg.tool_call_id
        if msg.name:
            entry["name"] = msg.name
        serialized.append(entry)
    return serialized


def _backoff_sleep(attempt: int) -> None:
    """Sleep with bounded exponential backoff and jitter between retries."""
    delay = min(8.0, 0.5 * (2**attempt)) + random.uniform(0.05, 0.35)
    time.sleep(delay)


class _HttpRetryMixin:
    """Shared HTTP retry and header helper for OpenRouter/OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        settings: Settings,
        provider: str,
        base_url: str,
        api_key: str,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._provider = provider
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=settings.request_timeout_s)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._provider == "openrouter":
            headers["HTTP-Referer"] = self._settings.openrouter_site_url
            headers["X-Title"] = self._settings.openrouter_app_name
        return headers

    def _post_with_retries(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], float]:
        url = f"{self._base_url}/{path.lstrip('/')}"
        last_exc: Exception | None = None
        for attempt in range(self._settings.max_retries):
            started = time.perf_counter()
            try:
                resp = self._client.post(url, headers=self._headers(), json=payload)
                latency_ms = (time.perf_counter() - started) * 1000.0
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    last_exc = ProviderError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    if attempt + 1 < self._settings.max_retries:
                        _backoff_sleep(attempt)
                        continue
                    raise last_exc
                if resp.status_code >= 400:
                    raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                return resp.json(), latency_ms
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < self._settings.max_retries:
                    _backoff_sleep(attempt)
                    continue
                raise ProviderError(f"Transport error calling {url}: {exc}") from exc
        raise ProviderError(f"Exhausted retries calling {url}: {last_exc}")


class OpenAICompatibleChatAdapter(_HttpRetryMixin):
    """ChatPort implementation supporting OpenRouter (:free/paid) and direct OpenAI APIs."""

    def __init__(
        self,
        *,
        settings: Settings,
        provider: str,
        base_url: str,
        api_key: str,
        default_model: str,
        fallback_models: list[str] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            settings=settings,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            client=client,
        )
        self._default_model = default_model
        self._fallback_models = fallback_models or []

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
        primary = model or self._default_model
        candidates = [primary]
        for fb in fallback_models if fallback_models is not None else self._fallback_models:
            if fb not in candidates:
                candidates.append(fb)

        has_pdf = any(att.kind == "pdf" for m in messages for att in m.attachments)
        errors: list[str] = []

        for idx, candidate_model in enumerate(candidates):
            self._settings.ensure_model_allowed(candidate_model, provider=self._provider)
            try:
                resp, latency_ms = self._invoke_single_model(
                    candidate_model=candidate_model,
                    messages=messages,
                    tools=tools,
                    json_mode=json_mode,
                    temperature=temperature,
                    has_pdf=has_pdf,
                )
                return self._parse_response(
                    data=resp,
                    latency_ms=latency_ms,
                    model_used=candidate_model,
                    fallback_from=primary if idx > 0 else None,
                )
            except ProviderError as exc:
                errors.append(f"{candidate_model}: {exc}")
                continue

        raise ProviderError("All candidate chat models failed: " + " | ".join(errors))

    def _invoke_single_model(
        self,
        *,
        candidate_model: str,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None,
        json_mode: bool,
        temperature: float,
        has_pdf: bool,
    ) -> tuple[dict[str, Any], float]:
        payload: dict[str, Any] = {
            "model": candidate_model,
            "messages": _serialize_messages(
                messages,
                force_pdf_as_images=(self._provider == "openai" and has_pdf),
                pdf_render_max_pages=self._settings.pdf_render_max_pages,
            ),
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [t.to_openai_tool() for t in tools]
            payload["tool_choice"] = "auto"
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            return self._post_with_retries("/chat/completions", payload)
        except ProviderError as exc:
            err_msg = str(exc)
            # Retry without response_format if a `:free` provider rejects json_object mode.
            if json_mode and "response_format" in payload and "400" in err_msg:
                retry_payload = dict(payload)
                retry_payload.pop("response_format", None)
                return self._post_with_retries("/chat/completions", retry_payload)
            # If raw PDF `file` attachment was rejected on OpenRouter, fall back to PNG pages.
            if has_pdf and self._provider == "openrouter" and "400" in err_msg:
                img_payload = dict(payload)
                img_payload["messages"] = _serialize_messages(
                    messages,
                    force_pdf_as_images=True,
                    pdf_render_max_pages=self._settings.pdf_render_max_pages,
                )
                return self._post_with_retries("/chat/completions", img_payload)
            raise

    def _parse_response(
        self,
        *,
        data: dict[str, Any],
        latency_ms: float,
        model_used: str,
        fallback_from: str | None,
    ) -> ChatResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"Missing choices in response: {data}")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )

        parsed_tools: list[ToolCallRequest] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            parsed_tools.append(
                ToolCallRequest(
                    call_id=str(raw_tc.get("id") or "tc-1"),
                    name=str(fn.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )

        usage_raw = data.get("usage") or {}
        actual_cost = 0.0
        if self._settings.paid_model:
            actual_cost = float(usage_raw.get("cost") or 0.0)

        usage = LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            actual_cost_usd=actual_cost,
            latency_ms=latency_ms,
            model_used=model_used,
            fallback_from=fallback_from,
        )
        return ChatResponse(content=str(content), tool_calls=parsed_tools, usage=usage)


class OpenAICompatibleEmbedAdapter(_HttpRetryMixin):
    """EmbedPort implementation calling OpenRouter `/embeddings` or OpenAI `/embeddings`."""

    def __init__(
        self,
        *,
        settings: Settings,
        provider: str,
        base_url: str,
        api_key: str,
        model_id: str,
        batch_size: int | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            settings=settings,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            client=client,
        )
        self._model_id = model_id
        self._batch_size = batch_size or settings.embed_batch_size

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, texts: list[str]) -> tuple[list[list[float]], LLMUsage]:
        if not texts:
            return [], LLMUsage(model_used=self._model_id)
        self._settings.ensure_model_allowed(self._model_id, provider=self._provider)

        all_vectors: list[list[float]] = []
        total_prompt = 0
        total_latency = 0.0

        for start in range(0, len(texts), self._batch_size):
            chunk = texts[start : start + self._batch_size]
            payload = {
                "model": self._model_id,
                "input": chunk,
                "encoding_format": "float",
            }
            data, latency_ms = self._post_with_retries("/embeddings", payload)
            total_latency += latency_ms
            usage_raw = data.get("usage") or {}
            total_prompt += int(usage_raw.get("prompt_tokens") or 0)
            items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
            if len(items) != len(chunk):
                raise ProviderError(f"Expected {len(chunk)} embeddings, got {len(items)}")
            all_vectors.extend(list(item["embedding"]) for item in items)

        return all_vectors, LLMUsage(
            prompt_tokens=total_prompt,
            completion_tokens=0,
            actual_cost_usd=0.0,
            latency_ms=total_latency,
            model_used=self._model_id,
        )


class OpenRouterRerankAdapter(_HttpRetryMixin):
    """RerankPort implementation calling OpenRouter `POST /api/v1/rerank`."""

    def __init__(
        self,
        *,
        settings: Settings,
        api_key: str,
        model_id: str,
        base_url: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            settings=settings,
            provider="openrouter",
            base_url=base_url or settings.openrouter_base_url,
            api_key=api_key,
            client=client,
        )
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> tuple[list[RankedItem], LLMUsage]:
        if not documents:
            return [], LLMUsage(model_used=self._model_id)
        self._settings.ensure_model_allowed(self._model_id, provider="openrouter")
        payload: dict[str, Any] = {
            "model": self._model_id,
            "query": query,
            "documents": documents,
        }
        if top_n is not None:
            payload["top_n"] = top_n
        data, latency_ms = self._post_with_retries("/rerank", payload)
        results = data.get("results") or []
        ranked = [
            RankedItem(index=int(r["index"]), relevance_score=float(r["relevance_score"]))
            for r in results
        ]
        ranked.sort(key=lambda item: item.relevance_score, reverse=True)
        usage_raw = data.get("usage") or {}
        return ranked, LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=0,
            actual_cost_usd=0.0,
            latency_ms=latency_ms,
            model_used=self._model_id,
        )


class LocalFallbackRerankAdapter:
    """Deterministic zero-network reranker using token overlap + phrase matching."""

    @property
    def model_id(self) -> str:
        return "local-lexical-rerank"

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> tuple[list[RankedItem], LLMUsage]:
        if not documents:
            return [], LLMUsage(model_used=self.model_id)
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored: list[RankedItem] = []
        for idx, doc in enumerate(documents):
            d_tokens = set(re.findall(r"[a-z0-9]+", doc.lower()))
            overlap = len(q_tokens & d_tokens)
            denom = math.sqrt(max(1, len(q_tokens)) * max(1, len(d_tokens)))
            score = overlap / denom if q_tokens else 0.0
            if query.lower().strip() and query.lower().strip() in doc.lower():
                score += 0.25
            scored.append(RankedItem(index=idx, relevance_score=round(min(1.0, score), 6)))
        scored.sort(key=lambda x: x.relevance_score, reverse=True)
        if top_n is not None:
            scored = scored[:top_n]
        return scored, LLMUsage(model_used=self.model_id)


class ResilientRerankAdapter:
    """Wraps a primary `RerankPort` with automatic fallback to `LocalFallbackRerankAdapter`."""

    def __init__(self, primary: RerankPort, fallback: RerankPort | None = None) -> None:
        self._primary = primary
        self._fallback = fallback or LocalFallbackRerankAdapter()

    @property
    def model_id(self) -> str:
        return self._primary.model_id

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> tuple[list[RankedItem], LLMUsage]:
        try:
            return self._primary.rerank(query, documents, top_n=top_n)
        except Exception:
            items, usage = self._fallback.rerank(query, documents, top_n=top_n)
            return items, LLMUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                actual_cost_usd=0.0,
                latency_ms=usage.latency_ms,
                model_used=usage.model_used,
                fallback_from=self._primary.model_id,
            )

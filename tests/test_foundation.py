"""Tests for config guardrails, schemas, observability tracer, LLM ports, and UI isolation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from sia.config import PaidModelDisallowedError, get_settings
from sia.llm.factory import (
    DeterministicHashEmbedAdapter,
    MockChatAdapter,
    build_llm_bundle,
)
from sia.llm.openrouter import (
    LocalFallbackRerankAdapter,
    OpenAICompatibleChatAdapter,
    OpenAICompatibleEmbedAdapter,
    OpenRouterRerankAdapter,
    ResilientRerankAdapter,
)
from sia.llm.ports import (
    Attachment,
    ChatMessage,
    ChatResponse,
    LLMUsage,
    ToolCallRequest,
    ToolDefinition,
)
from sia.llm.runner import AgentRunner, AgentSpec
from sia.observability.tracer import TraceRecorder
from sia.schemas import AssetRecord, BusinessContext, CommonMetadata


class _SampleOutput(BaseModel):
    answer: str
    score: float


class _ReadToolArgs(BaseModel):
    item: str


def test_core_modules_never_import_ui_frameworks() -> None:
    """Enforce strict architectural isolation: zero streamlit/fastapi imports in core src/sia."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "sia"
    forbidden = {"streamlit", "fastapi", "starlette"}
    violations: list[str] = []

    for py_file in src_root.rglob("*.py"):
        if "ui" in py_file.relative_to(src_root).parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append(f"{py_file}: from {node.module} import ...")

    assert violations == []


def test_paid_model_guardrail() -> None:
    """Block paid OpenRouter models and OpenAI provider unless paid_model=True."""
    settings = get_settings(openrouter_api_key="or-test", paid_model=False)
    settings.ensure_model_allowed("nvidia/nemotron-3.5-super-vl:free", provider="openrouter")
    settings.ensure_model_allowed("openrouter/free", provider="openrouter")

    with pytest.raises(PaidModelDisallowedError):
        settings.ensure_model_allowed("openai/gpt-4o-mini", provider="openrouter")

    with pytest.raises(PaidModelDisallowedError):
        build_llm_bundle(
            get_settings(llm_provider="openai", openai_api_key="sk-test", paid_model=False)
        )

    paid_settings = get_settings(
        llm_provider="openai",
        openai_api_key="sk-test",
        paid_model=True,
        chat_model="gpt-4o-mini",
        embed_model="text-embedding-3-small",
    )
    bundle = build_llm_bundle(paid_settings)
    assert bundle.embed.model_id == "text-embedding-3-small"


def test_toml_config_loading_and_precedence(tmp_path: Path, monkeypatch) -> None:
    """Verify config.toml drives models/thresholds and CLI/env overrides take precedence."""
    default_cfg = get_settings()
    assert default_cfg.paid_model is False
    assert default_cfg.llm_provider == "openrouter"
    assert default_cfg.embed_model == "nvidia/nemotron-3.5-embed-8b:free"
    assert default_cfg.candidate_pool_limit == 25

    custom_toml = tmp_path / "custom_config.toml"
    custom_toml.write_text(
        """
[llm]
provider = "openai"
paid_model = true

[models]
chat_model = "gpt-4o-mini"
embed_model = "text-embedding-3-small"
rerank_model = "cohere/rerank-v3.5"

[retrieval]
candidate_pool_limit = 40
no_match_threshold = 0.42
rrf_k = 45
""",
        encoding="utf-8",
    )
    custom = get_settings(config_file=custom_toml, openai_api_key="sk-custom")
    assert custom.llm_provider == "openai"
    assert custom.paid_model is True
    assert custom.chat_model == "gpt-4o-mini"
    assert custom.embed_model == "text-embedding-3-small"
    assert custom.candidate_pool_limit == 40
    assert custom.no_match_threshold == 0.42
    assert custom.rrf_k == 45

    # Explicit env var overrides TOML file.
    monkeypatch.setenv("SIA_CONFIG_FILE", str(custom_toml))
    monkeypatch.setenv("SIA_CHAT_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    env_overridden = get_settings()
    assert env_overridden.chat_model == "nvidia/nemotron-3.5-super-vl:free"
    assert env_overridden.candidate_pool_limit == 40


def test_schemas_three_block_roundtrip() -> None:
    record = AssetRecord(
        asset_id="SIA-T001",
        common=CommonMetadata(
            asset_id="SIA-T001",
            er_number="ER-2041",
            title="Test Deck",
            asset_type="deck",
            file_name="test.pptx",
            location="drives/EMEA/test.pptx",
        ),
        business_context=BusinessContext(
            industry=["Manufacturing > Automotive"],
            solution_area=["Predictive Maintenance"],
            persona=["CIO"],
            asset_purpose="Pitch",
            customer="Confidential",
        ),
        asset_specific={"slide_count": 9, "has_speaker_notes": True},
    )
    assert record.review_status == "PENDING_REVIEW"
    assert record.common.er_number == "ER-2041"


def test_tracer_records_latency_tokens_and_errors() -> None:
    captured = []
    tracer = TraceRecorder(sink=captured.append)
    tid = tracer.new_trace_id("ing")

    with tracer.step(
        trace_id=tid, flow="ingestion", subject="SIA-T001", step_name="tag", tool_or_model="m:free"
    ) as handle:
        handle.record_usage(prompt_tokens=1000, completion_tokens=500, actual_cost_usd=0.0)

    assert len(captured) == 1
    assert captured[0].actual_cost_usd == 0.0
    assert captured[0].estimated_equivalent_cost_usd > 0.0

    with pytest.raises(RuntimeError):
        with tracer.step(
            trace_id=tid, flow="ingestion", subject="SIA-T001", step_name="fail", tool_or_model="x"
        ):
            raise RuntimeError("boom")
    assert captured[-1].status == "error"


def test_agent_runner_tool_loop_and_repair_retry() -> None:
    tracer = TraceRecorder()
    mock_chat = MockChatAdapter(
        responses=[
            ChatResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(call_id="c1", name="read_item", arguments={"item": "readme"})
                ],
                usage=LLMUsage(prompt_tokens=20, completion_tokens=10, model_used="mock:free"),
            ),
            # First final response has invalid JSON schema (missing score) -> triggers repair retry
            '{"answer": "done"}',
            '```json\n{"answer": "read readme ok", "score": 0.92}\n```',
        ]
    )
    tool = ToolDefinition(
        name="read_item",
        description="Read item",
        parameters_schema=_ReadToolArgs,
        handler=lambda args: f"content:{args.item}",
    )
    runner = AgentRunner(mock_chat, tracer=tracer)
    spec = AgentSpec(
        name="repo_worker",
        system_prompt="Inspect item.",
        output_schema=_SampleOutput,
        tools=[tool],
        max_steps=3,
    )
    out = runner.run(spec, user_prompt="go", trace_id="tr-1", subject="repo-1")
    assert out == _SampleOutput(answer="read readme ok", score=0.92)
    step_names = [s.step_name for s in tracer.steps]
    assert "tool:read_item" in step_names


def test_openrouter_adapters_mock_transport_and_fallbacks(tmp_path: Path) -> None:
    pdf_file = tmp_path / "scan.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/chat/completions"):
            seen_models.append(body["model"])
            # First model returns 429, fallback succeeds.
            if body["model"] == "primary/model:free":
                return httpx.Response(429, json={"error": "rate limited"})
            # Verify raw PDF `file` attachment format.
            content_parts = body["messages"][0]["content"]
            assert any(p.get("type") == "file" for p in content_parts)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                },
            )
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}],
                    "usage": {"prompt_tokens": 8},
                },
            )
        if request.url.path.endswith("/rerank"):
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    settings = get_settings(openrouter_api_key="or-key", max_retries=1)

    chat = OpenAICompatibleChatAdapter(
        settings=settings,
        provider="openrouter",
        base_url=settings.openrouter_base_url,
        api_key="or-key",
        default_model="primary/model:free",
        fallback_models=["backup/model:free"],
        client=client,
    )
    resp = chat.complete(
        [
            ChatMessage(
                role="user",
                content="Read PDF",
                attachments=[Attachment(pdf_file, "application/pdf", "pdf")],
            )
        ]
    )
    assert seen_models == ["primary/model:free", "backup/model:free"]
    assert resp.usage.fallback_from == "primary/model:free"
    assert resp.usage.actual_cost_usd == 0.0

    embed = OpenAICompatibleEmbedAdapter(
        settings=settings,
        provider="openrouter",
        base_url=settings.openrouter_base_url,
        api_key="or-key",
        model_id="nvidia/nemotron-3.5-embed-8b:free",
        client=client,
    )
    vecs, e_usage = embed.embed(["predictive maintenance"])
    assert vecs == [[0.1, 0.2, 0.3]]
    assert e_usage.model_used == "nvidia/nemotron-3.5-embed-8b:free"

    resilient_rerank = ResilientRerankAdapter(
        primary=OpenRouterRerankAdapter(
            settings=settings,
            api_key="or-key",
            model_id="nvidia/nemotron-3.5-rerank-8b:free",
            client=client,
        ),
        fallback=LocalFallbackRerankAdapter(),
    )
    ranked, r_usage = resilient_rerank.rerank(
        "predictive maintenance",
        ["unrelated banking doc", "predictive maintenance connected vehicles"],
    )
    assert ranked[0].index == 1
    assert r_usage.fallback_from == "nvidia/nemotron-3.5-rerank-8b:free"


def test_deterministic_hash_embed_normalized() -> None:
    embedder = DeterministicHashEmbedAdapter(dims=64)
    vecs, _ = embedder.embed(["connected vehicle predictive maintenance"])
    assert len(vecs) == 1
    assert len(vecs[0]) == 64
    assert sum(v * v for v in vecs[0]) == pytest.approx(1.0, abs=1e-6)

"""Runtime container factory cached for the Streamlit UI layer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from sia.config import Settings, get_settings
from sia.discovery import DiscoveryService, load_users
from sia.ingestion import IngestionService
from sia.llm import build_llm_bundle
from sia.observability import TraceRecorder
from sia.schemas import UserContext
from sia.store import AssetStore


@dataclass
class UIRuntime:
    """Typed handle exposing core services to Streamlit views."""

    settings: Settings
    store: AssetStore
    ingestion: IngestionService
    discovery: DiscoveryService
    users: dict[str, UserContext]


@st.cache_resource(show_spinner=False)
def get_ui_runtime(
    db_path: str,
    provider: str,
    paid_model: bool,
    chat_model: str,
    vision_model: str,
    config_mtime: float = 0.0,
) -> UIRuntime:
    """Create or reuse cached core services for the active configuration."""
    _ = config_mtime
    settings = get_settings(
        db_path=Path(db_path),
        llm_provider=provider,
        paid_model=paid_model,
        chat_model=chat_model,
        vision_model=vision_model,
    )
    store = AssetStore(settings.resolved_db_path())
    tracer = TraceRecorder(
        sink=store.record_trace_step,
        est_prompt_usd_per_1m=settings.est_prompt_usd_per_1m,
        est_completion_usd_per_1m=settings.est_completion_usd_per_1m,
    )
    bundle = build_llm_bundle(settings)
    ingestion = IngestionService(
        settings=settings,
        store=store,
        chat_port=bundle.chat,
        vision_port=bundle.vision,
        embed_port=bundle.embed,
        tracer=tracer,
    )
    discovery = DiscoveryService(
        settings=settings,
        store=store,
        chat_port=bundle.chat,
        embed_port=bundle.embed,
        rerank_port=bundle.rerank,
        tracer=tracer,
    )
    users = load_users(settings.resolved_users_path())
    return UIRuntime(
        settings=settings,
        store=store,
        ingestion=ingestion,
        discovery=discovery,
        users=users,
    )

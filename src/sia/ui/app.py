"""Streamlit entrypoint for Sales Intelligence Agents (pure presentation layer)."""

from __future__ import annotations

import streamlit as st

from sia.config import get_settings
from sia.ui.context import get_ui_runtime
from sia.ui.views import (
    render_catalog_tab,
    render_discovery_tab,
    render_ingestion_tab,
    render_observability_tab,
)


def main() -> None:
    """Render the Streamlit application delegating all work to core services."""
    st.set_page_config(page_title="Sales Intelligence Agents", layout="wide")
    st.title("Sales Intelligence Agents (SIA)")

    base_settings = get_settings()
    with st.sidebar:
        st.header("Runtime & Identity")
        provider = st.selectbox(
            "LLM Provider",
            ["openrouter", "mock", "openai"],
            index=["openrouter", "mock", "openai"].index(base_settings.llm_provider),
        )
        paid_model = st.checkbox(
            "Allow Paid Models (paid_model)",
            value=base_settings.paid_model,
            help="Keep unchecked to enforce zero-cost :free OpenRouter models only.",
        )
        chat_model = st.text_input("Chat Model", value=base_settings.chat_model)
        vision_model = st.text_input("Vision Model", value=base_settings.vision_model)
        db_path = st.text_input("SQLite Store Path", value=str(base_settings.resolved_db_path()))

    cfg_path = base_settings.project_root / "config.toml"
    cfg_mtime = cfg_path.stat().st_mtime if cfg_path.is_file() else 0.0
    try:
        runtime = get_ui_runtime(db_path, provider, paid_model, chat_model, vision_model, cfg_mtime)
    except Exception as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    with st.sidebar:
        user_ids = list(runtime.users.keys())
        selected_uid = st.selectbox(
            "Active User",
            user_ids,
            format_func=lambda uid: (
                f"{uid} — {runtime.users[uid].name} ({runtime.users[uid].role})"
            ),
        )
        active_user = runtime.users[selected_uid]
        st.caption(f"Groups: `{', '.join(active_user.groups)}`")
        st.divider()
        st.metric("Approved Assets", len(runtime.ingestion.list_assets(approved_only=True)))
        st.metric("Pending Review", len(runtime.ingestion.list_pending_drafts()))
        st.metric("Content Gaps", len(runtime.store.list_content_gaps()))

    tab_disc, tab_ing, tab_cat, tab_obs = st.tabs(
        [
            "Discovery Copilot",
            "Ingestion & Review",
            "Catalog & Lineage",
            "Observability & Gaps",
        ]
    )
    with tab_disc:
        render_discovery_tab(runtime, active_user)
    with tab_ing:
        render_ingestion_tab(runtime, active_user)
    with tab_cat:
        render_catalog_tab(runtime, active_user)
    with tab_obs:
        render_observability_tab(runtime)


if __name__ == "__main__":
    main()

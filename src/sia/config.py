"""Application configuration loader combining config.toml, .env, env vars, and guardrails."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


def _default_project_root() -> Path:
    """Resolve repository root relative to this module."""
    return Path(__file__).resolve().parents[2]


class PaidModelDisallowedError(ValueError):
    """Raised when a paid model or provider is requested while paid_model=False."""


def _flatten_toml_sections(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten `[paths]`, `[llm]`, `[models]`, etc. from `config.toml` into Settings fields."""
    flat: dict[str, Any] = {}
    section_aliases = {
        ("llm", "provider"): "llm_provider",
    }
    for key, val in raw.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                target_key = section_aliases.get((key, sub_key), sub_key)
                flat[target_key] = sub_val
        else:
            flat[key] = val
    return flat


class _TomlConfigSource(PydanticBaseSettingsSource):
    """Pydantic Settings source loading defaults from `config.toml` via stdlib `tomllib`."""

    def __init__(self, settings_cls: type[BaseSettings], config_path: Path | None = None) -> None:
        super().__init__(settings_cls)
        self._explicit_path = config_path
        self._loaded: dict[str, Any] | None = None

    def _resolve_path(self) -> Path | None:
        if self._explicit_path is not None:
            return self._explicit_path
        env_path = os.getenv("SIA_CONFIG_FILE")
        if env_path:
            return Path(env_path)
        default_path = _default_project_root() / "config.toml"
        return default_path if default_path.is_file() else None

    def _data(self) -> dict[str, Any]:
        if self._loaded is None:
            path = self._resolve_path()
            if path is not None and path.is_file():
                with path.open("rb") as fh:
                    raw = tomllib.load(fh)
                self._loaded = _flatten_toml_sections(raw)
            else:
                self._loaded = {}
        return self._loaded

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        data = self._data()
        return data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data())


class Settings(BaseSettings):
    """Central settings loaded from `config.toml`, `.env`, env vars, and explicit overrides.

    Precedence (highest to lowest):
    1. Explicit keyword arguments (`get_settings(...)` / CLI flags)
    2. Environment variables (`SIA_*`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`)
    3. `.env` file
    4. `config.toml` (or custom path via `config_file` / `SIA_CONFIG_FILE`)
    5. Class field defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="SIA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    project_root: Path = Field(default_factory=_default_project_root)
    config_file: Path | None = None
    data_dir: Path | None = None
    db_path: Path | None = None
    reference_users_path: Path | None = None
    reference_access_rules_path: Path | None = None

    # Provider & paid-model safety guardrail
    llm_provider: Literal["openrouter", "openai", "mock"] = "openrouter"
    paid_model: bool = False

    openrouter_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "SIA_OPENROUTER_API_KEY"),
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_name: str = "Sales-Intelligence-Agents"
    openrouter_site_url: str = "https://localhost"

    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "SIA_OPENAI_API_KEY"),
    )
    openai_base_url: str = "https://api.openai.com/v1"

    # Configurable model slots (OpenRouter :free defaults; overridden by config.toml)
    chat_model: str = "nvidia/nemotron-3.5-super-vl:free"
    chat_fallback_models: list[str] = Field(
        default_factory=lambda: [
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "openrouter/free",
        ]
    )
    vision_model: str = "nvidia/nemotron-3.5-super-vl:free"
    vision_fallback_models: list[str] = Field(
        default_factory=lambda: [
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "openrouter/free",
        ]
    )
    embed_model: str = "nvidia/nemotron-3.5-embed-8b:free"
    rerank_model: str = "nvidia/nemotron-3.5-rerank-8b:free"

    # Reference USD per 1M tokens for Scale & Cost projection when using :free
    est_prompt_usd_per_1m: float = 0.15
    est_completion_usd_per_1m: float = 0.60

    # Agent & HTTP budgets
    request_timeout_s: float = 60.0
    max_retries: int = 3
    code_agent_max_steps: int = 3
    deck_agent_max_steps: int = 2
    embed_batch_size: int = 16

    # Extraction compaction & PDF vision limits
    compact_max_chars: int = 14000
    repo_seed_max_chars: int = 12000
    scanned_chars_per_page_threshold: float = 50.0
    pdf_render_max_pages: int = 5

    # Retrieval & scoring thresholds
    low_confidence_threshold: float = 0.75
    no_match_threshold: float = 0.35
    candidate_pool_limit: int = 25
    default_top_k: int = 5
    rrf_k: int = 60

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        explicit_cfg = getattr(init_settings, "init_kwargs", {}).get("config_file")
        toml_source = _TomlConfigSource(
            settings_cls,
            config_path=Path(explicit_cfg) if explicit_cfg else None,
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            toml_source,
            file_secret_settings,
        )

    @field_validator("chat_fallback_models", "vision_fallback_models", mode="before")
    @classmethod
    def _split_csv_models(cls, value: object) -> object:
        """Allow comma-separated env var strings for fallback model lists."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def _resolve_relative(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.project_root / path)

    def resolved_data_dir(self) -> Path:
        """Return persistent runtime data directory path."""
        return (
            self._resolve_relative(self.data_dir) if self.data_dir else (self.project_root / "data")
        )

    def resolved_db_path(self) -> Path:
        """Return SQLite database path."""
        return (
            self._resolve_relative(self.db_path)
            if self.db_path
            else (self.resolved_data_dir() / "sia.db")
        )

    def resolved_users_path(self) -> Path:
        """Return reference users CSV path."""
        if self.reference_users_path:
            return self._resolve_relative(self.reference_users_path)
        return self.project_root / "SIA_Starter_Pack" / "reference" / "users.csv"

    def resolved_access_rules_path(self) -> Path:
        """Return reference access rules path."""
        if self.reference_access_rules_path:
            return self._resolve_relative(self.reference_access_rules_path)
        return self.project_root / "SIA_Starter_Pack" / "reference" / "access_rules.txt"

    @staticmethod
    def is_free_openrouter_model(model_id: str) -> bool:
        """Check whether an OpenRouter model identifier is a zero-cost `:free` tier model."""
        normalized = model_id.strip()
        return normalized == "openrouter/free" or normalized.endswith(":free")

    def ensure_model_allowed(self, model_id: str, provider: str | None = None) -> None:
        """Enforce `paid_model=False` guardrail before making any external model call."""
        active_provider = provider or self.llm_provider
        if active_provider == "mock" or self.paid_model:
            return
        if active_provider == "openrouter" and self.is_free_openrouter_model(model_id):
            return
        raise PaidModelDisallowedError(
            f"Blocked model '{model_id}' on provider '{active_provider}' because "
            "paid_model=False. Set `paid_model = true` in config.toml (or SIA_PAID_MODEL=true) "
            "to explicitly allow paid models."
        )


def get_settings(**overrides: object) -> Settings:
    """Instantiate validated Settings with optional keyword overrides."""
    return Settings(**overrides)

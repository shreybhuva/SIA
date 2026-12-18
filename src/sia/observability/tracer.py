"""Step-level observability tracer recording latency, tokens, fallbacks, and cost."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

from sia.schemas import AgentTraceStep

TraceSink = Callable[[AgentTraceStep], None]


class TraceStepHandle:
    """Mutable handle populated inside a `TraceRecorder.step(...)` block."""

    def __init__(self, tool_or_model: str) -> None:
        self.tool_or_model = tool_or_model
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.actual_cost_usd = 0.0
        self.status: Literal["ok", "fallback", "error", "skipped"] = "ok"
        self.fallback_from: str | None = None
        self.details: dict[str, Any] = {}

    def record_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        actual_cost_usd: float = 0.0,
        model: str | None = None,
        fallback_from: str | None = None,
    ) -> None:
        """Attach token counts, cost, and optional model fallback info to this step."""
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.actual_cost_usd += actual_cost_usd
        if model:
            self.tool_or_model = model
        if fallback_from:
            self.fallback_from = fallback_from
            self.status = "fallback"


class TraceRecorder:
    """Captures structured `AgentTraceStep` telemetry across ingestion and discovery flows.

    Traces are always buffered in memory and optionally forwarded to a persistence sink
    (such as SQLite) so tests run purely in memory without DB side effects.
    """

    def __init__(
        self,
        *,
        sink: TraceSink | None = None,
        est_prompt_usd_per_1m: float = 0.15,
        est_completion_usd_per_1m: float = 0.60,
    ) -> None:
        self._sink = sink
        self._est_prompt_usd_per_1m = est_prompt_usd_per_1m
        self._est_completion_usd_per_1m = est_completion_usd_per_1m
        self.steps: list[AgentTraceStep] = []

    @staticmethod
    def new_trace_id(prefix: str = "tr") -> str:
        """Generate a short unique trace identifier."""
        return f"{prefix}-{uuid.uuid4().hex[:12]}"

    def estimate_equivalent_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate reference commercial API cost for Scale & Cost reporting."""
        prompt_cost = (prompt_tokens / 1_000_000.0) * self._est_prompt_usd_per_1m
        completion_cost = (completion_tokens / 1_000_000.0) * self._est_completion_usd_per_1m
        return round(prompt_cost + completion_cost, 8)

    def emit(
        self,
        *,
        trace_id: str,
        flow: Literal["ingestion", "discovery", "eval"],
        subject: str,
        step_name: str,
        tool_or_model: str,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        actual_cost_usd: float = 0.0,
        status: Literal["ok", "fallback", "error", "skipped"] = "ok",
        fallback_from: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AgentTraceStep:
        """Create, buffer, and forward an `AgentTraceStep` event."""
        step = AgentTraceStep(
            step_id=f"st-{uuid.uuid4().hex[:12]}",
            trace_id=trace_id,
            flow=flow,
            subject=subject,
            step_name=step_name,
            tool_or_model=tool_or_model,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            actual_cost_usd=round(actual_cost_usd, 8),
            estimated_equivalent_cost_usd=self.estimate_equivalent_cost(
                prompt_tokens, completion_tokens
            ),
            status=status,
            fallback_from=fallback_from,
            details=details or {},
        )
        self.steps.append(step)
        if self._sink is not None:
            self._sink(step)
        return step

    @contextmanager
    def step(
        self,
        *,
        trace_id: str,
        flow: Literal["ingestion", "discovery", "eval"],
        subject: str,
        step_name: str,
        tool_or_model: str,
    ) -> Iterator[TraceStepHandle]:
        """Time a pipeline step and emit an `AgentTraceStep` on exit (even on error)."""
        handle = TraceStepHandle(tool_or_model=tool_or_model)
        started = time.perf_counter()
        try:
            yield handle
        except Exception as exc:
            handle.status = "error"
            handle.details["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.emit(
                trace_id=trace_id,
                flow=flow,
                subject=subject,
                step_name=step_name,
                tool_or_model=handle.tool_or_model,
                latency_ms=elapsed_ms,
                prompt_tokens=handle.prompt_tokens,
                completion_tokens=handle.completion_tokens,
                actual_cost_usd=handle.actual_cost_usd,
                status=handle.status,
                fallback_from=handle.fallback_from,
                details=handle.details,
            )

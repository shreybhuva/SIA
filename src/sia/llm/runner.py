"""Bounded agent execution loop with structured Pydantic outputs and schema-repair retries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from sia.llm.ports import Attachment, ChatMessage, ChatPort, ToolCallRequest, ToolDefinition
from sia.observability.tracer import TraceRecorder

TOutput = TypeVar("TOutput", bound=BaseModel)


class AgentExecutionError(RuntimeError):
    """Raised when an agent fails to produce valid structured output within budget."""


@dataclass(frozen=True)
class AgentSpec[TOutput: BaseModel]:
    """Declarative specification for a bounded specialist agent."""

    name: str
    system_prompt: str
    output_schema: type[TOutput]
    model: str | None = None
    fallback_models: list[str] = field(default_factory=list)
    tools: list[ToolDefinition] = field(default_factory=list)
    max_steps: int = 3
    temperature: float = 0.0


def extract_json_payload(raw_text: str) -> Any:
    """Extract a JSON object or array from raw model text, stripping markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Recover if the model prefixed/suffixed prose around a top-level JSON block.
        start_obj = cleaned.find("{")
        end_obj = cleaned.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            return json.loads(cleaned[start_obj : end_obj + 1])
        raise


def _parse_text_tool_call(
    content: str, available_tools: dict[str, ToolDefinition]
) -> ToolCallRequest | None:
    """Recover tool calls when a `:free` model emits JSON `tool_call` text."""
    try:
        payload = extract_json_payload(content)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    tc = payload.get("tool_call")
    if isinstance(tc, dict) and tc.get("name") in available_tools:
        args = tc.get("arguments") or {}
        if isinstance(args, dict):
            return ToolCallRequest(call_id="text-tc-1", name=tc["name"], arguments=args)
    return None


class AgentRunner:
    """Executes bounded tool-using and structured-output agents via `ChatPort`.

    Why a thin custom runner instead of a heavy graph framework:
    free-tier OpenRouter models vary in native `tool_calls` and `response_format`
    support. A 150-line typed loop handles JSON-tool fallbacks, 1-shot Pydantic
    validation repair, and step-level observability cleanly with zero extra deps.
    """

    def __init__(self, chat_port: ChatPort, tracer: TraceRecorder | None = None) -> None:
        self._chat = chat_port
        self._tracer = tracer

    def run(
        self,
        spec: AgentSpec[TOutput],
        *,
        user_prompt: str,
        attachments: list[Attachment] | None = None,
        trace_id: str = "",
        flow: Literal["ingestion", "discovery", "eval"] = "ingestion",
        subject: str = "",
    ) -> TOutput:
        """Run `spec` within `max_steps` and validate final response against `output_schema`."""
        tool_map = {tool.name: tool for tool in spec.tools}
        schema_hint = json.dumps(spec.output_schema.model_json_schema(), indent=2)
        system_content = (
            f"{spec.system_prompt}\n\nReturn valid JSON matching this JSON Schema:\n{schema_hint}"
        )
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system_content),
            ChatMessage(role="user", content=user_prompt, attachments=attachments or []),
        ]

        repair_used = False
        last_error: Exception | None = None

        for step_idx in range(1, spec.max_steps + 1):
            response = self._call_llm(
                spec=spec,
                messages=messages,
                tools=spec.tools or None,
                json_mode=not bool(spec.tools),
                trace_id=trace_id,
                flow=flow,
                subject=subject,
                step_label=f"{spec.name}:step_{step_idx}",
            )

            tool_calls = response.tool_calls
            if not tool_calls and tool_map and response.content:
                recovered = _parse_text_tool_call(response.content, tool_map)
                if recovered is not None:
                    tool_calls = [recovered]

            if tool_calls:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=tool_calls,
                    )
                )
                for tc in tool_calls:
                    tool_output = self._run_tool(
                        tc=tc,
                        tool_map=tool_map,
                        trace_id=trace_id,
                        flow=flow,
                        subject=subject,
                    )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=tool_output,
                            tool_call_id=tc.call_id,
                            name=tc.name,
                        )
                    )
                continue

            parsed, error = self._try_validate(response.content, spec.output_schema)
            if parsed is not None:
                return parsed
            last_error = error
            if not repair_used:
                repair_used = True
                messages.append(ChatMessage(role="assistant", content=response.content))
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "Your JSON failed schema validation. Fix ONLY the invalid structure "
                            f"and return valid JSON only.\nError: {error}"
                        ),
                    )
                )
                continue
            break

        # If max_steps exhausted on tool calls, run one final synthesis turn without tools.
        if spec.tools:
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "Tool inspection budget reached. Output the final JSON matching "
                        "the schema now."
                    ),
                )
            )
            final_resp = self._call_llm(
                spec=spec,
                messages=messages,
                tools=None,
                json_mode=True,
                trace_id=trace_id,
                flow=flow,
                subject=subject,
                step_label=f"{spec.name}:final_synthesis",
            )
            parsed, error = self._try_validate(final_resp.content, spec.output_schema)
            if parsed is not None:
                return parsed
            last_error = error

        raise AgentExecutionError(
            f"Agent '{spec.name}' failed to emit valid {spec.output_schema.__name__}: {last_error}"
        )

    def _call_llm(
        self,
        *,
        spec: AgentSpec[TOutput],
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None,
        json_mode: bool,
        trace_id: str,
        flow: Literal["ingestion", "discovery", "eval"],
        subject: str,
        step_label: str,
    ):
        if self._tracer is None or not trace_id:
            return self._chat.complete(
                messages,
                model=spec.model,
                fallback_models=spec.fallback_models,
                tools=tools,
                json_mode=json_mode,
                temperature=spec.temperature,
            )

        with self._tracer.step(
            trace_id=trace_id,
            flow=flow,
            subject=subject,
            step_name=step_label,
            tool_or_model=spec.model or "default-chat",
        ) as handle:
            resp = self._chat.complete(
                messages,
                model=spec.model,
                fallback_models=spec.fallback_models,
                tools=tools,
                json_mode=json_mode,
                temperature=spec.temperature,
            )
            handle.record_usage(
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
                actual_cost_usd=resp.usage.actual_cost_usd,
                model=resp.usage.model_used or spec.model,
                fallback_from=resp.usage.fallback_from,
            )
            return resp

    def _run_tool(
        self,
        *,
        tc: ToolCallRequest,
        tool_map: dict[str, ToolDefinition],
        trace_id: str,
        flow: Literal["ingestion", "discovery", "eval"],
        subject: str,
    ) -> str:
        tool = tool_map.get(tc.name)
        if tool is None:
            return f"Error: unknown tool '{tc.name}'. Available tools: {sorted(tool_map)}"

        def _invoke() -> str:
            try:
                args_obj = tool.parameters_schema.model_validate(tc.arguments)
                return tool.handler(args_obj)
            except Exception as exc:
                return f"Tool error ({type(exc).__name__}): {exc}"

        if self._tracer is None or not trace_id:
            return _invoke()

        with self._tracer.step(
            trace_id=trace_id,
            flow=flow,
            subject=subject,
            step_name=f"tool:{tc.name}",
            tool_or_model=tc.name,
        ) as handle:
            output = _invoke()
            handle.details["arguments"] = tc.arguments
            if output.startswith("Tool error"):
                handle.status = "error"
            return output

    @staticmethod
    def _try_validate(
        raw_text: str, schema: type[TOutput]
    ) -> tuple[TOutput | None, Exception | None]:
        try:
            payload = extract_json_payload(raw_text)
            return schema.model_validate(payload), None
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return None, exc

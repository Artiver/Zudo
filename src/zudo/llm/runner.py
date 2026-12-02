"""The tool-using chat-completions loop shared by every LLM-driven phase."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from typing import Any

from loguru import logger
from openai import AsyncOpenAI

from ..config import AgentConfig
from .tools import AgentTools, parse_arguments


class AgentRunner:
    """Runs one agent conversation against the chat completions API, executing the tools it calls."""

    def __init__(self, client: AsyncOpenAI, config: AgentConfig, tools: AgentTools):
        self.client = client
        self.config = config
        self.tools = tools

    async def run(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        allowed_tools: Sequence[dict[str, Any]],
    ) -> str:
        """Run one agent conversation and return the final message content.

        When ``allowed_tools`` is empty the request carries no ``tools`` /
        ``tool_choice`` at all (the API rejects an empty tool list), so the
        model answers in a single turn.
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tool_calls: Counter[str] = Counter()
        tokens: Counter[str] = Counter()
        content = ""

        for iteration in range(1, self.config.max_iterations + 1):
            request: dict[str, Any] = {"model": self.config.model, "messages": messages}
            if allowed_tools:
                request["tools"] = list(allowed_tools)
                request["tool_choice"] = "auto"
            response = await self.client.chat.completions.create(**request)
            usage = getattr(response, "usage", None)
            if usage:
                tokens["prompt"] += usage.prompt_tokens
                tokens["completion"] += usage.completion_tokens
                tokens["total"] += usage.total_tokens
                logger.info(
                    f"[AGENT] [{agent_name}] iteration {iteration} tokens: prompt={usage.prompt_tokens} "
                    f"completion={usage.completion_tokens} total={usage.total_tokens}"
                )
            else:
                logger.warning(f"[AGENT] [{agent_name}] iteration {iteration}: no token usage returned")
            message = response.choices[0].message
            content = message.content or ""
            logger.debug(f"[AGENT] [{agent_name}] response: {content!s}")
            messages.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                logger.info(f"[AGENT] [{agent_name}] finished after {iteration} iteration(s)")
                if content:
                    logger.info(f"[AGENT] [{agent_name}] summary: {content}")
                break

            logger.debug(f"[AGENT] [{agent_name}] iteration {iteration}: {len(message.tool_calls)} tool call(s)")
            for call in message.tool_calls:
                tool_calls[call.function.name] += 1
                logger.debug(f"[AGENT] [{agent_name}] tool call: {call.function.name}({call.function.arguments})")
            results = await asyncio.gather(
                *(
                    self.tools.execute(call.function.name, parse_arguments(call.function.arguments))
                    for call in message.tool_calls
                )
            )
            for call, result in zip(message.tool_calls, results, strict=False):
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        else:
            logger.warning(
                f"[AGENT] [{agent_name}] reached max iterations ({self.config.max_iterations}) without finishing"
            )

        if tool_calls:
            summary = ", ".join(f"{name} x{count}" for name, count in tool_calls.items())
            logger.info(f"[AGENT] [{agent_name}] tool calls total: {sum(tool_calls.values())} ({summary})")
        else:
            logger.info(f"[AGENT] [{agent_name}] no tool calls made")
        if tokens:
            logger.info(
                f"[AGENT] [{agent_name}] tokens total: prompt={tokens['prompt']} "
                f"completion={tokens['completion']} total={tokens['total']}"
            )
        return content

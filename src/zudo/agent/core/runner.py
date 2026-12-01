"""Generic single-agent loop driving the OpenAI chat completions API."""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

from loguru import logger
from openai import AsyncOpenAI

from ...config import AgentConfig
from .tools import SudoCollectionTools, parse_arguments


class BaseAgent:
    """A reusable single-agent loop bound to one client/config/tools instance."""

    def __init__(self, client: AsyncOpenAI, config: AgentConfig, tools: SudoCollectionTools):
        self.client = client
        self.config = config
        self.tools = tools

    async def run(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        allowed_tools: list[dict[str, Any]],
    ) -> str:
        """Run a single OpenAI agent loop and return its final message content."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tool_call_counts: Counter[str] = Counter()
        token_totals = Counter()
        content = ""

        for iteration in range(1, self.config.max_iterations + 1):
            response = await self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                tools=allowed_tools,
                tool_choice="auto",
            )
            usage = getattr(response, "usage", None)
            if usage:
                token_totals["prompt"] += usage.prompt_tokens
                token_totals["completion"] += usage.completion_tokens
                token_totals["total"] += usage.total_tokens
                logger.info(
                    f"[AGENT] [{agent_name}] iteration {iteration} tokens: "
                    f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} total={usage.total_tokens}"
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
                tool_call_counts[call.function.name] += 1
                logger.debug(
                    f"[AGENT] [{agent_name}] tool call: {call.function.name}({parse_arguments(call.function.arguments)})"
                )
            results = await asyncio.gather(
                *(
                    self.tools.execute(call.function.name, parse_arguments(call.function.arguments))
                    for call in message.tool_calls
                )
            )
            for call, result in zip(message.tool_calls, results):
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        else:
            logger.warning(
                f"[AGENT] [{agent_name}] reached max iterations ({self.config.max_iterations}) without finishing"
            )

        if tool_call_counts:
            total = sum(tool_call_counts.values())
            summary = ", ".join(f"{name} x{count}" for name, count in tool_call_counts.items())
            logger.info(f"[AGENT] [{agent_name}] tool calls total: {total} ({summary})")
        else:
            logger.info(f"[AGENT] [{agent_name}] no tool calls made")
        if token_totals:
            logger.info(
                f"[AGENT] [{agent_name}] tokens total: "
                f"prompt={token_totals['prompt']} completion={token_totals['completion']} total={token_totals['total']}"
            )
        return content

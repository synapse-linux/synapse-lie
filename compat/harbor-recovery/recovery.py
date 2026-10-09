# SPDX-License-Identifier: MIT
"""Optional Harbor compatibility helper; never imported by LIE binaries."""
import asyncio
import math
import time
from dataclasses import dataclass


class RecoveryLimitError(RuntimeError):
    pass


@dataclass
class RetryPrompt:
    prompt: str


def record_attempt(chat, reply, elapsed, outcome, request_id=None):
    usage = reply.usage if reply else None
    if usage is not None:
        chat._cumulative_input_tokens += usage.prompt_tokens
        chat._cumulative_output_tokens += usage.completion_tokens
        chat._cumulative_cache_tokens += usage.cache_tokens
        chat._cumulative_cost += usage.cost_usd
    if reply:
        chat._accumulate_rollout_details(reply)
    chat.attempts.append({
        "attempt": len(chat.attempts) + 1,
        "request_id": request_id,
        "outcome": outcome,
        "elapsed_ms": elapsed * 1000,
        "content": reply.content if reply else None,
        "reasoning_content": reply.reasoning_content if reply else None,
        "extra": reply.extra if reply else None,
        "usage": None if usage is None else {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cache_tokens": usage.cache_tokens,
            "cost_usd": usage.cost_usd,
        },
    })


async def timed_chat(agent, chat, prompt, kwargs):
    start = time.monotonic()
    try:
        return await chat.chat(prompt, **kwargs)
    finally:
        agent._api_request_times.append((time.monotonic() - start) * 1000)


async def bounded_query(agent, once, chat, prompt, instruction, session):
    """Bounds logical recovery calls; underlying provider transport is external."""
    policy = agent._llm_call_kwargs.get("lie_recovery", {})
    if not isinstance(policy, dict) or set(policy) - {"max_attempts", "max_output_tokens", "timeout_seconds"}:
        raise ValueError("invalid lie_recovery policy")
    attempts = policy.get("max_attempts", 3)
    tokens = policy.get("max_output_tokens", 49152)
    seconds = policy.get("timeout_seconds", 1800)
    if (type(attempts) is not int or attempts < 1 or attempts > 100 or
            type(tokens) is not int or tokens < 1 or
            type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("invalid lie_recovery bounds")
    deadline = time.monotonic() + seconds
    initial_output = chat.total_output_tokens
    for _ in range(attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or chat.total_output_tokens - initial_output >= tokens:
            raise RecoveryLimitError("recovery time/output budget exhausted")
        try:
            async with asyncio.timeout(remaining):
                reply = await once(chat, prompt, instruction, session)
        except TimeoutError as exc:
            raise RecoveryLimitError("recovery deadline exceeded") from exc
        if chat.total_output_tokens - initial_output > tokens:
            raise RecoveryLimitError("recovery output budget exceeded")
        if isinstance(reply, RetryPrompt):
            prompt = reply.prompt
        elif not reply.content.strip() and reply.reasoning_content:
            agent.logger.debug("Thought-only STOP: no final answer or commands")
            prompt = "No final answer or commands were returned. Return the requested response with a final answer."
        else:
            return reply
    raise RecoveryLimitError("recovery attempt budget exhausted")


def reasoning_items(response):
    """Keep typed reasoning records; summaries are not full reasoning text."""
    items, text = [], []
    for item in response.output:
        raw = item if isinstance(item, dict) else item.model_dump(mode="json")
        if raw.get("type") != "reasoning":
            continue
        items.append(raw)
        for part in raw.get("content") or []:
            if part.get("type") == "reasoning_text" and isinstance(part.get("text"), str):
                text.append(part["text"])
    return items, "".join(text) or None

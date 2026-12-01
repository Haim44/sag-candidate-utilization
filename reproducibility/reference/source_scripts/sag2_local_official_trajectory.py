"""Shared exact Local-SAG2 trajectory and Reader helpers."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pipeline.core.ai.models import LLMMessage, LLMResponse, LLMRole, LLMUsage
from pipeline.modules.search.multi import (
    _RERANK_EXAMPLE_1_INPUT,
    _RERANK_EXAMPLE_1_OUTPUT,
    _RERANK_EXAMPLE_2_INPUT,
    _RERANK_EXAMPLE_2_OUTPUT,
    _RERANK_EXAMPLE_3_INPUT,
    _RERANK_EXAMPLE_3_OUTPUT,
    _RERANK_SYSTEM_PROMPT,
    _RERANK_TEMPLATE,
)
from scripts.sag2_provider_request_cache import CachedLLMClient, CredentialQuotaExhausted, ProviderAttemptBudgetExhausted, canonical_request_sha256, read_jsonl
from scripts.sag2_v2_execution_policy import classify_provider_attempt
from scripts.sag2_v620_content_refusal_contract import is_content_refusal
from scripts.sag2_v64_iirc_cta_tacs import normalize


RERANK_MAX_TOKENS = 2048
READER_MAX_TOKENS = 30000
RERANK_SCHEMA = {
    "type": "object",
    "properties": {"thought_process": {"type": "string"}, "useful_relations": {"type": "array", "items": {"type": "string"}}},
    "required": ["thought_process", "useful_relations"],
}


def rerank_messages(question: str, candidates: Sequence[Mapping[str, Any]]) -> list[LLMMessage]:
    relations = "\n".join(f"[{index}] {str(item['event_content']).strip()}" for index, item in enumerate(candidates))
    return [
        LLMMessage(role=LLMRole.SYSTEM, content=_RERANK_SYSTEM_PROMPT.format(top_k=10)),
        LLMMessage(role=LLMRole.USER, content=_RERANK_EXAMPLE_1_INPUT),
        LLMMessage(role=LLMRole.ASSISTANT, content=_RERANK_EXAMPLE_1_OUTPUT),
        LLMMessage(role=LLMRole.USER, content=_RERANK_EXAMPLE_2_INPUT),
        LLMMessage(role=LLMRole.ASSISTANT, content=_RERANK_EXAMPLE_2_OUTPUT),
        LLMMessage(role=LLMRole.USER, content=_RERANK_EXAMPLE_3_INPUT),
        LLMMessage(role=LLMRole.ASSISTANT, content=_RERANK_EXAMPLE_3_OUTPUT),
        LLMMessage(role=LLMRole.USER, content=_RERANK_TEMPLATE.format(question=question, relations=relations)),
    ]


def parse_ranking(value: str, candidates: Sequence[Mapping[str, Any]]) -> list[int]:
    text = str(value).strip()
    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        import json_repair
        payload = json_repair.loads(text)
    if not isinstance(payload, Mapping):
        raise ValueError("official SAG2 rerank response is not an object")
    useful = payload.get("useful_relations")
    if useful is None:
        return []
    if not isinstance(useful, list):
        raise ValueError("official SAG2 useful_relations is not a list")
    valid = {str(index) for index in range(len(candidates))}
    texts = [str(item["event_content"]).strip() for item in candidates]
    selected: list[int] = []
    for raw in useful:
        line = str(raw)
        found = re.search(r"\[([^\]]+)\]", line)
        key = found.group(1).strip() if found else ""
        if key not in valid:
            suffix = line[line.find("]") + 1 :].strip() if "]" in line else line.strip()
            key = str(texts.index(suffix)) if suffix in texts else ""
        if key in valid and int(key) not in selected:
            selected.append(int(key))
    return selected[:10]


def contexts(candidates: Sequence[Mapping[str, Any]], ranking: Sequence[int]) -> list[dict[str, str]]:
    return [
        {"event_id": str(candidates[index]["event_id"]), "url": str(candidates[index]["url"]), "title": str(candidates[index]["title"]), "text": str(candidates[index]["text"])}
        for index in ranking[:5]
    ]


def plain_majority(original: str, answers: Sequence[str]) -> dict[str, Any]:
    counts = Counter(normalize(answer) for answer in answers if normalize(answer))
    if not counts:
        return {"accepted": False, "answer": original, "reason": "empty_votes"}
    key, votes = counts.most_common(1)[0]
    if votes < 2 or sum(value == votes for value in counts.values()) > 1:
        return {"accepted": False, "answer": original, "reason": "no_unique_majority"}
    answer = next(answer for answer in answers if normalize(answer) == key)
    return {"accepted": key != normalize(original), "answer": answer, "reason": "plain_three_view_majority", "votes": votes}


async def safe_chat(*, client: CachedLLMClient, messages: list[LLMMessage], temperature: float, max_tokens: int, seed: int, stage: str, original: str | None = None, response_format: Mapping[str, Any] | None = None, top_p: float = 1.0) -> tuple[LLMResponse, bool]:
    kwargs: dict[str, Any] = {"seed": seed, "top_p": top_p}
    if response_format is not None:
        kwargs["response_format"] = response_format
    request_hash = canonical_request_sha256(
        namespace=client.namespace,
        model_config=client.model_config,
        messages=messages,
        call_kwargs={"temperature": temperature, "max_tokens": max_tokens, **kwargs},
    )
    prior = [row for row in read_jsonl(client.attempt_log) if row.get("request_sha256") == request_hash]
    if any(str(row.get("status")) != "SUCCESS" and is_content_refusal(str(row.get("error", ""))) for row in prior):
        if stage == "rerank":
            content = json.dumps({"thought_process": "cached content refusal passthrough", "useful_relations": [f"[{index}]" for index in range(10)]})
        elif original is not None:
            content = f"Answer: {original}"
        else:
            raise ValueError("cached content refusal lacks a frozen fallback")
        return LLMResponse(content=content, model="cached-content-refusal-passthrough", usage=LLMUsage(), finish_reason="content_refusal_passthrough"), True
    if any(str(row.get("status")) == "QUOTA_EXHAUSTED" and str(row.get("credential_slot")) == client.credential_slot for row in prior):
        raise CredentialQuotaExhausted(f"credential slot already exhausted for request: {client.credential_slot}")
    for attempt in range(3):
        try:
            return await client.chat(messages=messages, temperature=temperature, max_tokens=max_tokens, **kwargs), False
        except (CredentialQuotaExhausted, ProviderAttemptBudgetExhausted):
            raise
        except Exception as error:
            if is_content_refusal(error):
                if stage == "rerank":
                    content = json.dumps({"thought_process": "content refusal passthrough", "useful_relations": [f"[{index}]" for index in range(10)]})
                elif original is not None:
                    content = f"Answer: {original}"
                else:
                    raise
                return LLMResponse(content=content, model="content-refusal-passthrough", usage=LLMUsage(), finish_reason="content_refusal_passthrough"), True
            status = classify_provider_attempt(error=f"{type(error).__name__}: {error}", choices_count=None, response_content=None)
            if status not in {"TRANSIENT_ERROR", "RATE_LIMIT", "EMPTY_CHOICES"} or attempt == 2:
                raise
    raise RuntimeError("unreachable provider retry state")


def provider_accounting(path: Path) -> dict[str, Any]:
    attempts = read_jsonl(path)
    successes = [row for row in attempts if str(row.get("status")) == "SUCCESS"]
    response_models = sorted(
        {
            str((row.get("response") or {}).get("model", ""))
            for row in successes
            if str((row.get("response") or {}).get("model", ""))
        }
    )
    return {
        "provider_calls": sum(int(bool(row.get("provider_call", True))) for row in attempts),
        "unique_provider_requests": len({str(row.get("request_sha256", "")) for row in attempts}),
        "successful_provider_calls": len(successes),
        "failed_attempts": len(attempts) - len(successes),
        "total_tokens": sum(int((row.get("response") or {}).get("usage", {}).get("total_tokens", 0)) for row in successes),
        "provider_elapsed_seconds": sum(float(row.get("elapsed_seconds", 0.0)) for row in attempts),
        "empty_success_results": sum(not str((row.get("response") or {}).get("content", "")).strip() for row in successes),
        "response_models": response_models,
    }


__all__ = ["RERANK_MAX_TOKENS", "READER_MAX_TOKENS", "RERANK_SCHEMA", "contexts", "parse_ranking", "plain_majority", "provider_accounting", "rerank_messages", "safe_chat"]

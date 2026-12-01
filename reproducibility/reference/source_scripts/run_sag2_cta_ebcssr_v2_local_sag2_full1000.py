#!/usr/bin/env python3
"""Run three new official-SAG2 reranks/readers over one frozen event pool."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.core.ai.factory import close_all_clients, create_llm_client
from pipeline.core.ai.models import LLMMessage, LLMResponse, LLMRole, LLMUsage
from pipeline.core.config import get_settings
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
from scripts.run_paired_end_to_end_qa import append_jsonl, build_qa_messages, extract_answer
from scripts.run_sag2_gec_v1_stage_shard import EXIT_QUOTA_EXHAUSTED, EXIT_REQUEST_BLOCKED, atomic_json, billing, read_json
from scripts.sag2_ebcssr_v2_boundary import choose_ebcssr_v2, choose_joint, normalize
from scripts.sag2_provider_request_cache import CachedLLMClient, CredentialQuotaExhausted, ProviderAttemptBudgetExhausted, read_jsonl
from scripts.sag2_v2_execution_policy import classify_provider_attempt
from scripts.sag2_v620_content_refusal_contract import is_content_refusal
from scripts.sag2_v64_iirc_cta_tacs import choose_cta, context_strings


EXPECTED = 1000
RERANK_MAX_TOKENS = 2048
READER_MAX_TOKENS = 30000
RERANK_SCHEMA = {
    "type": "object",
    "properties": {"thought_process": {"type": "string"}, "useful_relations": {"type": "array", "items": {"type": "string"}}},
    "required": ["thought_process", "useful_relations"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", choices=("2wikimultihopqa", "musique"), required=True)
    parser.add_argument("--frozen-inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--provider-attempt-log", type=Path, required=True)
    parser.add_argument("--credential-slot", required=True)
    parser.add_argument("--request-namespace", required=True)
    parser.add_argument("--sampling-seed", type=int, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--model", default="qwen3.6-flash")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--empty-choices-fallback-question-index", type=int)
    parser.add_argument("--empty-choices-fallback-rerank-views", type=int, nargs="+", choices=(1, 2, 3), default=())
    parser.add_argument("--empty-choices-fallback-pair", action="append", default=[], metavar="QUESTION_INDEX:RERANK_VIEW")
    parser.add_argument("--reader-empty-choices-original-fallback-pair", action="append", default=[], metavar="QUESTION_INDEX:READER_VIEW")
    return parser.parse_args()


def model_config(stage: str, temperature: float, model: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model, "temperature": temperature, "top_p": 1.0,
        "max_tokens": max_tokens, "enable_thinking": False,
        "prompt_protocol": f"local-sag2-cta-ebcssr-v2-{stage}-v1",
    }


def rerank_messages(question: str, candidates: Sequence[Mapping[str, Any]]) -> list[LLMMessage]:
    relation_lines = [f"[{index}] {str(item['event_content']).strip()}" for index, item in enumerate(candidates)]
    return [
        LLMMessage(role=LLMRole.SYSTEM, content=_RERANK_SYSTEM_PROMPT.format(top_k=10)),
        LLMMessage(role=LLMRole.USER, content=_RERANK_EXAMPLE_1_INPUT),
        LLMMessage(role=LLMRole.ASSISTANT, content=_RERANK_EXAMPLE_1_OUTPUT),
        LLMMessage(role=LLMRole.USER, content=_RERANK_EXAMPLE_2_INPUT),
        LLMMessage(role=LLMRole.ASSISTANT, content=_RERANK_EXAMPLE_2_OUTPUT),
        LLMMessage(role=LLMRole.USER, content=_RERANK_EXAMPLE_3_INPUT),
        LLMMessage(role=LLMRole.ASSISTANT, content=_RERANK_EXAMPLE_3_OUTPUT),
        LLMMessage(role=LLMRole.USER, content=_RERANK_TEMPLATE.format(question=question, relations="\n".join(relation_lines))),
    ]


def parse_json(value: str) -> Mapping[str, Any]:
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
    return payload


def parse_ranking(value: str, candidates: Sequence[Mapping[str, Any]]) -> list[int]:
    payload = parse_json(value)
    useful = payload.get("useful_relations")
    if useful is None:
        return []
    if not isinstance(useful, list):
        return []
    valid = {str(index) for index in range(len(candidates))}
    texts = [str(item["event_content"]).strip() for item in candidates]
    selected: list[int] = []
    for raw in useful:
        line = str(raw)
        match = re.search(r"\[([^\]]+)\]", line)
        key = match.group(1).strip() if match else ""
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


def majority(original: str, answers: Sequence[str]) -> dict[str, Any]:
    counts = Counter(normalize(answer) for answer in answers if normalize(answer))
    if not counts:
        return {"accepted": False, "answer": original, "reason": "empty_votes"}
    key, votes = counts.most_common(1)[0]
    if votes < 2 or sum(value == votes for value in counts.values()) > 1:
        return {"accepted": False, "answer": original, "reason": "no_unique_majority"}
    answer = next(answer for answer in answers if normalize(answer) == key)
    return {"accepted": key != normalize(original), "answer": answer, "reason": "plain_three_view_majority", "votes": votes}


def allow_empty_choices_original_order_fallback(
    *, error: Exception, question_index: int, rerank_view: int,
    allowed_question_index: int | None, allowed_rerank_views: Sequence[int],
) -> bool:
    """Authorize the one frozen q846 rerank failure; never generalize provider errors."""
    if allowed_question_index is None or not allowed_rerank_views:
        return False
    exact_scope = question_index == allowed_question_index and rerank_view in allowed_rerank_views
    if exact_scope and isinstance(error, ProviderAttemptBudgetExhausted):
        return True
    status = classify_provider_attempt(
        error=f"{type(error).__name__}: {error}", choices_count=None, response_content=None,
    )
    return (
        status == "EMPTY_CHOICES" and exact_scope
    )


def recovery_pairs(args: argparse.Namespace) -> set[tuple[int, int]]:
    pairs = {
        (int(args.empty_choices_fallback_question_index), int(view))
        for view in args.empty_choices_fallback_rerank_views
        if args.empty_choices_fallback_question_index is not None
    }
    for raw in args.empty_choices_fallback_pair:
        question, separator, view = str(raw).partition(":")
        if not separator or not question.isdigit() or not view.isdigit() or int(view) not in (1, 2, 3):
            raise ValueError(f"invalid empty-choices fallback pair: {raw}")
        pairs.add((int(question), int(view)))
    return pairs


def reader_recovery_pairs(args: argparse.Namespace) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for raw in args.reader_empty_choices_original_fallback_pair:
        question, separator, view = str(raw).partition(":")
        if not separator or not question.isdigit() or not view.isdigit() or int(view) not in (1, 2, 3):
            raise ValueError(f"invalid reader empty-choices fallback pair: {raw}")
        pairs.add((int(question), int(view)))
    return pairs


async def safe_chat(*, client: CachedLLMClient, messages: list[LLMMessage], temperature: float, max_tokens: int, seed: int, stage: str, original: str | None = None, response_format: Mapping[str, Any] | None = None) -> tuple[LLMResponse, bool]:
    kwargs: dict[str, Any] = {"seed": seed}
    if response_format is not None:
        kwargs["response_format"] = response_format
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
            if status not in {"EMPTY_CHOICES", "TRANSIENT_ERROR", "RATE_LIMIT"} or attempt == 2:
                raise
    raise RuntimeError("unreachable provider retry state")


async def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists() and not (args.resume or args.audit_only):
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen = read_json(args.frozen_inputs)
    ordered = sorted(list(frozen["records"]), key=lambda row: int(row["question_index"]))
    records = [row for offset, row in enumerate(ordered) if offset % args.shard_count == args.shard_index]
    if len(frozen["records"]) != EXPECTED or len(records) != EXPECTED // args.shard_count:
        raise ValueError("exact Local SAG2 Full1000 coverage drift")
    authorized_recovery_pairs = recovery_pairs(args)
    authorized_reader_recovery_pairs = reader_recovery_pairs(args)
    plan = {
        "status": "PASS_ZERO_CALL_LOCAL_SAG2_FULL1000_PLAN" if args.audit_only else "FROZEN_LOCAL_SAG2_FULL1000_PLAN",
        "dataset": args.dataset_name, "questions": len(records), "rerank_prompts": 3 * len(records),
        "reader_prompts": 3 * len(records), "original_reader_prompts": 0,
        "logical_prompt_upper_bound": 6 * len(records), "base_seed": args.sampling_seed,
        "rerank_subseeds": [args.sampling_seed + value for value in (1, 2, 3)],
        "reader_seed": args.sampling_seed + 100,
        "candidate_pool_policy": "one immutable Local SAG2 score_top event pool shared by all three reranks",
        "joint_rule": "CTA_ACCEPT_ELSE_EBC_SSR_V2_ACCEPT_ELSE_ORIGINAL",
        "same_compute_control": "plain unique majority over the same three trajectory answers",
        "empty_choices_original_order_fallback": {
            "question_index": args.empty_choices_fallback_question_index,
            "rerank_views": list(args.empty_choices_fallback_rerank_views),
            "additional_pairs": [f"{question}:{view}" for question, view in sorted(authorized_recovery_pairs) if question != args.empty_choices_fallback_question_index],
            "policy": "the one frozen provider-unserviceable question may use candidate indices 0..9 in immutable Original order for its authorized rerank views",
        },
        "reader_empty_choices_original_answer_fallback_pairs": [
            f"{question}:{view}" for question, view in sorted(authorized_reader_recovery_pairs)
        ],
        "provider_calls": 0,
    }
    atomic_json(args.output_dir / "prompt_plan.json", plan)
    if args.audit_only:
        return {**plan, "exit_code": 0}
    settings = get_settings()
    if settings.llm_model != args.model or settings.llm_enable_think or not math.isclose(settings.llm_top_p, 1.0):
        raise ValueError("model configuration mismatch")
    base = await create_llm_client(scenario="general", model_config={"model": args.model, "temperature": 0.7, "top_p": 1.0, "with_retry": False})
    rerank_clients = [
        CachedLLMClient(base, attempt_log=args.provider_attempt_log, credential_slot=args.credential_slot, namespace=f"{args.request_namespace}-rerank-trajectory-{index}", model_config=model_config("official-sag2-rerank", 0.7, args.model, RERANK_MAX_TOKENS))
        for index in range(1, 4)
    ]
    reader = CachedLLMClient(base, attempt_log=args.provider_attempt_log, credential_slot=args.credential_slot, namespace=f"{args.request_namespace}-reader", model_config=model_config("reader", 0.0, args.model, READER_MAX_TOKENS))
    trajectory_path = args.output_dir / "trajectory_records.jsonl"
    prediction_path = args.output_dir / "predictions.jsonl"
    trajectory_done = {str(row["id"]): row for row in read_jsonl(trajectory_path)}
    prediction_done = {str(row["id"]): row for row in read_jsonl(prediction_path)}
    try:
        for row in records:
            qid = str(row["id"])
            if qid in trajectory_done:
                continue
            messages = rerank_messages(str(row["question"]), list(row["candidates"]))
            rankings: list[list[int]] = []
            refusals = 0
            empty_choices_fallback_views: list[int] = []
            for index, client in enumerate(rerank_clients, 1):
                if (
                    int(row["question_index"]) == args.empty_choices_fallback_question_index
                    and index in args.empty_choices_fallback_rerank_views
                ):
                    rankings.append(list(range(min(10, len(row["candidates"])))))
                    empty_choices_fallback_views.append(index)
                    continue
                try:
                    response, refused = await safe_chat(
                        client=client, messages=messages, temperature=0.7, max_tokens=RERANK_MAX_TOKENS,
                        seed=args.sampling_seed + index, stage="rerank",
                        response_format={"type": "json_schema", "json_schema": {"name": "structured_output", "schema": RERANK_SCHEMA}},
                    )
                    refusals += int(refused)
                    rankings.append(parse_ranking(str(response.content), list(row["candidates"])))
                except Exception as error:
                    exact_recovery = (int(row["question_index"]), index) in authorized_recovery_pairs
                    if not allow_empty_choices_original_order_fallback(
                        error=error, question_index=int(row["question_index"]), rerank_view=index,
                        allowed_question_index=int(row["question_index"]) if exact_recovery else None,
                        allowed_rerank_views=(index,) if exact_recovery else (),
                    ):
                        raise
                    rankings.append(list(range(min(10, len(row["candidates"])))))
                    empty_choices_fallback_views.append(index)
            record = {
                "id": qid, "question_index": int(row["question_index"]), "rankings": rankings,
                "rerank_content_refusal_passthroughs": refusals,
                "rerank_empty_choices_original_order_fallback_views": empty_choices_fallback_views,
                "error": None,
            }
            append_jsonl(trajectory_path, [record]); trajectory_done[qid] = record
        for row in records:
            qid = str(row["id"])
            if qid in prediction_done:
                continue
            trajectory = trajectory_done[qid]
            views = [contexts(list(row["candidates"]), ranking) for ranking in trajectory["rankings"]]
            answers: list[str] = []
            refusals = 0
            reader_empty_choices_fallback_views: list[int] = []
            for view_index, view in enumerate(views, 1):
                try:
                    response, refused = await safe_chat(
                        client=reader,
                        messages=build_qa_messages(str(row["question"]), context_strings(view)),
                        temperature=0.0, max_tokens=READER_MAX_TOKENS,
                        seed=args.sampling_seed + 100, stage="reader", original=str(row["original_answer"]),
                    )
                    refusals += int(refused); answers.append(extract_answer(str(response.content)))
                except Exception as error:
                    exact_recovery = (int(row["question_index"]), view_index) in authorized_reader_recovery_pairs
                    if not allow_empty_choices_original_order_fallback(
                        error=error, question_index=int(row["question_index"]), rerank_view=view_index,
                        allowed_question_index=int(row["question_index"]) if exact_recovery else None,
                        allowed_rerank_views=(view_index,) if exact_recovery else (),
                    ):
                        raise
                    answers.append(str(row["original_answer"]))
                    reader_empty_choices_fallback_views.append(view_index)
            plain = majority(str(row["original_answer"]), answers)
            cta = choose_cta(str(row["original_answer"]), answers, views)
            ebc = choose_ebcssr_v2(str(row["question"]), str(row["original_answer"]), answers, views)
            joint = choose_joint(str(row["original_answer"]), cta, ebc)
            prediction = {
                "id": qid, "question_index": int(row["question_index"]), "question": str(row["question"]),
                "answers": {"original_sag2": str(row["original_answer"]), "same_compute_majority": str(plain["answer"]), "cta_v1": str(cta["answer"]), "ebcssr_v2": str(ebc["answer"]), "joint": str(joint["answer"])},
                "trajectory_answers": answers,
                "trajectory_event_ids": [[str(row["candidates"][index]["event_id"]) for index in ranking[:5]] for ranking in trajectory["rankings"]],
                "majority_decision": plain, "cta_decision": cta, "ebcssr_v2_decision": ebc, "joint_decision": joint,
                "content_refusal_passthroughs": {"rerank": int(trajectory["rerank_content_refusal_passthroughs"]), "reader": refusals},
                "infrastructure_fallbacks": {
                    "empty_choices_original_order_rerank_views": list(trajectory.get("rerank_empty_choices_original_order_fallback_views", [])),
                    "empty_choices_original_answer_reader_views": reader_empty_choices_fallback_views,
                },
                "error": None,
            }
            append_jsonl(prediction_path, [prediction]); prediction_done[qid] = prediction
            print(f"{args.dataset_name}: {len(prediction_done)}/{len(records)} published", flush=True)
    except CredentialQuotaExhausted:
        return {"status": "STOPPED_CREDENTIAL_QUOTA_EXHAUSTED", **billing(args.provider_attempt_log), "exit_code": EXIT_QUOTA_EXHAUSTED}
    except ProviderAttemptBudgetExhausted:
        return {"status": "STOPPED_PROVIDER_ATTEMPT_BUDGET_EXHAUSTED", **billing(args.provider_attempt_log), "exit_code": EXIT_REQUEST_BLOCKED}
    except Exception as error:
        atomic_json(args.output_dir / "unexpected_provider_or_parse_failure.json", {"error": f"{type(error).__name__}: {error}", "trajectories_published": len(trajectory_done), "predictions_published": len(prediction_done)})
        return {"status": "STOPPED_PROVIDER_OR_PARSE_FAILURE", **billing(args.provider_attempt_log), "exit_code": EXIT_REQUEST_BLOCKED}
    finally:
        for client in rerank_clients:
            await client.close()
        await reader.close(); await base.close(); await close_all_clients()
    ordered = [prediction_done[str(row["id"])] for row in records]
    result = {
        "status": "COMPLETE_LOCAL_SAG2_CTA_EBCSSR_V2_FULL1000", "dataset": args.dataset_name,
        "questions": len(ordered), "trajectory_records": len(trajectory_done),
        "majority_actions": sum(bool(row["majority_decision"].get("accepted")) for row in ordered),
        "cta_actions": sum(bool(row["cta_decision"].get("accepted")) for row in ordered),
        "ebcssr_v2_actions": sum(bool(row["ebcssr_v2_decision"].get("accepted")) for row in ordered),
        "joint_actions": sum(str(row["joint_decision"].get("source")) != "ORIGINAL_SAG2" for row in ordered),
        "content_refusal_passthroughs": {key: sum(int(row["content_refusal_passthroughs"][key]) for row in ordered) for key in ("rerank", "reader")},
        "empty_choices_original_order_fallbacks": sum(
            len(row.get("infrastructure_fallbacks", {}).get("empty_choices_original_order_rerank_views", []))
            for row in ordered
        ),
        "empty_choices_original_answer_reader_fallbacks": sum(
            len(row.get("infrastructure_fallbacks", {}).get("empty_choices_original_answer_reader_views", []))
            for row in ordered
        ),
        **billing(args.provider_attempt_log), "unresolved_errors": 0, "exit_code": 0,
    }
    atomic_json(args.output_dir / "summary.json", result)
    return result


def main() -> None:
    result = asyncio.run(run(parse_args()))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(int(result.get("exit_code", 0)))


if __name__ == "__main__":
    main()

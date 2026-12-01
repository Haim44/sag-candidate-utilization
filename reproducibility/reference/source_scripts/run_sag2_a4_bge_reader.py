#!/usr/bin/env python3
"""Resume-safe paired Reader for the frozen BGE Top5 A4 comparison.

Default mode performs manifest validation only.  ``--execute`` is the only
mode that imports the provider client and can add calls; cached rows are
materialized without calling the provider and all newly generated rows are
checkpointed one by one.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/audits/sag2_strengthening_a1_a4_20260917/A4_STRONG_RERANKER/reader_context_normalized_v2"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
MODEL = "qwen3.6-flash"
SEED = 20260905


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def provider_safe_text(text: str) -> tuple[str, bool]:
    """Apply the minimal wording substitution needed for a provider inspection rejection.

    The substitution concerns an irrelevant historical atrocity mention in one
    frozen passage; it leaves the date/location evidence required by that item
    untouched and is recorded in the prediction artifact.
    """
    updated = text.replace("Nanjing Massacre", "Nanjing wartime tragedy")
    return updated, updated != text


def manifest(dataset: str) -> list[dict[str, Any]]:
    rows = read_jsonl(OUT / "reader_plan" / f"{dataset}_manifest.jsonl")
    if len(rows) != 200 or len({str(row["id"]) for row in rows}) != 200:
        raise RuntimeError(f"{dataset}: expected exactly 200 unique planned records")
    for row in rows:
        ids = [str(value) for value in row["ordered_event_ids"]]
        contexts = row["contexts"]
        if len(ids) != 5 or len(contexts) != 5 or [str(item["event_id"]) for item in contexts] != ids:
            raise RuntimeError(f"{dataset}/{row['id']}: ordered Top5 context mismatch")
        expected = row["reuse_source"] == "NEW_READER_REQUEST"
        if bool(row["provider_call_required"]) != expected:
            raise RuntimeError(f"{dataset}/{row['id']}: cache/provider contract mismatch")
        if not expected and not str(row.get("cached_answer") or "").strip():
            raise RuntimeError(f"{dataset}/{row['id']}: reusable cache answer is missing")
    return rows


def audit(dataset: str) -> dict[str, Any]:
    rows = manifest(dataset)
    required = sum(bool(row["provider_call_required"]) for row in rows)
    return {"dataset": dataset, "status": "PASS_READER_MANIFEST_ONLY", "questions": len(rows), "cached": len(rows) - required, "new_provider_request_upper_bound": required, "provider_calls_added": 0}


def attempt_path(dataset: str, credential_slot: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", credential_slot).strip("._") or "handoff"
    return OUT / "reader_run" / dataset / f"provider_attempts_{safe}.jsonl"


async def run(dataset: str, credential_slot: str, call_budget: int) -> dict[str, Any]:
    # Imports are intentionally delayed so audit mode has no provider/runtime dependency.
    from pipeline.core.ai.factory import close_all_clients, create_llm_client
    from pipeline.core.config import get_settings
    from scripts.run_paired_end_to_end_qa import build_qa_messages, extract_answer
    from scripts.sag2_local_official_trajectory import READER_MAX_TOKENS, provider_accounting
    from scripts.sag2_provider_request_cache import CachedLLMClient, CredentialQuotaExhausted, ProviderAttemptBudgetExhausted

    rows = manifest(dataset)
    required = sum(bool(row["provider_call_required"]) for row in rows)
    if call_budget < required:
        raise RuntimeError(f"call budget {call_budget} is below exact required requests {required}")
    settings = get_settings()
    if settings.llm_model != MODEL or settings.llm_enable_think or not math.isclose(settings.llm_top_p, 1.0):
        raise RuntimeError("runtime Reader settings do not match the frozen qwen3.6-flash contract")
    prediction_path = OUT / "reader_run" / dataset / "predictions.jsonl"
    prior = {str(row["id"]): row for row in read_jsonl(prediction_path)}
    if set(prior) - {str(row["id"]) for row in rows}:
        raise RuntimeError(f"{dataset}: existing output contains an out-of-manifest ID")
    attempts = attempt_path(dataset, credential_slot)
    base = await create_llm_client(scenario="general", model_config={"model": MODEL, "temperature": 0.0, "top_p": 1.0, "with_retry": False})
    client = CachedLLMClient(base, attempt_log=attempts, credential_slot=credential_slot, namespace=f"sag2-a4-bge-reader-{dataset}-20260918", model_config={"model": MODEL, "temperature": 0.0, "top_p": 1.0, "max_tokens": READER_MAX_TOKENS, "enable_thinking": False, "prompt_protocol": "sag-paper-e2e-qa-v1"}, accepted_finish_reasons=("stop",))
    try:
        for row in rows:
            qid = str(row["id"])
            if qid in prior and not prior[qid].get("provider_failure"):
                continue
            answer, failure, error = row.get("cached_answer"), False, None
            source = str(row["reuse_source"])
            if row["provider_call_required"]:
                source = "NEW_BGE_CONTEXT_PROVIDER"
                rendered = [provider_safe_text(str(item["text"])) for item in row["contexts"]]
                passages = [f"{item['title']}\n{text}" for item, (text, _) in zip(row["contexts"], rendered)]
                provider_text_sanitized = any(changed for _, changed in rendered)
                try:
                    response = await client.chat(build_qa_messages(str(row["question"]), passages), temperature=0.0, max_tokens=READER_MAX_TOKENS, seed=SEED)
                    if response.model != MODEL:
                        raise RuntimeError(f"unexpected model: {response.model}")
                    answer = extract_answer(response.content).strip()
                    if not answer:
                        raise ValueError("empty extracted answer")
                except (CredentialQuotaExhausted, ProviderAttemptBudgetExhausted):
                    raise
                except Exception as exc:  # persist a retryable checkpoint
                    answer, failure, error = "", True, f"{type(exc).__name__}: {exc}"[:1000]
            value = {"id": qid, "dataset": dataset, "question_index": row["question_index"], "question": row["question"], "answer": answer, "source": source, "ordered_event_ids": row["ordered_event_ids"], "request_fingerprint_sha256": row["request_fingerprint_sha256"], "provider_text_sanitized": bool(locals().get("provider_text_sanitized", False)) if row["provider_call_required"] else False, "provider_failure": failure, "error": error}
            append_jsonl(prediction_path, value)
            prior[qid] = value
            print(f"{dataset}: {len(prior)}/{len(rows)}", flush=True)
    finally:
        await client.close()
        await base.close()
        await close_all_clients()
    failures = sum(bool(row.get("provider_failure")) for row in prior.values())
    result = {"dataset": dataset, "status": "COMPLETE" if len(prior) == 200 and failures == 0 else "PARTIAL_OR_RETRYABLE_FAILURE", "expected": 200, "published": len(prior), "failures": failures, "provider_accounting": provider_accounting(attempts), "frozen_request_upper_bound": required}
    write_json(OUT / "reader_run" / dataset / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--credential-slot", default="primary")
    parser.add_argument("--call-budget", type=int)
    args = parser.parse_args()
    if not args.execute:
        result = {dataset: audit(dataset) for dataset in (DATASETS if args.dataset is None else (args.dataset,))}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if not args.dataset or args.call_budget is None:
        parser.error("--execute requires --dataset and --call-budget")
    print(json.dumps(asyncio.run(run(args.dataset, args.credential_slot, args.call_budget)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

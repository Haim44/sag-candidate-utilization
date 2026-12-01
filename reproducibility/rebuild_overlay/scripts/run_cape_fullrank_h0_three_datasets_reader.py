#!/usr/bin/env python3
"""Resume-safe paired Reader for the isolated CAPE h=0 experiment.

Only h=0 contexts absent from a byte-equivalent old CAPE/original context are
sent to the provider.  A record-level provider/parse error is persisted as a
fallback and the next record continues; quota and authentication exhaustion
stop the run without discarding progress.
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

from pipeline.core.ai.factory import close_all_clients, create_llm_client
from pipeline.core.config import get_settings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_paired_end_to_end_qa import build_qa_messages, extract_answer  # noqa: E402
from scripts.sag2_local_official_trajectory import READER_MAX_TOKENS, provider_accounting  # noqa: E402
from scripts.sag2_provider_request_cache import (  # noqa: E402
    CachedLLMClient,
    CredentialQuotaExhausted,
    ProviderAttemptBudgetExhausted,
    read_jsonl,
)

OUT = ROOT / "output/audits/cape_fullrank_h0_three_datasets_v2_20260908"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
MODEL = "qwen3.6-flash"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def attempt_log_for(dataset: str, credential_slot: str) -> Path:
    """Keep credential handoffs append-only without reopening old permanent failures."""
    base = OUT / f"04_reader/{dataset}"
    if credential_slot == "primary":
        return base / "provider_attempts.jsonl"
    safe_slot = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(credential_slot)).strip("._") or "handoff"
    return base / f"provider_attempts_{safe_slot}.jsonl"


def render_contexts(contexts: list[dict[str, Any]]) -> list[str]:
    return [f"{row['title']}\n{row['text']}" for row in contexts]


def old_reuse(dataset: str) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return exact old-original and old-CAPE answer sources keyed by ID."""
    if dataset in {"2wikimultihopqa", "musique"}:
        old_inputs = {str(row["id"]): row for row in load(ROOT / "output/audits/sag2_cape_v5_full2000_20260905/004_reader_inputs_v1" / f"{dataset}.json")["records"]}
        old_predictions = {str(row["id"]): row for row in (json.loads(text) for text in (ROOT / "output/audits/sag2_cape_v5_full2000_20260905/005_reader_run_v1" / dataset / "predictions.jsonl").read_text(encoding="utf8").splitlines() if text.strip())}
        original, cape = {}, {}
        for qid, row in old_inputs.items():
            prediction = old_predictions[qid]
            original[qid] = {"contexts": row["original_contexts"], "answer": prediction["answers"]["paired_original"], "source": "OLD_PAIRED_ORIGINAL"}
            cape[qid] = {"contexts": row["cape_contexts"], "answer": prediction["answers"]["cape_v5"], "source": "OLD_CAPE_H2"}
        return original, cape
    old_inputs = {str(row["id"]): row for row in load(ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907/016_cape_test_reader/inputs.json")["rows"]}
    old_features = {p.stem: load(p) for p in (ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907/006_answers/test/features").glob("*.json")}
    old_score = {str(row["id"]): row for row in load(ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907/017_frozen_test_score/test_report.json")["per_question_predictions"]}
    old_original_records = {p.stem: load(p) for p in (ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907/006_answers/test/records").glob("*.json")}
    original, cape = {}, {}
    for qid, row in old_inputs.items():
        old_original = [{"title": text.split("\n", 1)[0], "text": text.split("\n", 1)[1]} for text in row["passages"][:5]]
        original[qid] = {"contexts": old_original, "context_ids": list(old_features[qid]["original_top10"][:5]), "answer": old_original_records[qid]["original_answer"], "source": "OLD_ORIGINAL"}
        cape[qid] = {"contexts": old_original, "context_ids": list(row["cape_ranking"][:5]), "answer": old_score[qid]["predictions"]["cape_v5"], "source": "OLD_CAPE_H4", "old_h4_passages": row["passages"][:5]}
    return original, cape


def same_context(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> bool:
    return render_contexts(left) == render_contexts(right)


def audit_dataset(dataset: str) -> dict[str, Any]:
    rows = load(OUT / f"03_reader_inputs/{dataset}.json")["records"]
    original, cape = old_reuse(dataset)
    counters = {"records": len(rows), "context_changed": 0, "original_reusable": 0, "h0_old_cape_reusable": 0, "h0_original_reusable": 0, "h0_provider_required": 0}
    for row in rows:
        if row["context_changed"]:
            counters["context_changed"] += 1
        original_match = (row["original_event_ids"][:5] == original[row["id"]].get("context_ids")) if dataset == "hotpotqa" else same_context(row["original_contexts"], original[row["id"]]["contexts"])
        if row["id"] not in original or not original_match:
            raise RuntimeError(f"original context mismatch: {dataset}:{row['id']}")
        counters["original_reusable"] += 1
        cape_match = (row["h0_event_ids"][:5] == cape[row["id"]].get("context_ids")) if dataset == "hotpotqa" else same_context(row["h0_contexts"], cape[row["id"]]["contexts"])
        original_h0_match = (row["h0_event_ids"][:5] == original[row["id"]].get("context_ids")) if dataset == "hotpotqa" else same_context(row["h0_contexts"], original[row["id"]]["contexts"])
        if cape_match:
            counters["h0_old_cape_reusable"] += 1
        elif original_h0_match:
            counters["h0_original_reusable"] += 1
        else:
            counters["h0_provider_required"] += 1
    return counters


async def one_request(client: CachedLLMClient, question: str, contexts: list[dict[str, Any]], original: str) -> tuple[str, str | None, bool]:
    try:
        response = await client.chat(build_qa_messages(question, render_contexts(contexts)), temperature=0.0, max_tokens=READER_MAX_TOKENS, seed=20260905)
        if response.model != MODEL:
            raise RuntimeError(f"unexpected model: {response.model}")
        answer = extract_answer(response.content).strip()
        if not answer:
            raise ValueError("empty extracted answer")
        return answer, None, False
    except (CredentialQuotaExhausted, ProviderAttemptBudgetExhausted):
        raise
    except Exception as error:
        return original, f"{type(error).__name__}: {error}"[:1000], True


async def run_dataset(dataset: str, credential_slot: str, limit: int | None, audit_only: bool) -> dict[str, Any]:
    rows = load(OUT / f"03_reader_inputs/{dataset}.json")["records"]
    original, cape = old_reuse(dataset)
    summary_path = OUT / f"04_reader/{dataset}/summary.json"
    attempt_path = attempt_log_for(dataset, credential_slot)
    predictions_path = OUT / f"04_reader/{dataset}/predictions.jsonl"
    audit = audit_dataset(dataset)
    if audit_only:
        return {"dataset": dataset, "status": "AUDIT_ONLY", **audit}
    output = {str(row["id"]): row for row in read_jsonl(predictions_path)}
    settings = get_settings()
    if settings.llm_model != MODEL or settings.llm_enable_think or not math.isclose(settings.llm_top_p, 1.0):
        raise RuntimeError("runtime Reader settings do not match frozen contract")
    base = await create_llm_client(scenario="general", model_config={"model": MODEL, "temperature": 0.0, "top_p": 1.0, "with_retry": False})
    client = CachedLLMClient(base, attempt_log=attempt_path, credential_slot=credential_slot, namespace=f"cape-fullrank-h0-{dataset}-reader-20260908", model_config={"model": MODEL, "temperature": 0.0, "top_p": 1.0, "max_tokens": READER_MAX_TOKENS, "enable_thinking": False, "prompt_protocol": "sag-paper-e2e-qa-v1"}, accepted_finish_reasons=("stop",))
    published = 0
    try:
        for row in rows:
            if limit is not None and published >= limit:
                break
            # A prior provider failure is a fallback checkpoint, not a final
            # answer.  A new credential slot may retry it using its own log.
            if row["id"] in output and not output[row["id"]].get("h0_provider_failure"):
                continue
            original_answer = str(row["original_answer"])
            control_answer = original[row["id"]]["answer"]
            h0_source, h0_answer, h0_error, h0_failure = "OLD_ORIGINAL", original_answer, None, False
            h0_original_match = (row["h0_event_ids"][:5] == original[row["id"]].get("context_ids")) if dataset == "hotpotqa" else same_context(row["h0_contexts"], original[row["id"]]["contexts"])
            h0_cape_match = (row["h0_event_ids"][:5] == cape[row["id"]].get("context_ids")) if dataset == "hotpotqa" else same_context(row["h0_contexts"], cape[row["id"]]["contexts"])
            if h0_original_match:
                h0_source, h0_answer = "OLD_ORIGINAL", control_answer
            elif h0_cape_match:
                h0_source, h0_answer = cape[row["id"]]["source"], cape[row["id"]]["answer"]
            else:
                h0_source = "NEW_H0_CONTEXT_PROVIDER"
                h0_answer, h0_error, h0_failure = await one_request(client, row["question"], row["h0_contexts"], original_answer)
            value = {"id": row["id"], "dataset": dataset, "question_index": row["question_index"], "question": row["question"], "answers": {"original": control_answer, "h0": h0_answer}, "sources": {"original": original[row["id"]]["source"], "h0": h0_source}, "context_changed": row["context_changed"], "h0_provider_failure": h0_failure, "h0_error": h0_error}
            append_jsonl(predictions_path, value)
            output[row["id"]] = value
            published += 1
            print(f"{dataset}: {len(output)}/{len(rows)}", flush=True)
    except (CredentialQuotaExhausted, ProviderAttemptBudgetExhausted):
        raise
    finally:
        await client.close()
        await base.close()
        await close_all_clients()
    result = {"dataset": dataset, "status": "COMPLETE" if len(output) == len(rows) else "PARTIAL", "expected": len(rows), "published": len(output), "audit": audit, "provider_accounting": provider_accounting(attempt_path), "fallbacks": sum(bool(row.get("h0_provider_failure")) for row in output.values())}
    write_json(summary_path, result)
    write_json(OUT / "status.json", {"status": f"READER_{result['status']}", "updated_at": __import__("datetime").datetime.now().astimezone().isoformat(), "dataset": dataset, "summary": result})
    return result


async def main_async(args: argparse.Namespace) -> None:
    if not (OUT / "method_freeze.json").exists():
        raise RuntimeError("run the isolated rank command first")
    if args.audit_only:
        print(json.dumps({dataset: audit_dataset(dataset) for dataset in DATASETS}, ensure_ascii=False, indent=2))
        return
    result = await run_dataset(args.dataset, args.credential_slot, args.limit, False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--credential-slot", default="primary")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only and not args.dataset:
        parser.error("--dataset is required unless --audit-only is set")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

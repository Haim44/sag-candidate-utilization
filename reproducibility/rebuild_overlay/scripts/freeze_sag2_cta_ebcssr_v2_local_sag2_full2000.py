#!/usr/bin/env python3
"""Freeze exact Local-SAG2 Full1000 inputs for CTA-v1/EBC-SSR-v2."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sqlalchemy import select

from pipeline.db import get_session_factory
from pipeline.db.models import SourceChunk, SourceEvent
from pipeline.storage.facade import close_storage_facade
from scripts.run_paired_end_to_end_qa import build_qa_messages, prompt_fingerprint


ROOT = Path(__file__).resolve().parents[1]
TRACE_ROOT = ROOT / "output/audits/sag2_ccr_scope_e2e_20260825"
BASELINE_ROOT = ROOT / "output/audits/sag2_rccr_per_3day_20260826/17_v4_exposed_transfer_full1000"
DEFAULT_OUTPUT = ROOT / "output/audits/sag2_cta_ebcssr_v2_local_sag2_full2000_20260901/001_inputs_v1"
DATASETS = {
    "2wiki": ("2wikimultihopqa", "2wikimultihopqa-20260717_233600"),
    "musique": ("musique", "musique-20260718_094500"),
}
READER_MAX_TOKENS = 30000


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def split_chunk(heading: Any, chunk_content: Any) -> tuple[str, str]:
    title = str(heading or "").strip()
    lines = str(chunk_content or "").splitlines()
    if lines and lines[0].lstrip("# ").strip() == title:
        lines = lines[1:]
    return title, "\n".join(lines).strip()


async def load_events(event_ids: list[str]) -> dict[str, dict[str, str]]:
    unique = list(dict.fromkeys(event_ids))
    output: dict[str, dict[str, str]] = {}
    async with get_session_factory()() as session:
        for start in range(0, len(unique), 1000):
            statement = (
                select(SourceEvent.id, SourceEvent.content, SourceChunk.heading, SourceChunk.content)
                .join(SourceChunk, SourceChunk.id == SourceEvent.chunk_id)
                .where(SourceEvent.id.in_(unique[start : start + 1000]))
            )
            for event_id, event_content, heading, chunk_content in (await session.execute(statement)).all():
                title, text = split_chunk(heading, chunk_content)
                output[str(event_id)] = {
                    "title": title,
                    "text": text,
                    "event_content": str(event_content or "").strip(),
                }
    if len(output) != len(unique):
        raise ValueError(f"event materialization coverage mismatch: {len(output)} != {len(unique)}")
    return output


def original_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows = [row for row in read_jsonl(path) if row.get("arm") == "original_sag"]
    result = {int(row["question_index"]): row for row in rows}
    if len(result) != 1000:
        raise ValueError(f"Original SAG2 result coverage mismatch: {len(result)}")
    return result


async def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    dataset_sources: dict[str, dict[str, Path]] = {}
    all_ids: list[str] = []
    loaded: dict[str, dict[str, Any]] = {}
    for short, (dataset, _) in DATASETS.items():
        sources = {
            "membership": BASELINE_ROOT / dataset / "membership.json",
            "baseline_inputs": BASELINE_ROOT / dataset / "qa/frozen_inputs.json",
            "baseline_results": BASELINE_ROOT / dataset / "qa/final_v4_attempt3/per_query_results.jsonl",
            "baseline_arm": BASELINE_ROOT / dataset / "runtime/arms/original_sag.json",
            "trajectory_1": TRACE_ROOT / dataset / "retrieval/trajectory_1/search_results.merged.json",
            "trajectory_1_config": TRACE_ROOT / dataset / "retrieval/trajectory_1/run_config.json",
        }
        dataset_sources[short] = sources
        membership = read_json(sources["membership"])
        baseline_inputs = read_json(sources["baseline_inputs"])["records"]
        baseline_arm = read_json(sources["baseline_arm"])["records"]
        trace = read_json(sources["trajectory_1"])
        traces = trace["records"]
        results = original_rows(sources["baseline_results"])
        if not all(len(rows) == 1000 for rows in (membership, baseline_inputs, baseline_arm, traces)):
            raise ValueError(f"{dataset}: exact Full1000 coverage is missing")
        loaded[short] = {
            "membership": membership,
            "baseline_inputs": baseline_inputs,
            "baseline_arm": baseline_arm,
            "trace_payload": trace,
            "traces": traces,
            "results": results,
        }
        all_ids.extend(
            str(event_id)
            for row in traces
            for event_id in row["sag2_trace"]["score_top_event_ids"]
        )
    event_details = await load_events(all_ids)

    top_manifest: dict[str, Any] = {
        "status": "PASS_LOCAL_SAG2_FULL2000_INPUT_FREEZE",
        "provider_calls_added": 0,
        "datasets": {},
    }
    for short, (dataset, source_config_id) in DATASETS.items():
        data = loaded[short]
        runtime_records: list[dict[str, Any]] = []
        label_records: list[dict[str, Any]] = []
        pool_sizes: list[int] = []
        method_counts: Counter[str] = Counter()
        original_match = 0
        prompt_match = 0
        for position, (member, frozen, arm, trace) in enumerate(
            zip(data["membership"], data["baseline_inputs"], data["baseline_arm"], data["traces"]), 1
        ):
            index = int(member["question_index"])
            result = data["results"][index]
            question = str(member["question"])
            if not (index == position == int(frozen["question_index"]) == int(arm["question_index"]) == int(trace["question_index"])):
                raise ValueError(f"{dataset}:{position}: question-index drift")
            if not (question == str(frozen["question"]) == str(arm["question"]) == str(trace["question"])):
                raise ValueError(f"{dataset}:{index}: question drift")
            if arm.get("error") or trace.get("error") or result.get("error"):
                raise ValueError(f"{dataset}:{index}: unresolved source error")
            event_ids = [str(value) for value in trace["sag2_trace"]["score_top_event_ids"]]
            if len(event_ids) < 10 or len(event_ids) != len(set(event_ids)):
                raise ValueError(f"{dataset}:{index}: invalid frozen candidate pool")
            pool_sizes.append(len(event_ids))
            scores = trace["sag2_trace"].get("rank_scores", {}) or {}
            candidates = []
            for rank, event_id in enumerate(event_ids, 1):
                detail = event_details[event_id]
                candidates.append({
                    "event_id": event_id,
                    "url": f"event://{event_id}",
                    "score_rank": rank,
                    "score": float(scores.get(event_id, 0.0) or 0.0),
                    **detail,
                })
            rank_ids = [str(value) for value in trace["sag2_trace"]["rank_event_ids"]]
            original_contexts = [
                {"event_id": event_id, "url": f"event://{event_id}", "title": event_details[event_id]["title"], "text": event_details[event_id]["text"]}
                for event_id in rank_ids[:5]
            ]
            rendered = [f"{row['title']}\n{row['text']}" for row in original_contexts]
            if rendered == list(arm["retrieved_docs"]):
                original_match += 1
            messages = build_qa_messages(question, rendered)
            if prompt_fingerprint("qwen3.6-flash", messages, READER_MAX_TOKENS) == str(result["prompt_sha256"]):
                prompt_match += 1
            for clue in trace["sag2_trace"].get("clues", []):
                method_counts[str((clue.get("metadata") or {}).get("method", ""))] += 1
            runtime_records.append({
                "id": f"{dataset}:{index}",
                "question_index": index,
                "question": question,
                "original_answer": str(result["predicted_answer"]),
                "original_contexts": original_contexts,
                "candidates": candidates,
                "source_config_id": source_config_id,
                "official_commit": "8bd4e7ea9833034ba9c7f3a6815a9ba715d743f6",
            })
            label_records.append({
                "id": f"{dataset}:{index}",
                "question_index": index,
                "gold_answers": list(frozen["gold_answers"]),
                "original_exact_match": float(result["exact_match"]),
                "original_f1": float(result["f1"]),
                "retrieval_metrics": dict(result.get("retrieval_metrics", {})),
            })
        checks = {
            "exact_membership_1000": len(runtime_records) == 1000,
            "original_top5_exact_1000": original_match == 1000,
            "reader_prompt_exact_1000": prompt_match == 1000,
            "full_corpus_source_config_fixed": all(row["source_config_id"] == source_config_id for row in runtime_records),
            "event_entity_recall_present": method_counts["entity_event_recall"] > 0,
            "sql_backed_expansion_present": method_counts["expand_key_to_event"] > 0,
            "no_gold_in_runtime": all("gold_answers" not in row for row in runtime_records),
            "no_errors": True,
        }
        if not all(checks.values()):
            raise ValueError(f"{dataset}: freeze checks failed: {checks}")
        runtime_path = output / dataset / "runtime_inputs.json"
        labels_path = output / dataset / "sealed_labels.json"
        membership_path = output / dataset / "frozen_membership.json"
        atomic_json(runtime_path, {
            "metadata": {
                "protocol": "local-sag2-cta-ebcssr-v2-full1000-inputs-v1",
                "dataset": dataset,
                "questions": 1000,
                "membership_sha256": sha256(dataset_sources[short]["membership"]),
                "source_config_id": source_config_id,
                "candidate_pool": "trajectory-1 pre-rerank score_top_event_ids; one immutable pool shared by all three new reranks",
                "retrieval": "full-corpus SAG2 query/event/entity recall with SQL-backed entity-event expansion",
                "gold_present": False,
            },
            "records": runtime_records,
        })
        atomic_json(labels_path, {"metadata": {"dataset": dataset, "questions": 1000, "runtime_visible": False}, "records": label_records})
        atomic_json(membership_path, {"metadata": {"dataset": dataset, "questions": 1000}, "records": membership})
        audit = {
            "status": "PASS_EXACT_LOCAL_SAG2_INPUT_ALIGNMENT",
            "dataset": dataset,
            "questions": 1000,
            "checks": checks,
            "candidate_pool_size": {"min": min(pool_sizes), "max": max(pool_sizes), "mean": sum(pool_sizes) / len(pool_sizes)},
            "structured_retrieval_method_counts": dict(sorted(method_counts.items())),
            "provider_calls_added": 0,
            "source_sha256": {name: sha256(path) for name, path in dataset_sources[short].items()},
            "artifact_sha256": {
                "runtime_inputs.json": sha256(runtime_path),
                "sealed_labels.json": sha256(labels_path),
                "frozen_membership.json": sha256(membership_path),
            },
        }
        audit_path = output / dataset / "input_alignment_audit.json"
        atomic_json(audit_path, audit)
        top_manifest["datasets"][dataset] = {**audit["artifact_sha256"], "input_alignment_audit.json": sha256(audit_path)}
    manifest_path = output / "artifact_manifest.json"
    atomic_json(manifest_path, top_manifest)
    print(json.dumps({**top_manifest, "artifact_manifest_sha256": sha256(manifest_path)}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        asyncio.run(run(args.output.resolve()))
    finally:
        asyncio.run(close_storage_facade())


if __name__ == "__main__":
    main()

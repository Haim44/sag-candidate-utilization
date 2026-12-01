#!/usr/bin/env python3
"""Run the frozen Original/CCR/SCOPE/Joint end-to-end QA ablation.

The reader prompt and EM/F1 implementation follow the official SAG benchmark
QA runner added for arXiv:2608.12129. Existing retrieval rankings are read-only.
The script first freezes title-to-passage resolution, then reuses identical
prompt generations across arms and checkpoints every provider response.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(ROOT)]

from _search_common import document_title_key
from pipeline.core.ai.factory import close_all_clients, create_llm_client
from pipeline.core.ai.models import LLMMessage, LLMRole
from pipeline.core.config import get_settings
from pipeline.evaluation.qa_evaluator import QAEvaluator
from pipeline.evaluation.utils import DatasetLoader


PROTOCOL_VERSION = "sag-paper-e2e-qa-v1"
OFFICIAL_PAPER = "https://arxiv.org/abs/2608.12129"
OFFICIAL_QA_RUNNER = (
    "https://github.com/Zleap-AI/SAG-Benchmark/blob/main/"
    "scripts/run_qa_benchmark.py"
)
QA_SYSTEM_PROMPT = (
    "You are an advanced reading comprehension assistant. Read the provided Wikipedia "
    "passages and answer the question at the end. Think briefly, then output your final "
    'answer on a new line prefixed with "Answer: ".'
)

ARM_FILES = {
    "original_sag": ("original_p1_baseline.json", "original_p1"),
    "ccr": ("p1_ccr_v26_baseline.json", "ccr_v26"),
    "scope": ("s12_rebuilt_results.json", "s12_rebuilt"),
    "joint": ("joint_v1_results.json", "joint_v1"),
}

DATASET_INPUTS = {
    "2wikimultihopqa": {
        "root": ROOT / "output/audits/ccr_scope_joint_v1_2wiki_transfer_20260816/full1000",
        "lineage": ROOT / (
            "output/2wikimultihopqa/multi/20260721_qwen_schema_compatible_repair_v3/"
            "search_results.repaired.json"
        ),
    },
    "musique": {
        "root": ROOT / "output/audits/ccr_scope_joint_v1_20260816/musique/full1000",
        "lineage": ROOT / (
            "output/musique/multi_paper_baseline_checkpointed_20260721/"
            "search_results_after_failed_query_retry.json"
        ),
    },
}
SUPPORTED_DATASETS = tuple(sorted(set(DATASET_INPUTS) | {"hotpotqa"}))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def append_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSONL at {path}:{line_number}") from error
    return rows


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def arm_titles(row: Mapping[str, Any]) -> list[str]:
    values = row.get("retrieved_docs", row.get("documents", []))
    return [str(value).strip() for value in values if str(value).strip()]


def split_passage(value: Any) -> tuple[str, str]:
    text = str(value)
    title, separator, content = text.partition("\n")
    return title.strip(), content.strip() if separator else ""


def sample_passages(dataset: str, sample: Mapping[str, Any]) -> list[tuple[str, str]]:
    if dataset == "musique":
        return [
            (str(row["title"]).strip(), str(row.get("paragraph_text", "")).strip())
            for row in sample.get("paragraphs", [])
        ]
    return [
        (str(row[0]).strip(), " ".join(str(part) for part in row[1]).strip())
        for row in sample.get("context", [])
    ]


def index_passages(
    passages: Iterable[tuple[str, str]],
) -> dict[str, list[tuple[str, str]]]:
    indexed: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for title, text in passages:
        key = document_title_key(title)
        if key:
            indexed[key].append((title, text))
    return indexed


def build_lineage_index(rows: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, list[tuple[str, str]]]]:
    output: dict[int, dict[str, list[tuple[str, str]]]] = {}
    for row in rows:
        passages = [split_passage(value) for value in row.get("retrieved_docs", [])]
        output[int(row["question_index"])] = index_passages(passages)
    return output


def resolve_passage(
    requested_title: str,
    lineage: Mapping[str, Sequence[tuple[str, str]]],
    local: Mapping[str, Sequence[tuple[str, str]]],
    corpus: Mapping[str, Sequence[tuple[str, str]]],
) -> tuple[str, dict[str, Any]]:
    key = document_title_key(requested_title)
    candidates: Sequence[tuple[str, str]] = ()
    mode = "unresolved"
    if lineage.get(key):
        candidates = lineage[key]
        mode = "saved_original_sag_lineage_first"
    elif local.get(key):
        candidates = local[key]
        mode = "question_local_unique" if len(candidates) == 1 else "question_local_first"
    elif corpus.get(key):
        candidates = corpus[key]
        mode = "pooled_corpus_first"
    if not candidates:
        raise KeyError(f"cannot resolve passage title: {requested_title}")

    resolved_title, text = candidates[0]
    passage = f"{resolved_title}\n{text}" if text else resolved_title
    return passage, {
        "requested_title": requested_title,
        "normalized_title": key,
        "resolved_title": resolved_title,
        "resolution_mode": mode,
        "candidate_count": len(candidates),
        "passage_sha256": sha256_bytes(passage.encode("utf-8")),
    }


def prepare_frozen_inputs(dataset: str, output_dir: Path, qa_top_k: int) -> Path:
    frozen_path = output_dir / "frozen_inputs.json"
    if frozen_path.exists():
        frozen = load_json(frozen_path)
        frozen_dataset = str(frozen.get("metadata", {}).get("dataset", ""))
        if frozen_dataset != dataset:
            raise ValueError(
                f"frozen input dataset mismatch: expected {dataset}, found {frozen_dataset}"
            )
        records = frozen.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError(f"frozen inputs contain no records: {frozen_path}")
        expected_hash = str(frozen.get("metadata", {}).get("records_sha256", ""))
        if not expected_hash or canonical_hash(records) != expected_hash:
            raise ValueError(f"frozen input records hash mismatch: {frozen_path}")
        return frozen_path

    if dataset == "hotpotqa":
        raise FileNotFoundError(
            "hotpotqa requires a pre-frozen stage-specific frozen_inputs.json"
        )
    if dataset not in DATASET_INPUTS:
        raise ValueError(f"unsupported dataset: {dataset}")
    settings = DATASET_INPUTS[dataset]
    arm_root = Path(settings["root"])
    lineage_path = Path(settings["lineage"])
    evaluation_path = arm_root / "evaluation.json"
    dataset_dir = ROOT / "pipeline/evaluation/dataset"
    samples_path = dataset_dir / f"{dataset}.json"
    corpus_path = dataset_dir / f"{dataset}_corpus.json"

    source_paths = {
        "lineage": lineage_path,
        "evaluation": evaluation_path,
        "samples": samples_path,
        "corpus": corpus_path,
        **{arm: arm_root / value[0] for arm, value in ARM_FILES.items()},
    }
    missing = [relative(path) for path in source_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing frozen sources: {missing}")

    loader = DatasetLoader(dataset)
    samples = loader.load_samples()
    gold_answers = [sorted(values) for values in loader.get_gold_answers()]
    corpus_rows = load_json(corpus_path)
    corpus = index_passages(
        (str(row["title"]).strip(), str(row.get("text", "")).strip())
        for row in corpus_rows
    )
    local_by_index = {
        index: index_passages(sample_passages(dataset, sample))
        for index, sample in enumerate(samples, 1)
    }
    lineage_rows = load_json(lineage_path)
    if isinstance(lineage_rows, dict):
        lineage_rows = lineage_rows.get("records", [])
    lineage = build_lineage_index(lineage_rows)

    arm_rows: dict[str, dict[int, Mapping[str, Any]]] = {}
    for arm, (filename, _) in ARM_FILES.items():
        payload = load_json(arm_root / filename)
        rows = {int(row["question_index"]): row for row in payload.get("records", [])}
        arm_rows[arm] = rows

    evaluation_payload = load_json(evaluation_path)
    evaluation = {
        int(row["question_index"]): row["metrics"]
        for row in evaluation_payload.get("records", [])
    }
    expected = set(range(1, len(samples) + 1))
    for arm, rows in arm_rows.items():
        if set(rows) != expected:
            raise ValueError(f"{dataset}/{arm} does not exactly cover all questions")
    if set(evaluation) != expected or set(lineage) != expected:
        raise ValueError(f"{dataset} evaluation or lineage coverage is incomplete")

    records: list[dict[str, Any]] = []
    resolution_counts: Counter[str] = Counter()
    for index in sorted(expected):
        question = str(samples[index - 1]["question"])
        arms: dict[str, Any] = {}
        for arm, (_, metric_key) in ARM_FILES.items():
            source = arm_rows[arm][index]
            if source.get("error"):
                raise ValueError(f"retrieval error in {dataset}/{arm}/q{index}: {source['error']}")
            titles = arm_titles(source)[:qa_top_k]
            passages: list[str] = []
            audit: list[dict[str, Any]] = []
            for title in titles:
                passage, resolved = resolve_passage(
                    title,
                    lineage[index],
                    local_by_index[index],
                    corpus,
                )
                passages.append(passage)
                audit.append(resolved)
                resolution_counts[resolved["resolution_mode"]] += 1
            arms[arm] = {
                "titles": titles,
                "passages": passages,
                "context_sha256": canonical_hash(passages),
                "resolution_audit": audit,
                "retrieval_metrics": evaluation[index][metric_key],
                "route": source.get("route", "BASELINE"),
            }
        records.append(
            {
                "question_index": index,
                "question": question,
                "gold_answers": gold_answers[index - 1],
                "arms": arms,
            }
        )

    payload = {
        "metadata": {
            "protocol_version": PROTOCOL_VERSION,
            "created_at_utc": utc_now(),
            "dataset": dataset,
            "questions": len(records),
            "arms": list(ARM_FILES),
            "qa_top_k": qa_top_k,
            "reader_model": "qwen3.6-flash",
            "temperature": 0.0,
            "top_p": 1.0,
            "thinking_enabled": False,
            "prompt_system": QA_SYSTEM_PROMPT,
            "prompt_template": (
                "Wikipedia Title: {title\\npassage}\\n\\n..."
                "Question: {question}\\nThought: "
            ),
            "official_paper": OFFICIAL_PAPER,
            "official_qa_runner": OFFICIAL_QA_RUNNER,
            "evidence_label": (
                "exposed exploratory paired end-to-end QA; retrieval rankings were "
                "previously observed"
            ),
            "resolution_policy": [
                "same-question saved Original SAG full-passage lineage, first matching title",
                "same-question dataset passage with matching title, without reading supporting labels",
                "first pooled-corpus passage with matching title",
            ],
            "resolution_counts": dict(sorted(resolution_counts.items())),
            "source_files": {
                name: {"path": relative(path), "sha256": sha256_file(path)}
                for name, path in source_paths.items()
            },
            "git_commit": git_commit(),
            "runtime_uses_gold_for_generation": False,
            "gold_used_only_after_generation": True,
        },
        "records": records,
    }
    payload["metadata"]["records_sha256"] = canonical_hash(records)
    atomic_json(frozen_path, payload)
    return frozen_path


def build_qa_messages(question: str, passages: Sequence[str]) -> list[LLMMessage]:
    user = "".join(f"Wikipedia Title: {passage}\n\n" for passage in passages)
    user += f"Question: {question}\nThought: "
    return [
        LLMMessage(role=LLMRole.SYSTEM, content=QA_SYSTEM_PROMPT),
        LLMMessage(role=LLMRole.USER, content=user),
    ]


def extract_answer(response_text: str) -> str:
    if not response_text:
        return ""
    marker = "answer:"
    offset = response_text.lower().rfind(marker)
    return response_text[offset + len(marker) :].strip() if offset >= 0 else response_text.strip()


def prompt_fingerprint(
    model: str,
    messages: Sequence[LLMMessage],
    max_tokens: int,
) -> str:
    return canonical_hash(
        {
            "protocol": PROTOCOL_VERSION,
            "model": model,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "thinking_enabled": False,
            "messages": [message.to_dict() for message in messages],
        }
    )


def generation_index(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        output[str(row["prompt_sha256"])] = row
    return output


async def generate_missing(
    frozen: Mapping[str, Any],
    output_dir: Path,
    model: str,
    max_concurrency: int,
    limit: int | None,
    retry_errors: bool,
) -> dict[str, dict[str, Any]]:
    raw_path = output_dir / "raw_generation/generations.jsonl"
    cache = generation_index(raw_path)
    settings = get_settings()
    if settings.llm_model != model:
        raise ValueError(f"LLM_MODEL must be {model}, found {settings.llm_model}")
    if settings.llm_enable_think:
        raise ValueError("LLM_ENABLE_THINK must be false for the frozen reader")
    if not math.isclose(settings.llm_top_p, 1.0):
        raise ValueError(f"LLM_TOP_P must be 1.0, found {settings.llm_top_p}")

    selected = list(frozen["records"])[:limit]
    prompts: dict[str, list[LLMMessage]] = {}
    owners: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in selected:
        for arm in ARM_FILES:
            messages = build_qa_messages(
                record["question"], record["arms"][arm]["passages"]
            )
            fingerprint = prompt_fingerprint(
                model, messages, settings.llm_max_tokens
            )
            prompts.setdefault(fingerprint, messages)
            owners[fingerprint].append(
                {"question_index": record["question_index"], "arm": arm}
            )

    missing = [
        key
        for key in prompts
        if key not in cache or (retry_errors and cache[key].get("error"))
    ]
    if not missing:
        return cache

    client = await create_llm_client(
        scenario="general",
        model_config={
            "model": model,
            "temperature": 0.0,
            "top_p": 1.0,
            # Each JSONL row must correspond to exactly one provider attempt.
            # Failed prompts are retried explicitly with --retry-errors.
            "with_retry": False,
        },
    )
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def one(fingerprint: str) -> dict[str, Any]:
        try:
            async with semaphore:
                started = time.perf_counter()
                response = await client.chat(
                    messages=prompts[fingerprint], temperature=0.0
                )
            return {
                "prompt_sha256": fingerprint,
                "owners": owners[fingerprint],
                "created_at_utc": utc_now(),
                "model": response.model,
                "raw_response": response.content,
                "predicted_answer": extract_answer(response.content),
                "finish_reason": response.finish_reason,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "latency_seconds": round(time.perf_counter() - started, 6),
                "error": None,
            }
        except Exception as error:
            elapsed = (
                round(time.perf_counter() - started, 6)
                if "started" in locals()
                else 0.0
            )
            return {
                "prompt_sha256": fingerprint,
                "owners": owners[fingerprint],
                "created_at_utc": utc_now(),
                "model": model,
                "raw_response": "",
                "predicted_answer": "",
                "finish_reason": "error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "latency_seconds": elapsed,
                "error": f"{type(error).__name__}: {error}",
            }

    try:
        batch_size = max(1, max_concurrency * 2)
        for offset in range(0, len(missing), batch_size):
            batch_keys = missing[offset : offset + batch_size]
            rows = await asyncio.gather(*(one(key) for key in batch_keys))
            append_jsonl(raw_path, rows)
            cache.update({str(row["prompt_sha256"]): row for row in rows})
            errors = sum(bool(row.get("error")) for row in rows)
            print(
                f"QA prompts completed={min(offset + len(rows), len(missing))}/{len(missing)} "
                f"batch_errors={errors}",
                flush=True,
            )
    finally:
        underlying_client = getattr(client, "client", client)
        if hasattr(underlying_client, "close"):
            await underlying_client.close()
        await close_all_clients()
    return cache


def materialize_results(
    frozen: Mapping[str, Any],
    output_dir: Path,
    model: str,
    limit: int | None,
    cache: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    path = output_dir / "per_query_results.jsonl"
    existing_rows = read_jsonl(path)
    existing = {
        (int(row["question_index"]), str(row["arm"])): row
        for row in existing_rows
    }
    evaluator = QAEvaluator()
    settings = get_settings()
    additions: list[dict[str, Any]] = []
    selected = list(frozen["records"])[:limit]
    for record in selected:
        for arm in ARM_FILES:
            key = (int(record["question_index"]), arm)
            if key in existing and not existing[key].get("error"):
                continue
            messages = build_qa_messages(
                record["question"], record["arms"][arm]["passages"]
            )
            fingerprint = prompt_fingerprint(model, messages, settings.llm_max_tokens)
            generation = cache[fingerprint]
            prediction = str(generation.get("predicted_answer", ""))
            scores = evaluator.evaluate_single_query(
                prediction, list(record["gold_answers"])
            )
            row = {
                "question_index": int(record["question_index"]),
                "question": record["question"],
                "arm": arm,
                "prompt_sha256": fingerprint,
                "context_sha256": record["arms"][arm]["context_sha256"],
                "retrieved_titles": record["arms"][arm]["titles"],
                "route": record["arms"][arm]["route"],
                "retrieval_metrics": record["arms"][arm]["retrieval_metrics"],
                "predicted_answer": prediction,
                "gold_answers": record["gold_answers"],
                "exact_match": scores["exact_match"],
                "f1": scores["f1"],
                "prompt_tokens": int(generation.get("prompt_tokens", 0)),
                "completion_tokens": int(generation.get("completion_tokens", 0)),
                "total_tokens": int(generation.get("total_tokens", 0)),
                "latency_seconds": float(generation.get("latency_seconds", 0.0)),
                "generation_reused_across_arms": len(generation.get("owners", [])) > 1,
                "audited_provider_fallback": bool(
                    generation.get("audited_provider_fallback", False)
                ),
                "error": generation.get("error"),
            }
            existing[key] = row
            additions.append(row)
    if additions:
        append_jsonl(path, additions)
    return [existing[key] for key in sorted(existing)]


def write_input_quality_audit(frozen: Mapping[str, Any], output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    counts: dict[str, Counter[int]] = {arm: Counter() for arm in ARM_FILES}
    for record in frozen["records"]:
        for arm in ARM_FILES:
            context_count = len(record["arms"][arm]["passages"])
            counts[arm][context_count] += 1
            if context_count < int(frozen["metadata"]["qa_top_k"]):
                rows.append(
                    {
                        "question_index": int(record["question_index"]),
                        "arm": arm,
                        "context_count": context_count,
                        "question": record["question"],
                    }
                )
    payload = {
        "dataset": frozen["metadata"]["dataset"],
        "qa_top_k": frozen["metadata"]["qa_top_k"],
        "context_count_distribution": {
            arm: {str(key): value for key, value in sorted(distribution.items())}
            for arm, distribution in counts.items()
        },
        "shortfall_rows": rows,
        "policy": (
            "Preserve the frozen retrieval output. Do not add post-hoc candidates; "
            "evaluate short contexts as returned and report them as retrieval shortfalls."
        ),
    }
    atomic_json(output_dir / "input_quality_audit.json", payload)


def paired_bootstrap(
    treatment: np.ndarray,
    baseline: np.ndarray,
    samples: int = 10_000,
    seed: int = 20260825,
) -> dict[str, float]:
    delta = treatment - baseline
    rng = np.random.default_rng(seed)
    n = len(delta)
    batch = 500
    means: list[np.ndarray] = []
    for offset in range(0, samples, batch):
        count = min(batch, samples - offset)
        indices = rng.integers(0, n, size=(count, n))
        means.append(delta[indices].mean(axis=1))
    distribution = np.concatenate(means)
    return {
        "difference": float(delta.mean()),
        "ci95_low": float(np.quantile(distribution, 0.025)),
        "ci95_high": float(np.quantile(distribution, 0.975)),
        "bootstrap_samples": samples,
        "seed": seed,
    }


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    lower = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(lower + 1)) / (2**n)
    return min(1.0, 2 * tail)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def transfer_label(retrieval_delta: float, qa_delta: float) -> str:
    epsilon = 1e-12
    r = "improved" if retrieval_delta > epsilon else "worsened" if retrieval_delta < -epsilon else "same"
    q = "improved" if qa_delta > epsilon else "worsened" if qa_delta < -epsilon else "same"
    labels = {
        ("improved", "improved"): "A_SUCCESSFUL_TRANSFER",
        ("improved", "same"): "B_RETRIEVAL_GAIN_QA_UNCHANGED",
        ("same", "improved"): "C_GENERATION_SIDE_GAIN",
        ("worsened", "worsened"): "D_NEGATIVE_TRANSFER",
        ("improved", "worsened"): "E_RETRIEVAL_GAIN_QA_DEGRADED",
    }
    return labels.get((r, q), f"OTHER_{r.upper()}_{q.upper()}")


def selected_question_indices(
    frozen: Mapping[str, Any], logical_questions: int
) -> set[int]:
    return {
        int(record["question_index"])
        for record in list(frozen["records"])[:logical_questions]
    }


def summarize(
    frozen: Mapping[str, Any],
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    logical_questions: int,
    input_price: float | None,
    output_price: float | None,
) -> dict[str, Any]:
    expected = selected_question_indices(frozen, logical_questions)
    selected = [row for row in rows if int(row["question_index"]) in expected]
    by_arm: dict[str, list[Mapping[str, Any]]] = {
        arm: sorted(
            [row for row in selected if row["arm"] == arm],
            key=lambda row: int(row["question_index"]),
        )
        for arm in ARM_FILES
    }
    coverage = {
        arm: {int(row["question_index"]) for row in arm_rows}
        for arm, arm_rows in by_arm.items()
    }
    errors = {
        arm: sum(bool(row.get("error")) for row in arm_rows)
        for arm, arm_rows in by_arm.items()
    }
    complete = all(values == expected for values in coverage.values()) and not any(errors.values())

    metrics: dict[str, Any] = {}
    for arm, arm_rows in by_arm.items():
        valid = [row for row in arm_rows if not row.get("error")]
        metrics[arm] = {
            "questions": len(arm_rows),
            "valid_questions": len(valid),
            "errors": errors[arm],
            "audited_provider_fallbacks": sum(
                bool(row.get("audited_provider_fallback")) for row in arm_rows
            ),
            "exact_match": sum(float(row["exact_match"]) for row in valid) / len(valid) if valid else 0.0,
            "f1": sum(float(row["f1"]) for row in valid) / len(valid) if valid else 0.0,
            "mean_context_documents": (
                sum(len(row["retrieved_titles"]) for row in arm_rows) / len(arm_rows)
                if arm_rows else 0.0
            ),
            "context_shortfall_questions": sum(
                len(row["retrieved_titles"]) < int(frozen["metadata"]["qa_top_k"])
                for row in arm_rows
            ),
            "zero_context_questions": sum(
                not row["retrieved_titles"] for row in arm_rows
            ),
            **{
                f"recall@{k}": sum(
                    float(row["retrieval_metrics"][f"recall@{k}"]) for row in arm_rows
                ) / len(arm_rows) if arm_rows else 0.0
                for k in (1, 2, 5, 10)
            },
            "logical_prompt_tokens": sum(int(row["prompt_tokens"]) for row in arm_rows),
            "logical_completion_tokens": sum(int(row["completion_tokens"]) for row in arm_rows),
            "logical_latency_seconds": sum(float(row["latency_seconds"]) for row in arm_rows),
        }

    comparisons: dict[str, Any] = {}
    if complete:
        baseline = by_arm["original_sag"]
        for arm in ("ccr", "scope", "joint"):
            treatment = by_arm[arm]
            comparison: dict[str, Any] = {}
            for metric in ("exact_match", "f1"):
                base_values = np.array([float(row[metric]) for row in baseline])
                treatment_values = np.array([float(row[metric]) for row in treatment])
                delta = treatment_values - base_values
                wins = int(np.sum(delta > 1e-12))
                losses = int(np.sum(delta < -1e-12))
                comparison[metric] = {
                    **paired_bootstrap(treatment_values, base_values),
                    "wins": wins,
                    "losses": losses,
                    "ties": logical_questions - wins - losses,
                    "sign_test_p_two_sided": sign_test_p(wins, losses),
                }
            comparisons[f"{arm}_vs_original_sag"] = comparison

    active_prompts = {str(row["prompt_sha256"]) for row in selected}
    generation_rows = [
        row
        for row in read_jsonl(output_dir / "raw_generation/generations.jsonl")
        if str(row["prompt_sha256"]) in active_prompts
    ]
    generation_attempts = [
        row for row in generation_rows if row.get("provider_call", True)
    ]
    successful_generations = [row for row in generation_attempts if not row.get("error")]
    audited_fallbacks = [
        row for row in generation_rows if row.get("audited_provider_fallback")
    ]
    billed_prompt = sum(int(row.get("prompt_tokens", 0)) for row in successful_generations)
    billed_completion = sum(int(row.get("completion_tokens", 0)) for row in successful_generations)
    cost = None
    if input_price is not None and output_price is not None:
        cost = billed_prompt * input_price / 1_000_000 + billed_completion * output_price / 1_000_000

    summary = {
        "metadata": {
            "protocol_version": PROTOCOL_VERSION,
            "dataset": frozen["metadata"]["dataset"],
            "generated_at_utc": utc_now(),
            "logical_questions": logical_questions,
            "complete": complete,
            "evidence_label": frozen["metadata"].get(
                "evidence_label",
                "official SAG2 frozen four-arm paired end-to-end QA",
            ),
            "frozen_inputs_sha256": sha256_file(output_dir / "frozen_inputs.json"),
        },
        "metrics": metrics,
        "comparisons": comparisons,
        "billing": {
            "unique_prompts": len(active_prompts),
            "provider_calls": len(generation_attempts),
            "successful_provider_calls": len(successful_generations),
            "provider_errors": len(generation_attempts) - len(successful_generations),
            "audited_provider_fallbacks": len(audited_fallbacks),
            "prompt_tokens": billed_prompt,
            "completion_tokens": billed_completion,
            "total_tokens": billed_prompt + billed_completion,
            "estimated_cost": cost,
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
        },
    }
    atomic_json(output_dir / "summary.json", summary)

    metric_rows = []
    for arm, values in metrics.items():
        metric_rows.append({"dataset": summary["metadata"]["dataset"], "arm": arm, **values})
    fields = [
        "dataset", "arm", "questions", "valid_questions", "errors",
        "audited_provider_fallbacks",
        "recall@1", "recall@2", "recall@5", "recall@10",
        "exact_match", "f1", "logical_prompt_tokens",
        "logical_completion_tokens", "logical_latency_seconds",
        "mean_context_documents", "context_shortfall_questions",
        "zero_context_questions",
    ]
    write_csv(output_dir / "summary_metrics.csv", metric_rows, fields)
    write_csv(output_dir / "ablation_summary.csv", metric_rows, fields)

    if complete:
        original = {int(row["question_index"]): row for row in by_arm["original_sag"]}
        joint = {int(row["question_index"]): row for row in by_arm["joint"]}
        transfer_rows = []
        for index in sorted(expected):
            base = original[index]
            treatment = joint[index]
            retrieval_delta = (
                float(treatment["retrieval_metrics"]["recall@5"])
                - float(base["retrieval_metrics"]["recall@5"])
            )
            qa_delta = float(treatment["f1"]) - float(base["f1"])
            transfer_rows.append(
                {
                    "question_index": index,
                    "question": base["question"],
                    "retrieval_recall5_original": base["retrieval_metrics"]["recall@5"],
                    "retrieval_recall5_joint": treatment["retrieval_metrics"]["recall@5"],
                    "retrieval_recall5_delta": retrieval_delta,
                    "qa_f1_original": base["f1"],
                    "qa_f1_joint": treatment["f1"],
                    "qa_f1_delta": qa_delta,
                    "exact_match_original": base["exact_match"],
                    "exact_match_joint": treatment["exact_match"],
                    "label": transfer_label(retrieval_delta, qa_delta),
                }
            )
        write_csv(
            output_dir / "transfer_analysis.csv",
            transfer_rows,
            list(transfer_rows[0]),
        )
        failure_rows = [
            row for row in transfer_rows
            if row["label"] in {"D_NEGATIVE_TRANSFER", "E_RETRIEVAL_GAIN_QA_DEGRADED"}
            or float(row["qa_f1_delta"]) < 0
        ]
        write_csv(
            output_dir / "failure_cases.csv",
            failure_rows,
            list(transfer_rows[0]),
        )
    return summary


def write_run_config(
    output_dir: Path,
    frozen_path: Path,
    args: argparse.Namespace,
) -> None:
    path = output_dir / "run_config.json"
    settings = get_settings()
    config = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset": args.dataset_name,
        "model": args.model,
        "qa_top_k": args.qa_top_k,
        "temperature": 0.0,
        "top_p": 1.0,
        "thinking_enabled": False,
        "provider_base_url": settings.llm_base_url,
        "max_concurrency": args.max_concurrency,
        "frozen_inputs": relative(frozen_path),
        "frozen_inputs_sha256": sha256_file(frozen_path),
        "git_commit": git_commit(),
        "created_at_utc": utc_now(),
    }
    if path.exists():
        existing = load_json(path)
        immutable = (
            "protocol_version", "dataset", "model", "qa_top_k", "temperature",
            "top_p", "thinking_enabled", "frozen_inputs_sha256",
        )
        mismatches = [key for key in immutable if existing.get(key) != config.get(key)]
        if (
            "provider_base_url" in existing
            and existing["provider_base_url"] != config["provider_base_url"]
        ):
            mismatches.append("provider_base_url")
        if mismatches:
            raise ValueError(f"run_config immutable mismatch: {mismatches}")
        if "provider_base_url" not in existing:
            existing["provider_base_url"] = config["provider_base_url"]
            atomic_json(path, existing)
        return
    atomic_json(path, config)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default="qwen3.6-flash")
    parser.add_argument("--qa-top-k", type=int, default=5)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    args = parser.parse_args()

    if args.qa_top_k != 5:
        raise ValueError("qa_top_k is frozen at 5 for paper alignment")
    output_dir = args.output_dir or (
        ROOT / "output/audits/end_to_end_qa_20260825" / args.dataset_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = prepare_frozen_inputs(args.dataset_name, output_dir, args.qa_top_k)
    frozen = load_json(frozen_path)
    write_input_quality_audit(frozen, output_dir)
    write_run_config(output_dir, frozen_path, args)
    print(
        json.dumps(
            {
                "frozen_inputs": relative(frozen_path),
                "questions": len(frozen["records"]),
                "records_sha256": frozen["metadata"]["records_sha256"],
                "resolution_counts": frozen["metadata"]["resolution_counts"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.prepare_only:
        return

    logical_questions = min(args.limit or len(frozen["records"]), len(frozen["records"]))
    cache = await generate_missing(
        frozen,
        output_dir,
        args.model,
        args.max_concurrency,
        logical_questions,
        args.retry_errors,
    )
    rows = materialize_results(
        frozen, output_dir, args.model, logical_questions, cache
    )
    summary = summarize(
        frozen,
        output_dir,
        rows,
        logical_questions,
        args.input_price_per_million,
        args.output_price_per_million,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    asyncio.run(main())

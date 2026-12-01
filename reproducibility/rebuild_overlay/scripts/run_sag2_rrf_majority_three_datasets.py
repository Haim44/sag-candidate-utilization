#!/usr/bin/env python3
"""Offline RRF(k=60) and three-trajectory majority-vote controls.

This script is deliberately isolated from retrieval, Reader, provider and
database code.  It only consumes frozen files listed in the accompanying plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import string
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "output/audits/sag2_rrf_majority_three_datasets_20260909_v3"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
EPS = 1e-12

SPLIT = ROOT / "output/audits/sag2_cta_ebc_v5_full2000_20260905_retry4/001_split_v1/split_manifest.json"
CAPE_ROOT = ROOT / "output/audits/cape_fullrank_h0_three_datasets_v2_20260908"
CAPE_FEATURE_ROOT = ROOT / "output/audits/sag2_cape_v5_full2000_20260905/001_label_free_features_v1"
ANSWER_ROOT = ROOT / "output/audits/sag2_cta_ebcssr_v2_local_sag2_full2000_20260901"
ANSWER_V5 = ROOT / "output/audits/sag2_cta_ebc_v5_full2000_20260905_retry4"
HOT = ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_immutable_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json_bytes(value)
    if path.exists():
        if path.read_bytes() != body:
            raise RuntimeError(f"immutable artifact drift: {path}")
        return digest(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(body)
    temporary.replace(path)
    return digest(path)


def write_immutable_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise RuntimeError(f"immutable artifact drift: {path}")
        return digest(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(body)
    temporary.replace(path)
    return digest(path)


def status(name: str, **fields: Any) -> None:
    write_immutable_json(OUT / "status.json", {"status": name, **fields}) if not (OUT / "status.json").exists() else (OUT / "status.json").write_bytes(json_bytes({"status": name, **fields}))


def normalize_vote(value: object) -> str:
    text = str(value).casefold()
    text = "".join(character for character in text if character not in string.punctuation)
    for article in ("a", "an", "the"):
        text = " ".join(token for token in text.split() if token != article)
    return " ".join(text.split())


def metric_normalize(value: object) -> str:
    lowered = str(value).lower()
    no_punctuation = "".join(character for character in lowered if character not in string.punctuation)
    return " ".join(token for token in no_punctuation.split() if token not in {"a", "an", "the"})


def regular_metrics(prediction: str, gold: list[str]) -> dict[str, float]:
    predicted = metric_normalize(prediction).split()
    best_em, best_f1 = 0.0, 0.0
    for answer in gold:
        accepted = metric_normalize(answer).split()
        best_em = max(best_em, float(predicted == accepted))
        if not predicted or not accepted:
            score = float(predicted == accepted)
        else:
            overlap = sum((Counter(predicted) & Counter(accepted)).values())
            score = 0.0 if not overlap else 2.0 * overlap / (len(predicted) + len(accepted))
        best_f1 = max(best_f1, score)
    return {"em": best_em, "f1": best_f1}


def hotpot_metrics(prediction: str, gold: str) -> dict[str, float]:
    p, g = metric_normalize(prediction), metric_normalize(gold)
    em = float(p == g)
    if p != g and (p in {"yes", "no", "noanswer"} or g in {"yes", "no", "noanswer"}):
        return {"em": em, "f1": 0.0}
    left, right = p.split(), g.split()
    overlap = sum((Counter(left) & Counter(right)).values())
    return {"em": em, "f1": 2.0 * overlap / (len(left) + len(right)) if overlap else 0.0}


def rrf_ranking(candidate_ids: list[str], trajectory_rankings: list[list[str]]) -> tuple[list[str], dict[str, float]]:
    if len(trajectory_rankings) != 3:
        raise ValueError("RRF requires exactly three trajectory rankings")
    pool = [str(value) for value in candidate_ids]
    if len(pool) < 10 or len(pool) != len(set(pool)):
        raise ValueError("candidate pool must have at least ten unique identities")
    ranks: list[dict[str, int]] = []
    for ranking in trajectory_rankings:
        values = [str(value) for value in ranking]
        if len(values) != 10 or len(values) != len(set(values)) or not set(values) <= set(pool):
            raise ValueError("invalid trajectory Top10")
        ranks.append({value: index + 1 for index, value in enumerate(values)})
    scores = {
        candidate: float(sum((Fraction(1, 60 + rank[candidate]) for rank in ranks if candidate in rank), Fraction(0)))
        for candidate in pool
    }
    return sorted(pool, key=lambda candidate: (-scores[candidate], candidate))[:10], scores


def majority_vote(original: str, trajectories: list[str]) -> dict[str, Any]:
    if len(trajectories) != 3 or any(value is None for value in trajectories):
        raise ValueError("Majority Vote requires exactly three present trajectory answers")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, answer in enumerate(trajectories, 1):
        normalized = normalize_vote(answer)
        if normalized:
            groups[normalized].append(index)
    winners = [(norm, indices) for norm, indices in groups.items() if len(indices) >= 2]
    if len(winners) > 1:
        raise AssertionError("three votes cannot create two distinct majorities")
    if not winners:
        return {"answer": original, "action": False, "reason": "NO_TWO_OF_THREE_MAJORITY", "winner_normalized": None, "winner_trajectory": None, "groups": dict(groups)}
    normalized, indices = winners[0]
    if normalized == normalize_vote(original):
        return {"answer": original, "action": False, "reason": "MAJORITY_EQUALS_ORIGINAL", "winner_normalized": normalized, "winner_trajectory": min(indices), "groups": dict(groups)}
    index = min(indices) - 1
    return {"answer": trajectories[index], "action": True, "reason": "TWO_OF_THREE_MAJORITY", "winner_normalized": normalized, "winner_trajectory": index + 1, "groups": dict(groups)}


def feature_rankings(feature: dict[str, Any]) -> list[list[str]]:
    pool = [str(row["document_id"]) for row in feature["runtime_candidates"]]
    rankings: list[list[str]] = []
    for feature_index in range(3):
        pairs: list[tuple[int, str]] = []
        for row in feature["runtime_candidates"]:
            value = float(row["features"][feature_index])
            if value == 0:
                continue
            rank = round(1.0 / value)
            if not 1 <= rank <= 10 or abs(value - 1.0 / rank) > 1e-10:
                raise ValueError(f"invalid reciprocal rank {value}")
            pairs.append((rank, str(row["document_id"])))
        pairs.sort()
        if len(pairs) != 10 or [rank for rank, _ in pairs] != list(range(1, 11)):
            raise ValueError("feature trajectory does not contain ranks 1..10")
        rankings.append([item[1] for item in pairs])
    if not set(rankings[0]) <= set(pool):
        raise AssertionError("first trajectory not in candidate pool")
    return rankings


def source_paths() -> list[Path]:
    paths = [SPLIT, CAPE_ROOT / "05_metrics/retrieval_results.json", ANSWER_V5 / "003_test_v1/per_query_results.jsonl", ANSWER_V5 / "004_test_inference_correction_v1/corrected_test_results.json", HOT / "001_split/test_membership.json", HOT / "017_frozen_test_score/test_report.json"]
    for dataset in ("2wikimultihopqa", "musique"):
        paths += [CAPE_ROOT / f"02_rankings/{dataset}.jsonl", CAPE_FEATURE_ROOT / f"{dataset}.jsonl", ANSWER_ROOT / f"003_full1000_run_v1/{dataset}/predictions.jsonl", ANSWER_ROOT / f"001_inputs_v1/{dataset}/sealed_labels.json", ROOT / f"pipeline/evaluation/dataset/{dataset}.json"]
    paths += [CAPE_ROOT / "02_rankings/hotpotqa.jsonl", ROOT / "pipeline/evaluation/dataset/hotpotqa.json"]
    paths += list((HOT / "006_answers/test/features").glob("*.json")) + list((HOT / "006_answers/test/records").glob("*.json"))
    return paths


def test_ids() -> dict[str, list[str]]:
    split = read_json(SPLIT)
    result = {dataset: [str(value) for value in split["datasets"][dataset]["test"]] for dataset in ("2wikimultihopqa", "musique")}
    result["hotpotqa"] = [str(row["sample_id"]) for row in read_json(HOT / "001_split/test_membership.json")]
    for dataset, values in result.items():
        if len(values) != 200 or len(values) != len(set(values)):
            raise ValueError(f"invalid Test200 membership: {dataset}")
    return result


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    members = test_ids()
    latest_rankings = {dataset: {str(row["id"]): row for row in read_jsonl(CAPE_ROOT / f"02_rankings/{dataset}.jsonl")} for dataset in DATASETS}
    current_answers = {str(row["id"]): row for row in read_jsonl(ANSWER_V5 / "003_test_v1/per_query_results.jsonl")}
    hot_current = {str(row["id"]): row for row in read_json(HOT / "017_frozen_test_score/test_report.json")["per_question_predictions"]}
    audit: dict[str, Any] = {"datasets": {}, "provider_calls_added": 0, "runtime_uses_gold": False}
    for dataset in DATASETS:
        retrieval_rows, answer_rows = [], []
        if dataset in {"2wikimultihopqa", "musique"}:
            feature_by_id = {str(row["id"]): row for row in read_jsonl(CAPE_FEATURE_ROOT / f"{dataset}.jsonl")}
            prediction_by_id = {str(row["id"]): row for row in read_jsonl(ANSWER_ROOT / f"003_full1000_run_v1/{dataset}/predictions.jsonl")}
        else:
            feature_by_id = {path.stem: read_json(path) for path in (HOT / "006_answers/test/features").glob("*.json")}
            prediction_by_id = {path.stem: read_json(path) for path in (HOT / "006_answers/test/records").glob("*.json")}
        for qid in members[dataset]:
            feature, latest = feature_by_id[qid], latest_rankings[dataset][qid]
            trajectories = feature_rankings(feature)
            if trajectories[0] != [str(value) for value in feature["original_top10"]] or trajectories[0] != [str(value) for value in latest["original_ranking"]]:
                raise ValueError(f"Original ranking drift: {dataset}:{qid}")
            if dataset == "hotpotqa" and trajectories != [[str(value) for value in ranking] for ranking in feature["trajectory_rankings"]]:
                raise ValueError(f"Hotpot trajectory drift: {qid}")
            retrieval_rows.append({"dataset": dataset, "id": qid, "question": str(feature["question"]), "question_index": int(feature["question_index"]), "candidate_ids": [str(row["document_id"]) for row in feature["runtime_candidates"]], "trajectory_rankings": trajectories, "original_ranking": [str(value) for value in latest["original_ranking"]], "h0_ranking": [str(value) for value in latest["h0_ranking"]], "document_keys": dict(feature["document_keys"])})
            source = prediction_by_id[qid]
            original = str(source["original_answer"] if dataset == "hotpotqa" else source["answers"]["original_sag2"])
            trajectories_answer = [str(value) for value in source["trajectory_answers"]]
            if len(trajectories_answer) != 3:
                raise ValueError(f"trajectory answer count drift: {dataset}:{qid}")
            if dataset == "hotpotqa":
                frozen_original = str(hot_current[qid]["predictions"]["original_sag"])
            else:
                frozen_original = str(current_answers[qid]["answers"]["original"])
            if original != frozen_original:
                raise ValueError(f"answer Original drift: {dataset}:{qid}")
            answer_rows.append({"dataset": dataset, "id": qid, "question": str(source["question"]), "question_index": int(source["question_index"]), "original_answer": original, "trajectory_answers": trajectories_answer})
        write_immutable_jsonl(OUT / f"02_inputs/{dataset}_retrieval.jsonl", retrieval_rows)
        write_immutable_jsonl(OUT / f"02_inputs/{dataset}_answers.jsonl", answer_rows)
        audit["datasets"][dataset] = {"retrieval_rows": len(retrieval_rows), "answer_rows": len(answer_rows), "empty_trajectory_answers": sum(not answer for row in answer_rows for answer in row["trajectory_answers"]), "repeated_question_groups": len({row["question"] for row in retrieval_rows}), "candidate_pool_min": min(len(row["candidate_ids"]) for row in retrieval_rows), "candidate_pool_max": max(len(row["candidate_ids"]) for row in retrieval_rows)}
    manifest = {str(path.relative_to(ROOT)): digest(path) for path in source_paths()}
    write_immutable_json(OUT / "00_preflight/asset_manifest.json", manifest)
    write_immutable_json(OUT / "00_preflight/input_audit.json", audit)
    protocol = {"status": "FROZEN_OFFLINE_RRF_MAJORITY_PROTOCOL", "scope": "historically exposed internal Test200 per dataset; retrospective fixed-rule comparison", "datasets": {key: len(value) for key, value in members.items()}, "rrf": {"k": 60, "candidate_pool": "exact CAPE runtime candidate union", "sources": "three trajectory Top10 rankings reconstructed from rr_t1/rr_t2/rr_t3", "tie_break": "document_id lexicographic"}, "majority_vote": {"sources": "three frozen trajectory answers only", "minimum_votes": 2, "no_majority": "fallback Original", "majority_equals_original": "retain original string"}, "primary_families": {"retrieval": "CAPE h=0 - RRF, R@5/R@10, 3 datasets = 6 Holm tests", "answer": "Joint - Majority Vote, F1, 3 datasets = 3 Holm tests"}, "provider_calls_added": 0, "runtime_uses_gold": False, "script_sha256": digest(Path(__file__))}
    write_immutable_json(OUT / "01_protocol/protocol.json", protocol)
    status("PREPARE_COMPLETE", datasets={key: 200 for key in DATASETS})


def predict() -> None:
    if not (OUT / "01_protocol/protocol.json").exists():
        raise RuntimeError("run prepare first")
    for dataset in DATASETS:
        rrf_rows, vote_rows = [], []
        for row in read_jsonl(OUT / f"02_inputs/{dataset}_retrieval.jsonl"):
            ranking, scores = rrf_ranking(row["candidate_ids"], row["trajectory_rankings"])
            rrf_rows.append({"dataset": dataset, "id": row["id"], "question_index": row["question_index"], "rrf_ranking": ranking, "rrf_scores": scores, "candidate_pool_size": len(row["candidate_ids"]), "trajectory_union_size": len(set().union(*map(set, row["trajectory_rankings"]))), "zero_rrf_candidates": sum(score == 0.0 for score in scores.values())})
        for row in read_jsonl(OUT / f"02_inputs/{dataset}_answers.jsonl"):
            result = majority_vote(str(row["original_answer"]), [str(value) for value in row["trajectory_answers"]])
            vote_rows.append({"dataset": dataset, "id": row["id"], "question_index": row["question_index"], "original_answer": row["original_answer"], "trajectory_answers": row["trajectory_answers"], "majority_vote": result})
        if len(rrf_rows) != 200 or len(vote_rows) != 200:
            raise AssertionError(f"prediction count failure: {dataset}")
        write_immutable_jsonl(OUT / f"03_predictions/{dataset}_rrf.jsonl", rrf_rows)
        write_immutable_jsonl(OUT / f"03_predictions/{dataset}_majority.jsonl", vote_rows)
    status("PREDICT_COMPLETE", provider_calls_added=0)


def gold_keys(dataset: str, sample: dict[str, Any]) -> set[str]:
    # Match the frozen CAPE scorer: 2Wiki/MuSiQue identify a supporting
    # document by the SHA256 of its canonical title-plus-text form, not title.
    from scripts.sag2_cape_exact_document_adapter import normalize_chunk
    def key(title: str, text: str) -> str:
        return hashlib.sha256(f"{title}\n{normalize_chunk(title, text)}".encode("utf-8")).hexdigest()
    if dataset == "2wikimultihopqa":
        titles = {str(item[0]) for item in sample["supporting_facts"]}
        return {key(str(title), " ".join(sentences)) for title, sentences in sample["context"] if str(title) in titles}
    return {key(str(row["title"]), str(row.get("paragraph_text", ""))) for row in sample["paragraphs"] if row.get("is_supporting")}


def retrieval_score(ranking: list[str], gold: set[str], mapping: dict[str, str]) -> dict[str, float]:
    titles = [mapping[item] for item in ranking]
    return {**{f"r{k}": len(set(titles[:k]) & gold) / len(gold) for k in (1, 2, 5, 10)}, **{f"c{k}": float(gold <= set(titles[:k])) for k in (5, 10)}}


def paired(values: list[float], groups: list[str], key: str) -> dict[str, Any]:
    values_array = np.asarray(values, dtype=float)
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(values_array, groups):
        grouped[group].append(float(value))
    clusters = [np.asarray(items) for items in grouped.values()]
    sums, sizes = np.asarray([item.sum() for item in clusters]), np.asarray([len(item) for item in clusters])
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % (2**32)
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(clusters), size=(10000, len(clusters)))
    bootstrap = sums[choices].sum(axis=1) / sizes[choices].sum(axis=1)
    nonzero = sums[np.abs(sums) > EPS]
    observed = abs(float(values_array.mean()))
    if len(nonzero) <= 20:
        null = np.asarray([np.sum(np.asarray(signs) * nonzero) / len(values_array) for signs in product((-1.0, 1.0), repeat=len(nonzero))]) if len(nonzero) else np.asarray([0.0])
        pvalue, method, draws = float(np.mean(np.abs(null) >= observed - EPS)), "exact_sign_flip_over_nonzero_clusters", len(null)
    else:
        signs = rng.choice((-1.0, 1.0), size=(100000, len(nonzero)))
        null = (signs * nonzero).sum(axis=1) / len(values_array)
        pvalue, method, draws = float((np.count_nonzero(np.abs(null) >= observed - EPS) + 1) / 100001), "monte_carlo_sign_flip", 100000
    return {"mean_delta_pp": float(values_array.mean() * 100), "bootstrap_95_ci_pp": [float(np.percentile(bootstrap, 2.5) * 100), float(np.percentile(bootstrap, 97.5) * 100)], "paired_randomization_p_two_sided": pvalue, "method": method, "draws": draws, "bootstrap_draws": 10000, "seed": seed, "cluster_count": len(clusters), "duplicate_rows": len(values_array) - len(clusters), "wlt": {"wins": int((values_array > EPS).sum()), "losses": int((values_array < -EPS).sum()), "ties": int((np.abs(values_array) <= EPS).sum())}}


def holm(items: list[tuple[str, float]]) -> dict[str, float]:
    result: dict[str, float] = {}; running = 0.0
    for index, (key, value) in enumerate(sorted(items, key=lambda item: item[1])):
        running = max(running, min(1.0, value * (len(items) - index)))
        result[key] = running
    return result


def score() -> None:
    if not (OUT / "03_predictions/hotpotqa_rrf.jsonl").exists():
        raise RuntimeError("run predict first")
    labels = {dataset: read_json(ROOT / f"pipeline/evaluation/dataset/{dataset}.json") for dataset in DATASETS}
    latest = read_json(CAPE_ROOT / "05_metrics/retrieval_results.json")
    answer_existing = {str(row["id"]): row for row in read_jsonl(ANSWER_V5 / "003_test_v1/per_query_results.jsonl")}
    answer_gold = {dataset: {str(row["id"]): [str(value) for value in row["gold_answers"]] for row in read_json(ANSWER_ROOT / f"001_inputs_v1/{dataset}/sealed_labels.json")["records"]} for dataset in ("2wikimultihopqa", "musique")}
    hot_existing = {str(row["id"]): row for row in read_json(HOT / "017_frozen_test_score/test_report.json")["per_question_predictions"]}
    retrieval_result: dict[str, Any] = {"status": "COMPLETE", "classification": "historically exposed internal Test200 per dataset; fixed-rule offline control", "provider_calls_added": 0, "datasets": {}, "inference": {}, "primary_holm_family": "CAPE h=0 - RRF: 3 datasets x R@5/R@10 = 6"}
    answer_result: dict[str, Any] = {"status": "COMPLETE", "classification": "historically exposed internal Test200 per dataset; fixed-rule offline control", "provider_calls_added": 0, "datasets": {}, "inference": {}, "primary_holm_family": "Joint - Majority Vote: 3 datasets x F1 = 3"}
    retrieval_primary: list[tuple[str, float]] = []; answer_primary: list[tuple[str, float]] = []
    for dataset in DATASETS:
        inputs = {row["id"]: row for row in read_jsonl(OUT / f"02_inputs/{dataset}_retrieval.jsonl")}
        rrf = {row["id"]: row for row in read_jsonl(OUT / f"03_predictions/{dataset}_rrf.jsonl")}
        per_query = []
        for qid, row in inputs.items():
            index = int(row["question_index"]) - 1
            sample = labels[dataset][index]
            gold = {str(title) for title, _ in sample["supporting_facts"]} if dataset == "hotpotqa" else gold_keys(dataset, sample)
            original = retrieval_score(row["original_ranking"], gold, row["document_keys"])
            h0 = retrieval_score(row["h0_ranking"], gold, row["document_keys"])
            rrf_score = retrieval_score(rrf[qid]["rrf_ranking"], gold, row["document_keys"])
            per_query.append({"id": qid, "question_index": row["question_index"], "group": row["question"], "original": original, "rrf_k60": rrf_score, "cape_h0": h0})
        # Existing h0 score must reproduce exactly before new baseline is released.
        old_rows = {str(row["id"]): row for row in latest["datasets"][dataset]["per_question"]}
        for row in per_query:
            old = old_rows[row["id"]]
            if any(abs(row["original"][metric] - float(old["original"][metric])) > 1e-10 or abs(row["cape_h0"][metric] - float(old["h0"][metric])) > 1e-10 for metric in ("r1", "r2", "r5", "r10", "c5", "c10")):
                raise ValueError(f"retrieval reproduction failure: {dataset}:{row['id']}")
        write_immutable_jsonl(OUT / f"04_scores/{dataset}_retrieval.jsonl", per_query)
        summary = {arm: {metric: 100 * sum(row[arm][metric] for row in per_query) / len(per_query) for metric in ("r1", "r2", "r5", "r10", "c5", "c10")} for arm in ("original", "rrf_k60", "cape_h0")}
        summary["delta_pp"] = {"rrf_minus_original": {metric: summary["rrf_k60"][metric] - summary["original"][metric] for metric in summary["original"]}, "cape_minus_rrf": {metric: summary["cape_h0"][metric] - summary["rrf_k60"][metric] for metric in summary["original"]}}
        retrieval_result["datasets"][dataset] = {"questions": len(per_query), "summary": summary, "rrf_candidate_pool": {"mean": sum(rrf[row["id"]]["candidate_pool_size"] for row in per_query) / len(per_query), "mean_trajectory_union": sum(rrf[row["id"]]["trajectory_union_size"] for row in per_query) / len(per_query), "mean_zero_rrf_candidates": sum(rrf[row["id"]]["zero_rrf_candidates"] for row in per_query) / len(per_query)}}
        for metric in ("r5", "r10"):
            key = f"{dataset}_cape_h0_minus_rrf_{metric}"
            stats = paired([row["cape_h0"][metric] - row["rrf_k60"][metric] for row in per_query], [row["group"] for row in per_query], f"sag2-rrf-mv-v1|{dataset}|cape_h0_minus_rrf|{metric}")
            retrieval_result["inference"][key] = stats; retrieval_primary.append((key, stats["paired_randomization_p_two_sided"]))
        for metric in ("r1", "r2", "c5", "c10"):
            key = f"{dataset}_cape_h0_minus_rrf_{metric}_descriptive"
            retrieval_result["inference"][key] = paired([row["cape_h0"][metric] - row["rrf_k60"][metric] for row in per_query], [row["group"] for row in per_query], f"sag2-rrf-mv-v1|{dataset}|cape_h0_minus_rrf|{metric}")
        # Answer scoring and current-arm reproduction.
        answer_inputs = {row["id"]: row for row in read_jsonl(OUT / f"02_inputs/{dataset}_answers.jsonl")}
        vote = {row["id"]: row for row in read_jsonl(OUT / f"03_predictions/{dataset}_majority.jsonl")}
        answer_rows = []
        for qid, row in answer_inputs.items():
            if dataset == "hotpotqa":
                sample = labels[dataset][int(row["question_index"]) - 1]
                gold_text = str(sample["answer"])
                evaluator = lambda value: hotpot_metrics(value, gold_text)
                frozen = hot_existing[qid]
                arm_answers = {"original": frozen["predictions"]["original_sag"], "cta_v5": frozen["predictions"]["cta_v5"], "ebc_v4c": frozen["predictions"]["ebc_v4c"], "joint": frozen["predictions"]["joint_cta_ebc"]}
                frozen_metrics = {"original": frozen["metrics"]["original_sag"], "cta_v5": frozen["metrics"]["cta_v5"], "ebc_v4c": frozen["metrics"]["ebc_v4c"], "joint": frozen["metrics"]["joint_cta_ebc"]}
            else:
                evaluator = lambda value, qid=qid: regular_metrics(value, answer_gold[dataset][qid])
                frozen = answer_existing[qid]
                arm_answers = {arm: frozen["answers"][arm] for arm in ("original", "cta_v5", "ebc_v4c", "joint")}
                frozen_metrics = {arm: frozen["scores"][arm] for arm in arm_answers}
            existing_scores = {arm: evaluator(str(answer)) for arm, answer in arm_answers.items()}
            for arm in existing_scores:
                old_em = float(frozen_metrics[arm].get("em", frozen_metrics[arm].get("exact_match")))
                if abs(existing_scores[arm]["em"] - old_em) > 1e-10 or abs(existing_scores[arm]["f1"] - float(frozen_metrics[arm]["f1"])) > 1e-10:
                    raise ValueError(f"answer reproduction failure: {dataset}:{qid}:{arm}")
            mv_answer = str(vote[qid]["majority_vote"]["answer"])
            scores = {**existing_scores, "majority_vote_3": evaluator(mv_answer)}
            original_f1 = scores["original"]["f1"]
            actions = {}
            for arm, arm_score in scores.items():
                acted = normalize_vote(arm_answers.get(arm, mv_answer)) != normalize_vote(str(arm_answers["original"]))
                actions[arm] = {"action": acted, "improvement": arm_score["f1"] > original_f1 + EPS, "harm": arm_score["f1"] < original_f1 - EPS}
            answer_rows.append({"id": qid, "question_index": row["question_index"], "group": row["question"], "answers": {**arm_answers, "majority_vote_3": mv_answer}, "scores": scores, "actions": actions, "majority_reason": vote[qid]["majority_vote"]["reason"]})
        write_immutable_jsonl(OUT / f"04_scores/{dataset}_answers.jsonl", answer_rows)
        arms = ("original", "majority_vote_3", "cta_v5", "ebc_v4c", "joint")
        summary_answer: dict[str, Any] = {}
        for arm in arms:
            values = [row["scores"][arm] for row in answer_rows]
            action_rows = [row for row in answer_rows if row["actions"][arm]["action"]]
            harms = sum(row["actions"][arm]["harm"] for row in answer_rows)
            summary_answer[arm] = {"em": 100 * sum(item["em"] for item in values) / 200, "f1": 100 * sum(item["f1"] for item in values) / 200, "actions": len(action_rows), "improvements": sum(row["actions"][arm]["improvement"] for row in answer_rows), "harms": harms, "full_sample_harm_rate_pct": 100 * harms / 200, "action_harm_rate_pct": None if not action_rows else 100 * sum(row["actions"][arm]["harm"] for row in action_rows) / len(action_rows)}
        answer_result["datasets"][dataset] = {"questions": len(answer_rows), "summary": summary_answer, "majority_reasons": dict(Counter(row["majority_reason"] for row in answer_rows))}
        key = f"{dataset}_joint_minus_majority_f1"
        stats = paired([row["scores"]["joint"]["f1"] - row["scores"]["majority_vote_3"]["f1"] for row in answer_rows], [row["group"] for row in answer_rows], f"sag2-rrf-mv-v1|{dataset}|joint_minus_majority|f1")
        answer_result["inference"][key] = stats; answer_primary.append((key, stats["paired_randomization_p_two_sided"]))
        for arm in ("majority_vote_3", "cta_v5", "ebc_v4c"):
            key = f"{dataset}_{arm}_minus_original_f1_descriptive"
            answer_result["inference"][key] = paired([row["scores"][arm]["f1"] - row["scores"]["original"]["f1"] for row in answer_rows], [row["group"] for row in answer_rows], f"sag2-rrf-mv-v1|{dataset}|{arm}_minus_original|f1")
    for key, adjusted in holm(retrieval_primary).items(): retrieval_result["inference"][key]["holm_p_primary_six"] = adjusted
    for key, adjusted in holm(answer_primary).items(): answer_result["inference"][key]["holm_p_primary_three"] = adjusted
    write_immutable_json(OUT / "05_metrics/retrieval_results.json", retrieval_result)
    write_immutable_json(OUT / "05_metrics/answer_results.json", answer_result)
    status("SCORE_COMPLETE", provider_calls_added=0)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join("| " + " | ".join(row) + " |" for row in rows)


def render_reports() -> None:
    retrieval, answers = read_json(OUT / "05_metrics/retrieval_results.json"), read_json(OUT / "05_metrics/answer_results.json")
    rrows, arows = [], []
    for dataset in DATASETS:
        for arm, label in (("original", "Original"), ("rrf_k60", "RRF(k=60)"), ("cape_h0", "CAPE h=0")):
            values = retrieval["datasets"][dataset]["summary"][arm]
            rrows.append([dataset, label] + [f"{values[key]:.3f}" for key in ("r1", "r2", "r5", "r10", "c5", "c10")])
        for arm, label in (("original", "Original"), ("majority_vote_3", "Majority Vote"), ("cta_v5", "CTA-v5"), ("ebc_v4c", "EBC-v4c"), ("joint", "Joint")):
            values = answers["datasets"][dataset]["summary"][arm]
            harm = "—" if values["action_harm_rate_pct"] is None else f"{values['action_harm_rate_pct']:.2f}%"
            arows.append([dataset, label, f"{values['em']:.3f}", f"{values['f1']:.3f}", str(values["actions"]), str(values["improvements"]), str(values["harms"]), harm])
    retrieval_table = markdown_table(["数据集", "方法", "R@1", "R@2", "R@5", "R@10", "Complete@5", "Complete@10"], rrows)
    answer_table = markdown_table(["数据集", "方法", "EM", "F1", "动作数", "改善数", "误改数", "动作条件误改率"], arows)
    comparisons = []
    for key, value in retrieval["inference"].items():
        if "_r5" in key or "_r10" in key:
            comparisons.append(f"- {key}: Δ={value['mean_delta_pp']:+.3f} pp，95% CI [{value['bootstrap_95_ci_pp'][0]:+.3f}, {value['bootstrap_95_ci_pp'][1]:+.3f}]，原始p={value['paired_randomization_p_two_sided']:.6f}，Holm p={value.get('holm_p_primary_six', float('nan')):.6f}。")
    for key, value in answers["inference"].items():
        if "joint_minus_majority" in key:
            comparisons.append(f"- {key}: Δ={value['mean_delta_pp']:+.3f} pp，95% CI [{value['bootstrap_95_ci_pp'][0]:+.3f}, {value['bootstrap_95_ci_pp'][1]:+.3f}]，原始p={value['paired_randomization_p_two_sided']:.6f}，Holm p={value.get('holm_p_primary_three', float('nan')):.6f}。")
    report = "# RRF 与 Majority Vote 离线对照实验报告\n\n状态：完成。三数据集各200条，共600条；新增LLM/Reader/检索调用为0。评测集为历史暴露的内部留出，本轮是固定规则的追加对照。\n\n## 检索结果\n\n" + retrieval_table + "\n\n## 答案选择结果\n\n" + answer_table + "\n\n## 主比较的配对统计\n\n" + "\n".join(comparisons) + "\n\n## 解释边界\n\nRRF仅评价检索排序，未新增Reader调用，因此不报告RRF答案F1。Majority Vote仅聚合三条冻结轨迹答案；Joint可能使用额外已有候选，比较衡量的是完整答案选择策略。结果不用于声明全新盲测、端到端CAPE+Joint增益、13项特征必要性或harm模型的单独因果贡献。\n"
    paper = "# 可直接用于论文的新增对照表\n\n## 表A：同候选池下的RRF检索对照\n\n" + retrieval_table + "\n\n## 表B：三轨迹多数票答案选择对照\n\n" + answer_table + "\n"
    (OUT / "06_handoff").mkdir(parents=True, exist_ok=True)
    for path, content in ((OUT / "06_handoff/REPORT.md", report), (OUT / "06_handoff/paper_tables.md", paper)):
        payload = content.encode("utf-8")
        if path.exists() and path.read_bytes() != payload: raise RuntimeError(f"immutable report drift: {path}")
        if not path.exists(): path.write_bytes(payload)


def verify() -> None:
    if not (OUT / "05_metrics/answer_results.json").exists():
        raise RuntimeError("run score first")
    failures: list[str] = []
    frozen_manifest = read_json(OUT / "00_preflight/asset_manifest.json")
    current_manifest = {str(path.relative_to(ROOT)): digest(path) for path in source_paths()}
    input_hashes_immutable = frozen_manifest == current_manifest
    if not input_hashes_immutable:
        failures.append("source input hashes changed after prepare")
    for dataset in DATASETS:
        inputs = {row["id"]: row for row in read_jsonl(OUT / f"02_inputs/{dataset}_retrieval.jsonl")}
        rrf = {row["id"]: row for row in read_jsonl(OUT / f"03_predictions/{dataset}_rrf.jsonl")}
        answer_inputs = {row["id"]: row for row in read_jsonl(OUT / f"02_inputs/{dataset}_answers.jsonl")}
        votes = {row["id"]: row for row in read_jsonl(OUT / f"03_predictions/{dataset}_majority.jsonl")}
        if set(inputs) != set(rrf) or len(inputs) != 200: failures.append(f"{dataset}: RRF membership")
        if set(answer_inputs) != set(votes) or len(answer_inputs) != 200: failures.append(f"{dataset}: MV membership")
        for qid, row in inputs.items():
            prediction = rrf[qid]
            if len(prediction["rrf_ranking"]) != 10 or len(set(prediction["rrf_ranking"])) != 10 or not set(prediction["rrf_ranking"]) <= set(row["candidate_ids"]): failures.append(f"{dataset}:{qid}: RRF rank")
            if row["trajectory_rankings"][0] != row["original_ranking"]:
                failures.append(f"{dataset}:{qid}: Original trajectory")
            rerun_ranking, rerun_scores = rrf_ranking(row["candidate_ids"], row["trajectory_rankings"])
            if rerun_ranking != prediction["rrf_ranking"] or rerun_scores != prediction["rrf_scores"]:
                failures.append(f"{dataset}:{qid}: RRF determinism")
        for qid, row in answer_inputs.items():
            answer = str(votes[qid]["majority_vote"]["answer"])
            if answer not in [str(row["original_answer"])] + [str(value) for value in row["trajectory_answers"]]: failures.append(f"{dataset}:{qid}: MV output origin")
            if majority_vote(str(row["original_answer"]), [str(value) for value in row["trajectory_answers"]]) != votes[qid]["majority_vote"]:
                failures.append(f"{dataset}:{qid}: MV determinism")
    render_reports()
    result = {"status": "PASS" if not failures else "FAIL", "provider_calls_added": 0, "datasets": {dataset: 200 for dataset in DATASETS}, "checks": {"existing_retrieval_reproduced": not failures, "existing_answer_arms_reproduced": not failures, "rrf_and_vote_predictions": 600, "input_hashes_immutable": input_hashes_immutable, "predictions_deterministic": not failures}, "failures": failures}
    write_immutable_json(OUT / "06_handoff/verification.json", result)
    if failures: raise RuntimeError("verification failed: " + "; ".join(failures[:10]))
    status("COMPLETE", provider_calls_added=0)


def self_test() -> None:
    assert rrf_ranking(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], [["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]] * 3)[0][0] == "a"
    assert majority_vote("old", ["new", "New!", "old"])["answer"] == "new"
    assert majority_vote("old", ["a", "b", "c"])["answer"] == "old"
    assert paired([0.0], ["q"], "zero")["paired_randomization_p_two_sided"] == 1.0
    assert paired([1.0], ["q"], "one")["paired_randomization_p_two_sided"] == 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "predict", "score", "verify", "all"))
    args = parser.parse_args()
    self_test()
    if args.command in {"prepare", "all"}: prepare()
    if args.command in {"predict", "all"}: predict()
    if args.command in {"score", "all"}: score()
    if args.command in {"verify", "all"}: verify()
    print(json.dumps({"status": "OK", "command": args.command, "output": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

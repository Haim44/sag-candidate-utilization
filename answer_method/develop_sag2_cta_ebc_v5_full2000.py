"""Method routines extracted from scripts/develop_sag2_cta_ebc_v5_full2000.py."""

from __future__ import annotations

import re

import string

from collections import Counter

from typing import Any, Mapping, Sequence

import numpy as np

from sklearn.feature_extraction import DictVectorizer

from sklearn.linear_model import LogisticRegression

from answer_method.sag2_cta_ebc_v5_calibrator import candidate_feature_dict, choose_existing_candidate, normalize_answer

DATASETS = ("2wikimultihopqa", "musique")

EPS = 1e-12

def _metric_normalize(value: object) -> str:
    lowered = str(value).lower()
    no_punctuation = "".join(character for character in lowered if character not in string.punctuation)
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punctuation)
    return " ".join(no_articles.split())

class QAEvaluator:
    """Small dependency-free copy of the repository's frozen QA metric."""

    def evaluate_single_query(self, predicted: str, gold: Sequence[str]) -> dict[str, float]:
        predicted_tokens = _metric_normalize(predicted).split()
        best_em = 0.0
        best_f1 = 0.0
        for accepted in gold:
            accepted_tokens = _metric_normalize(accepted).split()
            best_em = max(best_em, float(predicted_tokens == accepted_tokens))
            if not predicted_tokens or not accepted_tokens:
                current_f1 = float(predicted_tokens == accepted_tokens)
            else:
                overlap = sum((Counter(predicted_tokens) & Counter(accepted_tokens)).values())
                if not overlap:
                    current_f1 = 0.0
                else:
                    precision = overlap / len(predicted_tokens)
                    recall = overlap / len(accepted_tokens)
                    current_f1 = 2.0 * precision * recall / (precision + recall)
            best_f1 = max(best_f1, current_f1)
        return {"exact_match": best_em, "f1": best_f1}

def _add_candidate(
    store: dict[str, dict[str, Any]],
    answer: object,
    source: str,
    *,
    evidence_views: int = 0,
    candidate_support: int = 0,
    original_support: int = 0,
) -> None:
    raw = str(answer).strip()
    key = normalize_answer(raw)
    if not key:
        return
    row = store.setdefault(
        key,
        {
            "answer": raw,
            "sources": set(),
            "candidate_evidence_views": 0,
            "candidate_support_passages": 0,
            "original_support_passages": 0,
        },
    )
    row["sources"].add(source)
    row["candidate_evidence_views"] = max(int(row["candidate_evidence_views"]), int(evidence_views))
    row["candidate_support_passages"] = max(int(row["candidate_support_passages"]), int(candidate_support))
    row["original_support_passages"] = max(int(row["original_support_passages"]), int(original_support))

def candidate_payloads(record: Mapping[str, Any], method: str) -> list[dict[str, Any]]:
    original = str(record["original_answer"])
    original_norm = normalize_answer(original)
    store: dict[str, dict[str, Any]] = {}
    if method == "cta_v5":
        for answer in record["trajectory_answers"]:
            _add_candidate(store, answer, "trajectory")
        _add_candidate(store, record["cta_v4_answer"], "cta")
    elif method == "ebc_v4c":
        # Recover the candidates suppressed by EBC-v2's all-or-nothing textual
        # contrast gate.  A one-view answer remains copy-locked to a frozen
        # reader output; its evidence-view identity is represented by the
        # corresponding frozen event-id view, without reading gold at runtime.
        trajectory_answers = [str(value) for value in record["trajectory_answers"]]
        trajectory_counts = Counter(normalize_answer(value) for value in trajectory_answers)
        for answer in trajectory_answers:
            if trajectory_counts[normalize_answer(answer)] == 1:
                _add_candidate(store, answer, "trajectory", evidence_views=1)
        v2 = record["ebc_v2_decision"]
        if bool(v2.get("accepted")):
            _add_candidate(store, v2.get("answer", original), "ebc")
        qualified = v2.get("qualified_candidates") or {}
        for entries in qualified.values():
            for entry in entries:
                _add_candidate(
                    store,
                    entry.get("answer", ""),
                    "ebc",
                    evidence_views=len(v2.get("supporting_trajectories") or []),
                    candidate_support=int(entry.get("candidate_support_passages", 0)),
                    original_support=int(entry.get("original_support_passages", 0)),
                )
        v3b = record["ebc_v3b_decision"]
        if bool(v3b.get("accepted")):
            diagnostics = v3b.get("diagnostics") or {}
            _add_candidate(
                store,
                v3b.get("answer", original),
                "ebc",
                evidence_views=int(diagnostics.get("candidate_evidence_views", 0)),
            )
    else:
        raise ValueError(method)
    store.pop(original_norm, None)
    output: list[dict[str, Any]] = []
    for key in sorted(store):
        row = store[key]
        features = candidate_feature_dict(
            method=method,
            question=str(record["question"]),
            declared_schema=str(record["schema"]),
            original_answer=original,
            candidate_answer=str(row["answer"]),
            trajectory_answers=[str(value) for value in record["trajectory_answers"]],
            trajectory_event_ids=record["trajectory_event_ids"],
            candidate_sources=row["sources"],
            cta_reason=str(record["cta_reason"]),
            ebc_v2_reason=str(record["ebc_v2_decision"].get("reason", "unknown")),
            ebc_v2_source=str(record["ebc_v2_decision"].get("source", "unknown")),
            ebc_v3b_reason=str(record["ebc_v3b_decision"].get("reason", "unknown")),
            candidate_evidence_views=int(row["candidate_evidence_views"]),
            candidate_support_passages=int(row["candidate_support_passages"]),
            original_support_passages=int(row["original_support_passages"]),
        )
        output.append({"answer": str(row["answer"]), "features": features})
    return output

def fit_binary_model(features: Sequence[Mapping[str, Any]], labels: Sequence[int], c_value: float) -> tuple[DictVectorizer, LogisticRegression]:
    if not features or len(features) != len(labels) or set(labels) != {0, 1}:
        raise ValueError("binary training data must contain both classes")
    # The candidate table is small, and dense output avoids scipy/sklearn
    # sparse-index ABI differences across the Windows runtime variants.
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    model = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=2000,
        random_state=20260905,
        solver="liblinear",
    ).fit(matrix, labels)
    return vectorizer, model

def freeze_binary_model(vectorizer: DictVectorizer, model: LogisticRegression) -> dict[str, Any]:
    names = list(vectorizer.get_feature_names_out())
    values = [float(value) for value in model.coef_[0].tolist()]
    return {
        "intercept": float(model.intercept_[0]),
        "coefficients": {name: value for name, value in zip(names, values) if abs(value) > 1e-15},
        "feature_count": len(names),
    }

def training_candidates(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    splits: Mapping[str, Mapping[str, Sequence[str]]],
    method: str,
    only_dataset: str | None = None,
) -> tuple[list[dict[str, Any]], list[int], list[int], dict[str, int]]:
    evaluator = QAEvaluator()
    features: list[dict[str, Any]] = []
    gains: list[int] = []
    harms: list[int] = []
    counts: Counter[str] = Counter()
    for dataset in DATASETS:
        if only_dataset is not None and dataset != only_dataset:
            continue
        train_ids = set(splits[dataset]["train"])
        for record in records[dataset]:
            if record["id"] not in train_ids:
                continue
            candidates = candidate_payloads(record, method)
            counts[f"{dataset}_questions_with_candidates"] += int(bool(candidates))
            for candidate in candidates:
                score = evaluator.evaluate_single_query(candidate["answer"], record["gold_answers"])
                delta = float(score["f1"]) - float(record["original_f1"])
                features.append(candidate["features"])
                gains.append(int(delta > EPS))
                harms.append(int(delta < -EPS))
                counts[f"{dataset}_candidate_rows"] += 1
                counts[f"{dataset}_gain_rows"] += int(delta > EPS)
                counts[f"{dataset}_harm_rows"] += int(delta < -EPS)
    return features, gains, harms, dict(sorted(counts.items()))

def paired_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    original_f1 = np.asarray([float(row["original_f1"]) for row in rows])
    current_f1 = np.asarray([float(row["f1"]) for row in rows])
    original_em = np.asarray([float(row["original_em"]) for row in rows])
    current_em = np.asarray([float(row["em"]) for row in rows])
    delta = current_f1 - original_f1
    return {
        "questions": len(rows),
        "em_pct": float(current_em.mean() * 100.0),
        "f1_pct": float(current_f1.mean() * 100.0),
        "delta_em_pp": float((current_em - original_em).mean() * 100.0),
        "delta_f1_pp": float(delta.mean() * 100.0),
        "wins": int(np.count_nonzero(delta > EPS)),
        "losses": int(np.count_nonzero(delta < -EPS)),
        "ties": int(np.count_nonzero(np.abs(delta) <= EPS)),
        "actions": int(sum(bool(row["action"]) for row in rows)),
    }

def evaluate_method(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    splits: Mapping[str, Mapping[str, Sequence[str]]],
    method: str,
    frozen_model: Mapping[str, Any],
    split: str,
    only_dataset: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    evaluator = QAEvaluator()
    summary: dict[str, Any] = {}
    decisions: dict[str, dict[str, Any]] = {}
    for dataset in DATASETS:
        if only_dataset is not None and dataset != only_dataset:
            continue
        dataset_model = frozen_model.get("models_by_dataset", {}).get(dataset, frozen_model)
        allowed = set(splits[dataset][split])
        scored: list[dict[str, Any]] = []
        for record in records[dataset]:
            if record["id"] not in allowed:
                continue
            decision = choose_existing_candidate(
                original_answer=str(record["original_answer"]),
                candidates=candidate_payloads(record, method),
                model=dataset_model,
            )
            result = evaluator.evaluate_single_query(str(decision["answer"]), record["gold_answers"])
            scored.append(
                {
                    "original_em": float(record["original_em"]),
                    "original_f1": float(record["original_f1"]),
                    "em": float(result["exact_match"]),
                    "f1": float(result["f1"]),
                    "action": bool(decision["accepted"]),
                }
            )
            decisions[str(record["id"])] = decision
        summary[dataset] = paired_metrics(scored)
    return summary, decisions

def config_rank(metrics: Mapping[str, Mapping[str, Any]]) -> tuple[float, ...]:
    deltas = [float(metrics[dataset]["delta_f1_pp"]) for dataset in DATASETS]
    wins = sum(int(metrics[dataset]["wins"]) for dataset in DATASETS)
    losses = sum(int(metrics[dataset]["losses"]) for dataset in DATASETS)
    actions = sum(int(metrics[dataset]["actions"]) for dataset in DATASETS)
    pass_cross_dataset = float(
        all(
            float(metrics[dataset]["delta_f1_pp"]) >= -EPS
            and int(metrics[dataset]["wins"]) >= int(metrics[dataset]["losses"])
            and int(metrics[dataset]["actions"]) >= 1
            for dataset in DATASETS
        )
    )
    return (
        pass_cross_dataset,
        min(deltas),
        sum(deltas),
        float(wins - losses),
        -float(losses),
        -float(actions),
    )

def select_method(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    splits: Mapping[str, Mapping[str, Sequence[str]]],
    method: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    features, gains, harms, train_counts = training_candidates(records, splits, method)
    candidates: list[dict[str, Any]] = []
    best: tuple[tuple[float, ...], dict[str, Any], dict[str, Any]] | None = None
    for c_value in (0.1, 1.0, 10.0):
        gain_vectorizer, gain_model = fit_binary_model(features, gains, c_value)
        harm_vectorizer, harm_model = fit_binary_model(features, harms, c_value)
        base_model = {
            "method": method,
            "trainer": {
                "type": "sklearn.linear_model.LogisticRegression",
                "C": c_value,
                "class_weight": "balanced",
                "solver": "liblinear",
                "max_iter": 2000,
                "random_state": 20260905,
            },
            "gain_model": freeze_binary_model(gain_vectorizer, gain_model),
            "harm_model": freeze_binary_model(harm_vectorizer, harm_model),
        }
        for gain_threshold in (0.50, 0.60, 0.70, 0.80, 0.90):
            for harm_threshold in (0.10, 0.20, 0.30, 0.40, 0.50):
                for utility_threshold in (0.00, 0.10, 0.20, 0.30, 0.40):
                    model = {
                        **base_model,
                        "gain_threshold": gain_threshold,
                        "harm_threshold": harm_threshold,
                        "utility_threshold": utility_threshold,
                    }
                    metrics, _ = evaluate_method(records, splits, method, model, "validation")
                    rank = config_rank(metrics)
                    row = {
                        "C": c_value,
                        "gain_threshold": gain_threshold,
                        "harm_threshold": harm_threshold,
                        "utility_threshold": utility_threshold,
                        "rank": list(rank),
                        "metrics": metrics,
                    }
                    candidates.append(row)
                    if best is None or rank > best[0]:
                        best = (rank, model, metrics)
    if best is None:
        raise AssertionError("configuration grid was empty")
    selected_model = {**best[1], "training_counts": train_counts}
    selected = {"rank": list(best[0]), "metrics": best[2]}
    return selected_model, selected, candidates

def select_method_by_dataset(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    splits: Mapping[str, Mapping[str, Sequence[str]]],
    method: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    models: dict[str, Any] = {}
    selected_metrics: dict[str, Any] = {}
    selected_ranks: dict[str, Any] = {}
    grid_rows: list[dict[str, Any]] = []
    training_count_map: dict[str, Any] = {}
    for dataset in DATASETS:
        features, gains, harms, train_counts = training_candidates(
            records, splits, method, only_dataset=dataset
        )
        training_count_map[dataset] = train_counts
        best: tuple[tuple[float, ...], dict[str, Any], dict[str, Any]] | None = None
        for c_value in (0.1, 1.0, 10.0):
            gain_vectorizer, gain_model = fit_binary_model(features, gains, c_value)
            harm_vectorizer, harm_model = fit_binary_model(features, harms, c_value)
            base_model = {
                "method": method,
                "dataset": dataset,
                "trainer": {
                    "type": "sklearn.linear_model.LogisticRegression",
                    "C": c_value,
                    "class_weight": "balanced",
                    "solver": "liblinear",
                    "max_iter": 2000,
                    "random_state": 20260905,
                },
                "gain_model": freeze_binary_model(gain_vectorizer, gain_model),
                "harm_model": freeze_binary_model(harm_vectorizer, harm_model),
            }
            for gain_threshold in (0.50, 0.60, 0.70, 0.80, 0.90):
                for harm_threshold in (0.10, 0.20, 0.30, 0.40, 0.50):
                    for utility_threshold in (0.00, 0.10, 0.20, 0.30, 0.40):
                        model = {
                            **base_model,
                            "gain_threshold": gain_threshold,
                            "harm_threshold": harm_threshold,
                            "utility_threshold": utility_threshold,
                        }
                        metrics, _ = evaluate_method(
                            records,
                            splits,
                            method,
                            model,
                            "validation",
                            only_dataset=dataset,
                        )
                        metric = metrics[dataset]
                        passed = float(
                            metric["delta_f1_pp"] >= -EPS
                            and metric["wins"] >= metric["losses"]
                            and metric["actions"] >= 1
                        )
                        rank = (
                            passed,
                            float(metric["delta_f1_pp"]),
                            float(metric["wins"] - metric["losses"]),
                            -float(metric["losses"]),
                            -float(metric["actions"]),
                        )
                        grid_rows.append(
                            {
                                "dataset": dataset,
                                "C": c_value,
                                "gain_threshold": gain_threshold,
                                "harm_threshold": harm_threshold,
                                "utility_threshold": utility_threshold,
                                "rank": list(rank),
                                "metrics": metric,
                            }
                        )
                        if best is None or rank > best[0]:
                            best = (rank, model, metric)
        if best is None:
            raise AssertionError(f"configuration grid was empty for {dataset}")
        models[dataset] = {**best[1], "training_counts": train_counts}
        selected_ranks[dataset] = list(best[0])
        selected_metrics[dataset] = best[2]
    return (
        {
            "method": method,
            "routing": "dataset_specific_frozen_calibration",
            "models_by_dataset": models,
            "training_counts": training_count_map,
        },
        {"rank_by_dataset": selected_ranks, "metrics": selected_metrics},
        grid_rows,
    )

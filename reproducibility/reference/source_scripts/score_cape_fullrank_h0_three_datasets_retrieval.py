#!/usr/bin/env python3
"""Offline retrieval score for the frozen CAPE h=0 rankings."""
from __future__ import annotations

import hashlib
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.develop_sag2_cape_v5_full2000 import gold_keys  # noqa: E402

OUT = ROOT / "output/audits/cape_fullrank_h0_three_datasets_v2_20260908"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
METRICS = ("r1", "r2", "r5", "r10", "c5", "c10")
EPS = 1e-12


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(row: dict[str, Any], ranking: list[str], gold: set[str], title_map: dict[str, str]) -> dict[str, float]:
    docs = [title_map[event_id] for event_id in ranking]
    return {**{f"r{k}": len(set(docs[:k]) & gold) / len(gold) for k in (1, 2, 5, 10)}, **{f"c{k}": float(gold <= set(docs[:k])) for k in (5, 10)}}


def paired(values: list[float], groups: list[str], key: str) -> dict[str, Any]:
    values_np = np.asarray(values, dtype=float)
    cluster_map: dict[str, list[float]] = {}
    for value, group in zip(values_np, groups):
        cluster_map.setdefault(group, []).append(float(value))
    clusters = [np.asarray(v) for v in cluster_map.values()]
    sums = np.asarray([v.sum() for v in clusters]); sizes = np.asarray([len(v) for v in clusters])
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % (2**32); rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(clusters), size=(10000, len(clusters)))
    bootstrap = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    nonzero = sums[np.abs(sums) > EPS]; observed = abs(float(values_np.mean()))
    if len(nonzero) <= 20:
        null = np.asarray([np.sum(np.asarray(signs) * nonzero) / len(values_np) for signs in product((-1., 1.), repeat=len(nonzero))]) if len(nonzero) else np.asarray([0.])
        p = float(np.mean(np.abs(null) >= observed - EPS)); method, draws = "exact_sign_flip_over_nonzero_clusters", len(null)
    else:
        signs = rng.choice((-1., 1.), size=(100000, len(nonzero))); null = (signs * nonzero).sum(axis=1) / len(values_np); p = float((np.count_nonzero(np.abs(null) >= observed - EPS) + 1) / 100001); method, draws = "monte_carlo_sign_flip", 100000
    return {"mean_delta_pp": float(values_np.mean() * 100), "bootstrap_95_ci_pp": [float(np.percentile(bootstrap, 2.5) * 100), float(np.percentile(bootstrap, 97.5) * 100)], "paired_randomization_p_two_sided": p, "method": method, "draws": draws, "bootstrap_draws": 10000, "cluster_count": len(clusters), "duplicate_rows": len(values_np) - len(clusters), "wlt": {"wins": int((values_np > EPS).sum()), "losses": int((values_np < -EPS).sum()), "ties": int((np.abs(values_np) <= EPS).sum())}, "seed": seed}


def holm(items: list[tuple[str, float]]) -> dict[str, float]:
    result, running = {}, 0.0
    for index, (key, p) in enumerate(sorted(items, key=lambda item: item[1])):
        running = max(running, min(1.0, p * (len(items) - index))); result[key] = running
    return result


def main() -> None:
    labels_2 = {d: load(ROOT / f"pipeline/evaluation/dataset/{d}.json") for d in ("2wikimultihopqa", "musique")}
    hot_labels = load(ROOT / "pipeline/evaluation/dataset/hotpotqa.json")
    all_results, inference, pvalues = {}, {}, []
    for dataset in DATASETS:
        rows = [json.loads(line) for line in (OUT / f"02_rankings/{dataset}.jsonl").read_text(encoding="utf8").splitlines() if line]
        snapshot = (ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907/003_graph_snapshot_v3/events.jsonl") if dataset == "hotpotqa" else (ROOT / f"output/audits/sag2_cape_cf_v1_20260903/010_graph_snapshot_v1/{dataset}/events.jsonl")
        title_map = {str(item["event_id"]): str(item["title"]) for item in (json.loads(line) for line in snapshot.read_text(encoding="utf8").splitlines() if line)}
        feature_maps = {}
        if dataset != "hotpotqa":
            feature_maps = {row["id"]: row["document_keys"] for row in (json.loads(line) for line in (ROOT / f"output/audits/sag2_cape_v5_full2000_20260905/001_label_free_features_v1/{dataset}.jsonl").read_text(encoding="utf8").splitlines() if line)}
        scored = []
        for row in rows:
            if dataset == "hotpotqa":
                sample = hot_labels[int(row["question_index"]) - 1]
                gold = {str(title) for title, _ in sample["supporting_facts"]}
            else:
                sample = labels_2[dataset][int(row["question_index"]) - 1]
                gold = gold_keys(dataset, sample)
            lookup = title_map if dataset == "hotpotqa" else feature_maps[row["id"]]
            original = score(row, row["original_ranking"], gold, lookup); h0 = score(row, row["h0_ranking"], gold, lookup)
            scored.append({"id": row["id"], "question_index": row["question_index"], "group": row["question"], "original": original, "h0": h0, "h0_action": row["h0_decision"]["action"]})
        summary = {arm: {metric: 100 * sum(x[arm][metric] for x in scored) / len(scored) for metric in METRICS} for arm in ("original", "h0")}
        summary["delta_pp"] = {metric: summary["h0"][metric] - summary["original"][metric] for metric in METRICS}
        summary["actions"] = sum(x["h0_action"] != "KEEP_ORIGINAL" for x in scored)
        summary["wlt"] = {metric: {"wins": sum(x["h0"][metric] > x["original"][metric] + EPS for x in scored), "losses": sum(x["h0"][metric] < x["original"][metric] - EPS for x in scored), "ties": sum(abs(x["h0"][metric] - x["original"][metric]) <= EPS for x in scored)} for metric in METRICS}
        all_results[dataset] = {"questions": len(scored), "summary": summary, "per_question": scored}
        for metric in ("r1", "r2", "r5", "r10"):
            stats = paired([x["h0"][metric] - x["original"][metric] for x in scored], [x["group"] for x in scored], f"cape-fullrank-h0|{dataset}|{metric}")
            inference[f"{dataset}_{metric}"] = stats; pvalues.append((f"{dataset}_{metric}", stats["paired_randomization_p_two_sided"]))
    holm_values = holm(pvalues)
    for key, value in holm_values.items(): inference[key]["holm_p_across_twelve_retrieval_tests"] = value
    result = {"status": "COMPLETE_CAPE_FULLRANK_H0_RETRIEVAL_ONLY_PROVIDER_BLOCKED", "classification": "historically exposed internal Test200 per dataset; not fresh Blind", "method": "fixed CAPE model and gates with protect_top_n=0", "datasets": all_results, "inference": inference, "holm_family": "3 datasets x R@1/R@2/R@5/R@10 = 12 retrieval tests", "reader_status": "BLOCKED_PROVIDER_ACCESS", "provider_calls_added_by_scoring": 0, "ranking_sha256": {dataset: sha(OUT / f"02_rankings/{dataset}.jsonl") for dataset in DATASETS}}
    target = OUT / "05_metrics/retrieval_results.json"; target.parent.mkdir(parents=True, exist_ok=True); target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"status": result["status"], "summary": {d: all_results[d]["summary"] for d in DATASETS}, "holm": holm_values}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

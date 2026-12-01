#!/usr/bin/env python3
"""Isolated CAPE full-list (h=0) three-dataset runner.

The ``rank`` command only materializes frozen, label-free rankings and Reader
inputs.  The ``reader`` command is deliberately separate so a provider outage
cannot corrupt ranking artifacts.  All files are written into a new experiment
root and existing files are treated as immutable.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sag2_cape_v5 import materialize_tail_reranking  # noqa: E402

OUT = ROOT / "output/audits/cape_fullrank_h0_three_datasets_v2_20260908"
SPLIT = ROOT / "output/audits/sag2_cta_ebc_v5_full2000_20260905_retry4/001_split_v1/split_manifest.json"
CAPE = ROOT / "output/audits/sag2_cape_v5_full2000_20260905"
HOT = ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path: Path, value: Any, *, immutable: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if load(path) != value:
            raise RuntimeError(f"immutable artifact drift: {path}")
        return sha(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    body = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with temp.open("wb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    return sha(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = jsonl(path)
        if old != rows:
            raise RuntimeError(f"immutable JSONL drift: {path}")
        return sha(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    return sha(path)


def snapshot_events(dataset: str) -> dict[str, dict[str, str]]:
    if dataset == "hotpotqa":
        path = HOT / "003_graph_snapshot_v3/events.jsonl"
    else:
        path = CAPE / f"../sag2_cape_cf_v1_20260903/010_graph_snapshot_v1/{dataset}/events.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    if dataset != "hotpotqa":
        from scripts.sag2_cape_exact_document_adapter import normalize_chunk
    return {
        str(row["event_id"]): {
            "event_id": str(row["event_id"]),
            "title": str(row["title"]),
            "text": normalize_chunk(str(row["title"]), str(row["text"])) if dataset != "hotpotqa" else str(row["text"]),
        }
        for row in jsonl(path)
    }


def context(events: dict[str, dict[str, str]], ranking: list[str]) -> list[dict[str, str]]:
    if len(ranking) < 5 or len(set(ranking)) != len(ranking):
        raise ValueError("ranking must contain at least five unique documents")
    missing = [event_id for event_id in ranking[:5] if event_id not in events]
    if missing:
        raise ValueError(f"snapshot missing documents: {missing[:3]}")
    return [events[event_id] for event_id in ranking[:5]]


def common_assets() -> dict[str, Any]:
    selector = load(CAPE / "002_development_v1/frozen_selector.json")
    manifest = load(CAPE / "002_development_v1/artifact_manifest.json")
    split = load(SPLIT)
    hot_development = load(HOT / "013_train599_validation200_development/development.json")
    hot_config = dict(hot_development["cape"]["selected"]["config"])
    hot_config["protect_top_n"] = 0
    assets: dict[str, Any] = {
        "split_manifest": sha(SPLIT),
        "runtime": sha(ROOT / "scripts/sag2_cape_v5.py"),
        "selector": sha(CAPE / "002_development_v1/frozen_selector.json"),
        "cape_manifest": sha(CAPE / "002_development_v1/artifact_manifest.json"),
        "hot_method_freeze": sha(HOT / "method_freeze.json"),
        "hot_development": sha(HOT / "013_train599_validation200_development/development.json"),
        "configs": {
            "2wikimultihopqa": {**selector["configs"]["2wikimultihopqa"], "protect_top_n": 0},
            "musique": {**selector["configs"]["musique"], "protect_top_n": 0},
            "hotpotqa": hot_config,
        },
        "model_hashes": {
            "2wikimultihopqa": sha(CAPE / "002_development_v1/2wikimultihopqa_model.joblib"),
            "musique": sha(CAPE / "002_development_v1/musique_model.joblib"),
            "hotpotqa": sha(HOT / "013_train599_validation200_development/cape_model.joblib"),
        },
        "feature_hashes": {},
        "members": {},
    }
    if selector["status"] != "FROZEN_CAPE_V5_TEST_AUTHORIZED":
        raise RuntimeError("2Wiki/MuSiQue selector is not test-authorized")
    if split["counts_per_dataset"] != {"train": 600, "validation": 200, "test": 200}:
        raise RuntimeError("unexpected FULL2000 split counts")
    for dataset in ("2wikimultihopqa", "musique"):
        feature_path = CAPE / f"001_label_free_features_v1/{dataset}.jsonl"
        rows = jsonl(feature_path)
        members = split["datasets"][dataset]["test"]
        if len(rows) != 1000 or len(members) != 200 or len(set(members)) != 200:
            raise RuntimeError(f"invalid {dataset} feature or Test membership")
        assets["feature_hashes"][dataset] = sha(feature_path)
        assets["members"][dataset] = {"all": len(rows), "test": len(members)}
        if manifest["artifacts"]["features"][dataset] != sha(feature_path):
            raise RuntimeError(f"feature manifest drift: {dataset}")
        if selector["models"][dataset] != sha(CAPE / f"002_development_v1/{dataset}_model.joblib"):
            raise RuntimeError(f"model manifest drift: {dataset}")
    hot_members = load(HOT / "001_split/test_membership.json")
    hot_rows = list((HOT / "006_answers/test/features").glob("*.json"))
    if len(hot_members) != 200 or len({row["sample_id"] for row in hot_members}) != 200 or len(hot_rows) != 200:
        raise RuntimeError("invalid HotpotQA Test membership or feature count")
    assets["feature_hashes"]["hotpotqa"] = {p.name: sha(p) for p in sorted(hot_rows)}
    assets["members"]["hotpotqa"] = {"train": 599, "validation": 200, "test": 200, "feature_files": 200}
    if hot_development["status"] != "TRAIN599_VALIDATION200_SELECTED_TEST_LOCKED":
        raise RuntimeError("HotpotQA development is not locked")
    return assets


def rank_2wiki_musique(dataset: str, assets: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    split = load(SPLIT)
    feature_path = CAPE / f"001_label_free_features_v1/{dataset}.jsonl"
    features = {str(row["id"]): row for row in jsonl(feature_path)}
    source = {str(row["id"]): row for row in load(CAPE.parent / "sag2_cta_ebcssr_v2_local_sag2_full2000_20260901/001_inputs_v1" / dataset / "runtime_inputs.json")["records"]}
    old = {str(row["id"]): row for row in jsonl(CAPE / "003_test_v1/per_query_results.jsonl") if row["dataset"] == dataset}
    events = snapshot_events(dataset)
    model = joblib.load(CAPE / f"002_development_v1/{dataset}_model.joblib")
    config = assets["configs"][dataset]
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for qid in split["datasets"][dataset]["test"]:
        try:
            feature = features[qid]
            decision = materialize_tail_reranking(original_top10=feature["original_top10"], runtime_candidates=feature["runtime_candidates"], model=model, **config)
            if len(decision["ranking"]) != 10 or len(set(decision["ranking"])) != 10:
                raise ValueError("h0 ranking uniqueness failure")
            if qid not in old or old[qid]["decision"]["ranking"] != materialize_tail_reranking(original_top10=feature["original_top10"], runtime_candidates=feature["runtime_candidates"], model=model, **{**config, "protect_top_n": 2})["ranking"]:
                raise ValueError("old h2 ranking reproduction failure")
            rows.append({"dataset": dataset, "id": qid, "question_index": int(source[qid]["question_index"]), "question": str(source[qid]["question"]), "original_answer": str(source[qid]["original_answer"]), "original_ranking": list(feature["original_top10"]), "old_cape_ranking": list(old[qid]["decision"]["ranking"]), "h0_ranking": list(decision["ranking"]), "h0_decision": decision, "candidate_ids": list(feature["runtime_candidates"][i]["document_id"] for i in range(len(feature["runtime_candidates"]))), "original_contexts": context(events, list(feature["original_top10"])), "h0_contexts": context(events, list(decision["ranking"])), "context_changed": list(feature["original_top10"][:5]) != list(decision["ranking"][:5]), "runtime_uses_gold": False})
        except Exception as error:
            failures.append({"dataset": dataset, "id": qid, "error": f"{type(error).__name__}: {error}"[:1000]})
    return rows, failures


def rank_hotpot(assets: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    members = load(HOT / "001_split/test_membership.json")
    features = {p.stem: load(p) for p in (HOT / "006_answers/test/features").glob("*.json")}
    old_inputs = {str(row["id"]): row for row in load(HOT / "016_cape_test_reader/inputs.json")["rows"]}
    old_answers = {p.stem: load(p) for p in (HOT / "006_answers/test/records").glob("*.json")}
    events = snapshot_events("hotpotqa")
    model = joblib.load(HOT / "013_train599_validation200_development/cape_model.joblib")
    h4_config = dict(load(HOT / "013_train599_validation200_development/development.json")["cape"]["selected"]["config"])
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for member in members:
        qid = str(member["sample_id"])
        try:
            feature = features[qid]
            h0 = materialize_tail_reranking(original_top10=feature["original_top10"], runtime_candidates=feature["runtime_candidates"], model=model, **assets["configs"]["hotpotqa"])
            h4 = materialize_tail_reranking(original_top10=feature["original_top10"], runtime_candidates=feature["runtime_candidates"], model=model, **h4_config)
            if old_inputs[qid]["cape_ranking"] != h4["ranking"]:
                raise ValueError("old h4 ranking reproduction failure")
            answer = old_answers[qid]["original_answer"]
            rows.append({"dataset": "hotpotqa", "id": qid, "question_index": int(member["canonical_question_index"]), "question": str(member["question"]), "original_answer": str(answer), "original_ranking": list(feature["original_top10"]), "old_cape_ranking": list(h4["ranking"]), "h0_ranking": list(h0["ranking"]), "h0_decision": h0, "original_contexts": context(events, list(feature["original_top10"])), "h0_contexts": context(events, list(h0["ranking"])), "context_changed": list(feature["original_top10"][:5]) != list(h0["ranking"][:5]), "runtime_uses_gold": False})
        except Exception as error:
            failures.append({"dataset": "hotpotqa", "id": qid, "error": f"{type(error).__name__}: {error}"[:1000]})
    return rows, failures


def rank() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assets = common_assets()
    write_jsonl(OUT / "02_rankings/2wikimultihopqa.jsonl", (rows := rank_2wiki_musique("2wikimultihopqa", assets))[0])
    failures = {"2wikimultihopqa": rows[1]}
    mu_rows, mu_failures = rank_2wiki_musique("musique", assets)
    write_jsonl(OUT / "02_rankings/musique.jsonl", mu_rows)
    failures["musique"] = mu_failures
    hot_rows, hot_failures = rank_hotpot(assets)
    write_jsonl(OUT / "02_rankings/hotpotqa.jsonl", hot_rows)
    failures["hotpotqa"] = hot_failures
    counts = {dataset: {"completed": len(jsonl(OUT / f"02_rankings/{dataset}.jsonl")), "failed": len(failures[dataset])} for dataset in DATASETS}
    write_jsonl(OUT / "02_rankings/failures.jsonl", [item for values in failures.values() for item in values])
    freeze = {"status": "FROZEN_CAPE_FULLRANK_H0_BEFORE_READER", "created_at": now(), "method": "CAPE full candidate union list ranking; protect_top_n=0 for all datasets", "scope": "historically exposed internal Test200 per dataset; not fresh Blind", "provider_calls_added": 0, "tokens_added": 0, "assets": assets, "counts": counts, "reader_protocol": {"model": "qwen3.6-flash", "temperature": 0.0, "top_p": 1.0, "thinking": False, "seed": 20260905, "max_tokens": 30000, "failure_policy": "single-record failure is logged and skipped; no fabricated answer"}, "primary_comparison_family": "3 datasets x (R@1,R@2,R@5,R@10,Reader F1) = 15; Holm correction", "historical_exposure": True}
    write_atomic(OUT / "method_freeze.json", freeze, immutable=True)
    write_atomic(OUT / "status.json", {"status": "RANKING_COMPLETE_READER_NOT_STARTED", "updated_at": now(), "counts": counts}, immutable=False)
    write_atomic(OUT / "00_preflight/asset_manifest.json", assets, immutable=True)
    print(json.dumps({"status": "RANKING_COMPLETE_READER_NOT_STARTED", "counts": counts, "output": str(OUT)}, ensure_ascii=False, indent=2))


def build_inputs() -> None:
    if not (OUT / "method_freeze.json").exists():
        raise RuntimeError("run rank first")
    for dataset in DATASETS:
        rows = jsonl(OUT / f"02_rankings/{dataset}.jsonl")
        payload = {"metadata": {"status": "FROZEN_CAPE_FULLRANK_H0_READER_INPUTS", "dataset": dataset, "questions": len(rows), "contains_supervision_fields": False, "model": "qwen3.6-flash", "seed": 20260905, "provider_calls": 0, "ranking_sha256": sha(OUT / f"02_rankings/{dataset}.jsonl")}, "records": [{"id": row["id"], "dataset": dataset, "stage_index": index, "question_index": row["question_index"], "question": row["question"], "original_answer": row["original_answer"], "original_contexts": row["original_contexts"], "h0_contexts": row["h0_contexts"], "original_event_ids": row["original_ranking"][:5], "h0_event_ids": row["h0_ranking"][:5], "context_changed": row["context_changed"], "runtime_uses_gold": False} for index, row in enumerate(rows, 1)]}
        write_atomic(OUT / f"03_reader_inputs/{dataset}.json", payload, immutable=True)
    write_atomic(OUT / "status.json", {"status": "READER_INPUTS_COMPLETE_READY_FOR_PROVIDER", "updated_at": now(), "datasets": DATASETS}, immutable=False)
    print(json.dumps({"status": "READER_INPUTS_COMPLETE_READY_FOR_PROVIDER", "output": str(OUT)}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("rank", "inputs"))
    args = parser.parse_args()
    if args.command == "rank":
        rank()
    else:
        build_inputs()


if __name__ == "__main__":
    main()

"""Verify complete score inventories, fold provenance, and ordered Reader caches."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

from stage3_cloud_contract import BGE_SHA, READER_SHA, SEEDS, fold_average, lines, load, reader_key, write_json
from stage3_reader import requests


def score_file(path, expected):
    rows = lines(path)
    scores = {(r["dataset"], r["question_id"], r["doc_id"]): r["score"] for r in rows}
    if len(rows) != len(scores) or scores.keys() != expected or not all(isfinite(v) for v in scores.values()):
        raise ValueError(f"Score keys or finite values differ from the frozen inventory in {path}")
    return scores


def audit_rerankers(inputs, cloud):
    split = load(inputs / "clean_split_manifest.json")["splits"]
    budget = load(inputs / "lora_config.json")
    backfill = load(cloud / "frozen_bge_backfill_completed.json")
    assert backfill["revision"] == BGE_SHA and backfill["max_length"] == 512 and backfill["precision"] == "float32"
    completed = load(cloud / "lora_completed.json")
    assert completed["main_runs"] == completed["oof_runs"] == 9 and completed["revision"] == BGE_SHA
    report = {}
    for dataset, member in split.items():
        source, result = inputs / dataset, cloud / dataset
        rows = {r["question_id"]: r for r in lines(source / "questions.jsonl")}

        def pairs(questions):
            return {(dataset, q, doc) for q in questions for doc in rows[q]["labels"]}

        train, val, test = (pairs(member[s]) for s in ("train", "validation", "test"))
        missing = {(r["dataset"], r["question_id"], r["doc_id"]) for r in lines(source / "missing_bge_pairs.jsonl")}
        assert missing <= train | val and len(missing) == backfill["counts"][dataset]
        score_file(result / "frozen_bge_backfill.jsonl", missing)
        sample = Counter(r["question_id"] for r in lines(source / "lora_train_pairs.jsonl"))
        assert sample.keys() <= set(member["train"])
        for seed in SEEDS:
            train_run = load(result / f"main_training_{seed}.json")
            assert train_run["config"] == budget["main"] and train_run["seed"] == seed
            assert 1 <= train_run["selected_epoch"] <= train_run["epochs_attempted"] <= budget["main"]["epochs"]
            assert train_run["fit_pairs"] == sum(sample.values()) and train_run["early_stopping_pairs"] == len(val)
            assert train_run["score_latency_ms_by_query"].keys() == set(member["test"])
            score_file(result / f"main_validation_{seed}.jsonl", val)
            score_file(result / f"main_test_{seed}.jsonl", test)
        exported, fold_val, fold_test = {}, [], []
        for i, fold in enumerate(load(source / "oof_folds.json")):
            training = load(result / f"fold_{i}.json")
            assert training["config"] == budget["oof"] and training["seed"] == SEEDS[0]
            assert training["membership"] == fold
            assert 1 <= training["selected_epoch"] <= training["epochs_attempted"] <= budget["oof"]["epochs"]
            assert training["fit_pairs"] == sum(sample[q] for q in fold["fit"])
            assert training["early_stopping_pairs"] == sum(sample[q] for q in fold["early"])
            fit_ids, early_ids, held_ids = (set(fold[k]) for k in ("fit", "early", "holdout"))
            assert fit_ids | early_ids | held_ids == set(member["train"])
            fit, early, held = ({rows[q]["group"] for q in ids} for ids in (fit_ids, early_ids, held_ids))
            assert not (fit & early or fit & held or early & held)
            assert len(early) == max(1, round(.15 * (len(early) + len(fit))))
            held_scores = score_file(result / f"oof_{i}_train_holdout.jsonl", pairs(held_ids))
            assert exported.keys().isdisjoint(held_scores)
            exported.update(held_scores)
            fold_val.append(score_file(result / f"oof_{i}_validation.jsonl", val))
            fold_test.append(score_file(result / f"oof_{i}_test.jsonl", test))
        assert score_file(result / "oof_train.jsonl", train) == exported
        assert score_file(result / "oof_validation_three_fold_mean.jsonl", val) == fold_average(fold_val)
        assert score_file(result / "oof_test_three_fold_mean.jsonl", test) == fold_average(fold_test)
        for arm, origin in (("lambdamart", "frozen_bge512"), ("fusion", "three_fold_oof_mean")):
            rule = load(result / f"{arm}_selection.json")
            assert rule["test_scoring_source"] == origin and len(rule["validation_grid"]) == 20
            assert rule["train_questions"] == len(member["train"]) and rule["validation_questions"] == 200
        report[dataset] = dict(backfill_pairs=len(missing), sampled_pairs_per_epoch=sum(sample.values()),
                               train_oof_scores=len(train), validation_three_fold_mean_scores=len(val),
                               test_three_fold_mean_scores=len(test), exact_fold_means=True)
    assert sum(d["backfill_pairs"] for d in report.values()) == 168263
    assert sum(d["sampled_pairs_per_epoch"] for d in report.values()) == 34758
    return report


def audit_reader(inputs, cloud):
    sag, test_others, skips = requests(inputs, cloud, smoke=False)
    by_request = {(r["dataset"], r["question_id"], r["arm"]): r for r in sag + test_others}
    actual = lines(cloud / "open_reader_caches.jsonl")
    if len(actual) != len(by_request) or len(actual) != 7197:
        raise ValueError("Reader output count differs from the frozen SAG and test inventories")
    generated = {}
    seen = set()
    for row in actual:
        identity = row["dataset"], row["question_id"], row["arm"]
        expected = by_request[identity]
        assert identity not in seen and all(row[k] == v for k, v in expected.items())
        seen.add(identity)
        digest = reader_key(expected)
        assert row["cache_key"] == digest
        pair = row["generated_text"], row["answer"]
        assert generated.setdefault(digest, pair) == pair
    check = lines(cloud / "open_reader_check100.jsonl")
    assert len({(r["dataset"], r["question_id"]) for r in check}) == len(check) == 100
    for row in check:
        anchor = by_request[(row["dataset"], row["question_id"], "sag")]
        assert anchor["split"] == "test" and row["original"]["cache_key"] == row["repeat"]["cache_key"] == reader_key(anchor)
        assert row["text_equal"] == (row["original"]["generated_text"] == row["repeat"]["generated_text"])
    meta = load(cloud / "open_reader_meta_and_check.json")
    protocol = load(inputs / "reader_protocol.json")
    assert meta["commit_sha"] == READER_SHA and meta["tokenizer_sha256"] == protocol["tokenizer_sha256"]
    assert meta["settings"]["temperature"] == 0 and meta["settings"]["top_p"] == 1
    assert meta["distinct_ordered_top5_generations"] == len(generated)
    assert meta["exact_text_consistency"] == sum(r["text_equal"] for r in check) / 100
    return dict(sag_questions=len(sag), reader_rows=len(actual), distinct_requests=len(generated),
                reused_rows=len(actual)-len(generated), consistency_records=len(check), excluded_records=skips,
                exact_text_consistency=meta["exact_text_consistency"])


def audit(inputs, cloud):
    return dict(rerankers=audit_rerankers(inputs, cloud), reader=audit_reader(inputs, cloud))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--cloud-return", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args.inputs, args.cloud_return))

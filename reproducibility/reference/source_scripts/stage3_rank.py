"""Fit and freeze Stage 3's two fourteen-feature arms before Reader inference."""
from argparse import ArgumentParser
from itertools import product
import math
from pathlib import Path
from statistics import mean
import time

import joblib
import numpy as np

from sag2_cape_v5 import FEATURE_NAMES, materialize_tail_reranking
from stage3_cloud_contract import SEEDS, lines, load, write_json, write_lines


METRICS = ("r1", "r2", "r5", "r10", "c5", "c10")


def score_lookup(*paths):
    result = {}
    for path in paths:
        for row in lines(path):
            index = row["question_id"], row["doc_id"]
            if index in result or not math.isfinite(row["score"]):
                raise ValueError(f"duplicate or nonfinite score at {path}: {index}")
            result[index] = row["score"]
    return result


def metrics(row, order):
    docs = [row["document_keys"][doc] for doc in order]
    gold = set(row["gold_document_keys"])
    return {**{f"r{k}": len(set(docs[:k]) & gold) / len(gold) for k in (1, 2, 5, 10)},
            **{f"c{k}": float(gold <= set(docs[:k])) for k in (5, 10)}}


def arrays(rows):
    return np.asarray([r["features"] for q in rows for r in q["candidates"]]), np.asarray(
        [q["labels"][r["document_id"]] for q in rows for r in q["candidates"]]), [len(q["candidates"]) for q in rows]


def with_score(rows, values):
    return [q | {"candidates": [r | {"features": r["features"] + [values[q["question_id"], r["document_id"]]]}
                                 for r in q["candidates"]]} for q in rows]


def ordered(row, values):
    pairs = zip((r["document_id"] for r in row["candidates"]), values, strict=True)
    return [doc for doc, _ in sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:10]]


def scored(rows, predict):
    return [ordered(row, predict([r["features"] for r in row["candidates"]])) for row in rows]


def means(rows):
    return {m: mean(r[m] for r in rows) for m in METRICS}


def fit_lambdamart(train, valid):
    from lightgbm import LGBMRanker

    x, y, groups = arrays(train)
    valid_x, _, valid_groups = arrays(valid)
    boundaries = np.cumsum([0] + valid_groups)
    attempts, best = [], None
    for leaves, child in product((7, 15, 31, 47, 63), (10, 20, 40, 80)):
        ranker = LGBMRanker(objective="lambdarank", boosting_type="gbdt", n_estimators=100, learning_rate=.08,
            reg_lambda=1., num_leaves=leaves, min_child_samples=child, lambdarank_truncation_level=13,
            n_jobs=4, random_state=SEEDS[0], deterministic=True, force_col_wise=True, verbosity=-1)
        ranker.fit(x, y, group=groups, feature_name=[*FEATURE_NAMES, "frozen_bge512"])
        values = ranker.booster_.predict(valid_x, num_threads=4)
        validation = means([metrics(row, ordered(row, values[a:b]))
                            for row, a, b in zip(valid, boundaries[:-1], boundaries[1:], strict=True)])
        selection_key = (validation["r5"], validation["c5"], validation["r10"], -leaves, -child)
        attempt = dict(num_leaves=leaves, min_child_samples=child, validation=validation, selector=list(selection_key))
        attempts.append(attempt)
        if best is None or selection_key > tuple(best[1]["selector"]):
            best = ranker, attempt
    return *best, attempts


def fusion_order(model, row, config):
    return materialize_tail_reranking(original_top10=row["original_top10"], runtime_candidates=row["candidates"],
                                      model=model, **config)["ranking"]


def select_fusion(model, valid):
    original = [metrics(row, row["original_top10"]) for row in valid]
    attempts = []
    for p, margin in product((0., .25, .50, .75), (-1., 0., .05, .10, .20)):
        config = dict(protect_top_n=0, minimum_promotion_probability=p, minimum_promotion_margin=margin)
        orders = [fusion_order(model, q, config) for q in valid]
        predicted = [metrics(q, order) for q, order in zip(valid, orders, strict=True)]
        delta = {m: [b[m] - a[m] for a, b in zip(original, predicted, strict=True)] for m in METRICS}
        effect = {m: mean(v) for m, v in delta.items()}
        actions = sum(q["original_top10"] != order for q, order in zip(valid, orders, strict=True))
        eps = 1e-12
        wins = {m: sum(v > eps for v in delta[m]) for m in ("r5", "r10")}
        losses = {m: sum(v < -eps for v in delta[m]) for m in ("r5", "r10")}
        admissible = (actions > 0 and all(effect[m] >= -eps for m in METRICS[:4])
                      and all(wins[m] >= losses[m] for m in wins))
        rank = (float(admissible), min(effect["r5"], effect["r10"]), effect["r5"] + effect["r10"],
                wins["r5"] - losses["r5"], wins["r10"] - losses["r10"], -sum(losses.values()), -actions)
        attempts.append(dict(config=config, selector=list(rank), validation=means(predicted), delta=effect))
    return max(attempts, key=lambda a: a["selector"]), attempts


def reader_row(dataset, q, arm, order, documents, protocol):
    passages = "".join(f"Wikipedia Title: {doc['title']}\n{doc.get('reader_text', doc['text'])}\n\n"
                       for doc_id in order[:5] for doc in (documents[doc_id],))
    prompt = f"{protocol['system']}\n\n{passages}Question: {q['question']}\nThought: "
    return dict(dataset=dataset, question_id=q["question_id"], split=q["split"], arm=arm,
                ordered_top10_ids=order, ordered_top5_ids=order[:5], prompt=prompt)


def evaluate_arm(dataset, arm, test, orders, documents, protocol, target):
    rows = [reader_row(dataset, q, arm, order, documents, protocol) for q, order in zip(test, orders, strict=True)]
    values = [metrics(q, order) for q, order in zip(test, orders, strict=True)]
    write_lines(target / f"reader_{arm}.jsonl", rows)
    write_json(target / f"retrieval_{arm}.json", dict(metrics=means(values), per_question=[
        dict(question_id=q["question_id"], group=q["group"], **metrics_row)
        for q, metrics_row in zip(test, values, strict=True)]))


def main(args):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    protocol = load(args.input / "reader_protocol.json")
    for dataset in load(args.input / "clean_split_manifest.json")["splits"]:
        source, target = args.input / dataset, args.output / dataset
        rows = lines(source / "questions.jsonl")
        train, valid, test = ([q for q in rows if q["split"] == s] for s in ("train", "validation", "test"))
        docs = load(source / "documents.json")
        started = time.perf_counter()
        if args.arm == "lambdamart":
            scores = score_lookup(source / "frozen_bge_available.jsonl", target / "frozen_bge_backfill.jsonl")
            fitted, selected, grid = fit_lambdamart(with_score(train, scores), with_score(valid, scores))
            fitted.booster_.save_model(str(target / "lambdamart_13_bge.txt"))
            orders = scored(with_score(test, scores), lambda x: fitted.booster_.predict(x, num_threads=1))
            fit_count = 20
        else:
            scores = score_lookup(*(target / f"oof_{name}.jsonl" for name in
                ("train", "validation_three_fold_mean", "test_three_fold_mean")))
            x, y, _ = arrays(with_score(train, scores))
            with threadpool_limits(limits=4):
                fitted = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=.08,
                    l2_regularization=1., class_weight="balanced", random_state=SEEDS[0]).fit(x, y)
                selected, grid = select_fusion(fitted, with_score(valid, scores))
                orders = [fusion_order(fitted, q, selected["config"]) for q in with_score(test, scores)]
            joblib.dump(fitted, target / "fusion_hgb.joblib", compress=3)
            fit_count = 1
            for seed in SEEDS:
                values = score_lookup(target / f"main_test_{seed}.jsonl")
                rankings = [ordered(q, [values[q["question_id"], r["document_id"]] for r in q["candidates"]]) for q in test]
                evaluate_arm(dataset, f"lora_{seed}", test, rankings, docs, protocol, target)
        assert len(grid) == 20
        write_json(target / f"{args.arm}_selection.json", dict(selected=selected, validation_grid=grid, fit_count=fit_count,
            elapsed_seconds=time.perf_counter()-started, train_questions=len(train), validation_questions=len(valid),
            test_scoring_source="three_fold_oof_mean" if args.arm == "fusion" else "frozen_bge512"))
        evaluate_arm(dataset, args.arm, test, orders, docs, protocol, target)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("arm", choices=("lambdamart", "fusion"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

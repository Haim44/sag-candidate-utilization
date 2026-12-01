"""Evaluate three Stage 2 rankers with the frozen Stage 3 BGE feature."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import time
import warnings

import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
STAGE2 = ARTIFACTS / "01_stage2_offline_cpu"
sys.path[:0] = [str(p) for p in (ARTIFACTS.parent, ARTIFACTS.parent / "scripts",
    ARTIFACTS / "phase0_replay_support", STAGE2 / "scripts", STAGE2 / "supplemental_reranking",
    STAGE2 / "supplemental_reranking_round2")]

from run_round2 import pair_data, score
from run_supplement import fit_network, grid_for, predict, training_pairs
from stage3_cloud_contract import BGE, BGE_SHA, lines, load, reader_key, write_json, write_lines
from stage3_rank import METRICS, arrays, means, metrics, ordered, reader_row, score_lookup, with_score
from stage3_ssot import family
from stage3_transfer import inventory, sha

ARMS = ("rank_svm_13", "ranknet_13", "random_forest_13")
REFERENCES = ("cape", "lambdamart")
CONTRASTS = tuple(product((f"{arm}_bge" for arm in ARMS), REFERENCES))
FAMILY = "stage3_supplement_supervised_bge_retrieval"
THREADS = 4


def verified_paths(root, manifest, filenames):
    records = load(manifest)["files"]
    for name in filenames:
        path = root / name
        expected = records[name]
        if path.stat().st_size != expected["size_bytes"] or sha(path) != expected["sha256"]:
            raise ValueError(f"Frozen asset changed: {path}")


def rankings(rows, groups, values):
    if len(values) != sum(groups) or not np.isfinite(values).all():
        raise ValueError("Invalid ranker scores")
    bounds = np.cumsum([0, *groups])
    return [ordered(q, values[lo:hi]) for q, lo, hi in zip(rows, bounds[:-1], bounds[1:], strict=True)]


def predict_scores(model, arm, x):
    return predict(model, arm, x) if arm == "ranknet_13" else score(model, arm, x)


def fit_arm(arm, settings, seed, train, valid, model_path):
    started = time.perf_counter()
    x, y, groups = arrays(train)
    vx, _, val_groups = arrays(valid)
    assert x.shape == (sum(groups), 14) and vx.shape == (sum(val_groups), 14)
    x, vx = x.astype(np.float32), vx.astype(np.float32)
    supervision = dict(candidate_rows=len(y), positive_rows=int(y.sum()), questions=len(train))
    if arm == "rank_svm_13":
        step = settings["C_grid"]
        grid = [dict(C=float(c)) for c in np.logspace(step["start_log10"], step["end_log10"], step["count"])]
        scaler = StandardScaler().fit(x)
        sx, sy, paired_questions, pairs = pair_data(scaler.transform(x), y, groups)
        supervision.update(paired_questions=paired_questions, positive_negative_pairs=pairs, signed_rows=2*pairs)
    elif arm == "ranknet_13":
        grid = grid_for(arm, settings)
        batches, paired_questions = training_pairs(y, groups, settings["question_batch_size"], seed)
        supervision.update(paired_questions=paired_questions, positive_negative_pairs=sum(len(b[1]) for b in batches))
    else:
        grid = [dict(max_depth=d, min_samples_leaf=l) for d, l in product(settings["max_depth"], settings["min_samples_leaf"])]
    assert len(grid) == 20
    attempts, best = [], None
    for config in grid:
        if arm == "rank_svm_13":
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                classifier = LinearSVC(loss="squared_hinge", penalty="l2", dual=False, fit_intercept=False,
                    max_iter=settings["max_iterations"], tol=settings["tolerance"], random_state=seed, **config).fit(sx, sy)
            model = {"classifier": classifier, "scaler": scaler}
        elif arm == "ranknet_13":
            model = fit_network(x, batches, config, settings, seed)
        else:
            model = RandomForestClassifier(n_estimators=settings["n_estimators"], n_jobs=THREADS,
                bootstrap=settings["bootstrap"], max_features=settings["max_features"], random_state=seed, **config).fit(x, y)
            model.n_jobs = 1
        orders = rankings(valid, val_groups, predict_scores(model, arm, vx))
        result = means([metrics(q, order) for q, order in zip(valid, orders, strict=True)])
        attempt = dict(config=config, validation=result)
        attempts.append(attempt)
        key = (result["r5"], result["c5"], result["r10"])
        if best is None or key > best[0]:
            best = key, model, attempt
    model, selected = best[1:]
    if arm == "ranknet_13":
        torch.jit.trace(model, torch.from_numpy(vx[:5])).save(str(model_path))
        restored = torch.jit.load(str(model_path), map_location="cpu").eval()
    else:
        joblib.dump(model, model_path, compress=3)
        restored = joblib.load(model_path)
    np.testing.assert_allclose(predict_scores(restored, arm, vx), predict_scores(model, arm, vx), rtol=1e-7, atol=1e-7)
    return dict(selected=selected, attempts=attempts, supervision=supervision, model_sha256=sha(model_path),
                elapsed_seconds=time.perf_counter()-started)


def main(migration, cloud, output):
    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    models.mkdir()
    inputs = migration / "inputs"
    split = load(inputs / "clean_split_manifest.json")["splits"]
    frozen_input_manifest = migration / "CLOUD_INPUT_SHA256.json"
    cloud_manifest = cloud / "CLOUD_RETURN_SHA256.json"
    verified_paths(migration, frozen_input_manifest, ["inputs/clean_split_manifest.json", "inputs/reader_protocol.json",
        *(f"inputs/{d}/{f}" for d in split for f in ("questions.jsonl", "frozen_bge_available.jsonl", "reader_known_inputs.jsonl", "documents.json"))])
    verified_paths(cloud, cloud_manifest, ["open_reader_caches.jsonl", "open_reader_meta_and_check.json",
        *(f"{d}/{f}" for d in split for f in ("frozen_bge_backfill.jsonl", "retrieval_lambdamart.json"))])
    p1 = STAGE2 / "supplemental_reranking/protocol.json"
    p2 = STAGE2 / "supplemental_reranking_round2/protocol_round2.json"
    base, more = load(p1), load(p2)
    seed = base["training_seed"]
    assert seed == more["training_seed"]
    configs = dict(rank_svm_13=more["rank_svm_13"], ranknet_13=base["arms"]["ranknet_13"],
                   random_forest_13=more["random_forest_13"])
    protocol = dict(status="exploratory_revision_supplement", gpu_used=False, provider_model_api_calls=0,
        training_seed=seed, training_configs=configs, validation_selector=["r5", "c5", "r10", "first_grid_entry_on_tie"],
        frozen_bge=dict(model=BGE, revision=BGE_SHA, max_length=512, candidate_features=14),
        test_family=dict(name=FAMILY, contrasts=CONTRASTS, metrics=METRICS, holm_tests=len(CONTRASTS)*len(METRICS)*len(split)),
        hashes={p.name: sha(p) for p in (p1, p2, Path(__file__), frozen_input_manifest, cloud_manifest)},
        reader_scope="exact-cache coverage audit only; no new generation or partial-set comparison",
        runtime=dict(sklearn=sklearn.__version__, numpy=np.__version__, torch=str(torch.__version__), thread_limit=THREADS))
    write_json(output / "protocol.json", protocol)

    full = {}
    count_by_dataset = {}
    for dataset, memberships in split.items():
        q = lines(inputs / dataset / "questions.jsonl")
        qids = {row["question_id"]: row["split"] for row in q}
        assert len(qids) == len(q) and qids == {qid: s for s, ids in memberships.items() for qid in ids}
        values = score_lookup(inputs / dataset / "frozen_bge_available.jsonl", cloud / dataset / "frozen_bge_backfill.jsonl")
        keys = [(row["question_id"], cand["document_id"]) for row in q for cand in row["candidates"]]
        assert len(keys) == len(set(keys)) and set(keys) == values.keys()
        assert all(len(c["features"]) == 13 for row in q for c in row["candidates"])
        full[dataset] = with_score(q, values)
        count_by_dataset[dataset] = dict(Counter(qids[qid] for qid, _ in keys))
        print(dataset, "verified frozen score counts", count_by_dataset[dataset], flush=True)

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    selection = {}
    with threadpool_limits(limits=THREADS):
        for dataset, rows in full.items():
            train, valid = ([q for q in rows if q["split"] == s] for s in ("train", "validation"))
            selection[dataset] = {}
            for arm, settings in configs.items():
                suffix = "pt" if arm == "ranknet_13" else "joblib"
                model_path = models / f"{dataset}_{arm}_bge.{suffix}"
                result = fit_arm(arm, settings, seed, train, valid, model_path)
                selection[dataset][arm] = result | {"model": model_path.relative_to(output).as_posix()}
                print(dataset, arm, "validation R@5", result["selected"]["validation"]["r5"], flush=True)
                write_json(output / "validation_selection.json", dict(complete=False, datasets=selection))
    write_json(output / "validation_selection.json", dict(complete=True, datasets=selection))

    reader_settings = load(inputs / "reader_protocol.json")
    assert reader_settings == load(cloud / "open_reader_meta_and_check.json")["settings"]
    cache = {r["cache_key"] for r in lines(cloud / "open_reader_caches.jsonl")}
    assert len(cache) == load(cloud / "open_reader_meta_and_check.json")["distinct_ordered_top5_generations"]
    groups, by_question, summaries, cache_counts, uncached = {}, {}, {}, {}, {}
    for dataset, rows in full.items():
        test = [q for q in rows if q["split"] == "test"]
        groups[dataset] = {q["question_id"]: q["group"] for q in test}
        assert len(test) == 200 and len(set(groups[dataset].values())) == (199 if dataset == "musique" else 200)
        cape = {r["question_id"]: r["ordered_top10_ids"] for r in lines(inputs / dataset / "reader_known_inputs.jsonl") if r["arm"] == "cape"}
        lam = {r["question_id"]: {m: r[m] for m in METRICS}
               for r in load(cloud / dataset / "retrieval_lambdamart.json")["per_question"]}
        assert cape.keys() == lam.keys() == groups[dataset].keys()
        records = {q["question_id"]: dict(cape=metrics(q, cape[q["question_id"]]), lambdamart=lam[q["question_id"]]) for q in test}
        by_question[dataset] = records
        docs = load(inputs / dataset / "documents.json")
        x, _, lengths = arrays(test)
        x = x.astype(np.float32)
        cache_counts[dataset] = {}
        per_question = []
        for arm in ARMS:
            arm_name = f"{arm}_bge"
            frozen = selection[dataset][arm]
            model_path = output / frozen["model"]
            assert sha(model_path) == frozen["model_sha256"]
            model = torch.jit.load(str(model_path), map_location="cpu").eval() if arm == "ranknet_13" else joblib.load(model_path)
            orders = rankings(test, lengths, predict_scores(model, arm, x))
            hits = 0
            for q, order in zip(test, orders, strict=True):
                qid = q["question_id"]
                records[qid][arm_name] = metrics(q, order)
                request = reader_row(dataset, q, arm_name, order, docs, reader_settings)
                key = reader_key(request)
                cached = key in cache
                hits += cached
                if not cached:
                    uncached.setdefault(key, request | {"cache_key": key})
                per_question.append(dict(question_id=qid, question_group=q["group"], arm=arm_name,
                    ordered_top10_ids=order, metrics=records[qid][arm_name], reader_cache_key=key, reader_cache_hit=cached))
            cache_counts[dataset][arm_name] = dict(hits=hits, requested=len(test))
        write_lines(output / f"{dataset}_per_question.jsonl", per_question)
        summaries[dataset] = {a: means([row[a] for row in records.values()]) for a in (*REFERENCES, *(f"{a}_bge" for a in ARMS))}
        print(dataset, "test R@5", {a: round(r["r5"]*100, 3) for a, r in summaries[dataset].items()}, flush=True)

    tests = family(FAMILY, by_question, groups, CONTRASTS, METRICS)
    assert len(tests) == protocol["test_family"]["holm_tests"]
    write_lines(output / "mistral_uncached_distinct_requests.jsonl", uncached.values())
    write_json(output / "results.json", dict(status="retrieval_complete", frozen_score_counts=count_by_dataset,
        metrics=summaries, paired_tests=tests, reader=dict(status="cache_audit_complete_no_new_generation",
        counts=cache_counts, uncached_distinct_requests=len(uncached))))
    write_json(output / "MANIFEST_SHA256.json", {"files": inventory(output, (p for p in output.rglob("*") if p.is_file()))})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("migration", "cloud", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(**vars(parser.parse_args()))

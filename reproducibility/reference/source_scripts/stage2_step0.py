"""Freeze the approved Stage 2 split and run the leakage sensitivity replay."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "2")
OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT.parent / "phase0_replay_support"))

import joblib
import pyarrow.parquet as pq

from run_phase0 import load_data, sha
from scripts import develop_sag2_cta_ebc_v5_full2000 as answer_dev
from scripts.ablate_sag2_cape_feature_groups_20260917 import select as select_cape
from scripts.develop_sag2_cape_v5_full2000 import fit_model, metric_for_ranking
from scripts.run_sag2_joint_risk_ablation import summarize as summarize_answer
from scripts.sag2_cape_v5 import materialize_tail_reranking
from scripts.sag2_cta_ebc_v5_calibrator import choose_existing_candidate, normalize_answer
from scripts.score_sag2_cta_ebc_v5_full2000_test import joint_answer


def json_write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def freeze():
    phase0 = OUT.parent / "00_phase0_audit"
    decision_path = OUT / "stage2_author_decisions.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assert decision["status"] == "approved_stage2_start" and decision["lora"]["status"] == "approved_by_author"
    approved = {(r["dataset"], r["train_question_id"], r["paired_question_id"])
                for r in decision["leakage"]["author_confirmed_pairs"]}
    removed = set(decision["leakage"]["selected_remove_from_musique_train"])
    assert removed == {a for dataset, a, _ in approved if dataset == "musique"}
    review = decision["leakage"]["additional_case_needs_author_decision"]
    retained = (review["dataset"], review["train_question_id"], review["paired_question_id"])
    with (phase0 / "leakage_near_dup_review.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        key = (row["dataset"], row["left_id"], row["right_id"])
        if key in approved:
            assert row["left_split"] == "train"
            row["author_decision"] = "true_paraphrase_remove_train"
            seen.add(key)
        elif key == retained:
            row["author_decision"] = review["decision"]
        else:
            row["author_decision"] = "retained_under_author_approved_cleanup_scope"
    assert seen == approved and len(rows) == 57
    tmp = OUT / "leakage_near_dup_review.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT / "leakage_near_dup_review.csv")
    master = phase0 / "master_question_index.parquet"
    index = pq.read_table(master).to_pylist()
    old = {}
    for row in index:
        old.setdefault(row["dataset"], {}).setdefault(row["split"], []).append(row["question_id"])
    clean = deepcopy(old)
    assert removed <= set(old["musique"]["train"])
    clean["musique"]["train"] = [q for q in old["musique"]["train"] if q not in removed]
    for name,splits in clean.items():
        assert splits["validation"] == old[name]["validation"] and splits["test"] == old[name]["test"]
    missing = sum(r["candidate_count"] - r["bge_cached_pairs"] for r in index
                  if r["split"] in ("train","validation") and r["question_id"] not in removed)
    assert missing == 168263 and len(clean["musique"]["train"]) == 598
    groups = {r["question"].strip() for r in index if r["dataset"]=="musique" and r["split"]=="test"}
    assert len(groups) == 199
    manifest = dict(splits=clean, counts={d:{s:len(ids) for s,ids in ds.items()} for d,ds in clean.items()},
                    removed_training_ids=sorted(removed), musique_test_clusters=len(groups),
                    stage3_missing_frozen_bge_candidate_pairs=missing, phase0_master_sha256=sha(master),
                    author_decisions_sha256=sha(decision_path))
    json_write(OUT/"clean_split_manifest.json",manifest)
    print("Split frozen:",manifest["counts"],"Stage 3 BGE pairs:",missing,flush=True)
    return manifest


def compare_retrieval(data, clean):
    d = data["musique"]
    train, val, test = (set(clean["musique"][s]) for s in ("train","validation","test"))
    features = list(d["features"].values())
    model = fit_model(features, train, {qid:d["gold"][qid] for qid in train})
    result, grid = select_cape(features, val, {qid:d["gold"][qid] for qid in val}, model)
    models = OUT/"local_replay"
    models.mkdir(exist_ok=True)
    joblib.dump(model, models/"musique_cape_clean.joblib", compress=3)
    json_write(models/"musique_cape_clean_validation_grid.json", grid)
    # Model and thresholds are now saved. Test support is used only for scoring.
    rows = []
    for qid in clean["musique"]["test"]:
        assert qid in test
        row = d["features"][qid]
        before = d["ranking"][qid]["h0_ranking"]
        after = materialize_tail_reranking(original_top10=row["original_top10"],
            runtime_candidates=row["runtime_candidates"], model=model, **result["config"])["ranking"]
        rows.append(dict(question_id=qid,before_top5=before[:5],after_top5=after[:5],
                         ordered_top5_changed=before[:5]!=after[:5],
                         before=metric_for_ranking(row,before,d["gold"][qid]),
                         after=metric_for_ranking(row,after,d["gold"][qid])))
    def means(which):
        return {key:100*mean(r[which][key] for r in rows) for key in rows[0][which]}
    before,after = means("before"),means("after")
    changed = [r["question_id"] for r in rows if r["ordered_top5_changed"]]
    json_write(models/"leakage_retrieval_per_question.json",rows)
    return dict(before_pct=before,after_pct=after,delta_pp={k:after[k]-before[k] for k in before},
                selected_validation_config=result,ordered_top5_changed_count=len(changed),
                ordered_top5_changed_ids=changed,musique_630=next(r for r in rows if r["question_id"]=="musique:630"))


def compare_answer(data, clean):
    records, frozen_splits, source_hashes = answer_dev.load_records()
    selected_splits = {dataset:clean[dataset] for dataset in answer_dev.DATASETS}
    for dataset in answer_dev.DATASETS:
        assert frozen_splits[dataset] == data[dataset]["splits"]
    cta, cta_selection, cta_grid = answer_dev.select_method(records, selected_splits, "cta_v5")
    with patch.object(answer_dev,"DATASETS",("musique",)):
        ebc_bundle, ebc_selection, ebc_grid = answer_dev.select_method_by_dataset(records, selected_splits, "ebc_v4c")
    ebc = ebc_bundle["models_by_dataset"]["musique"]
    out = OUT/"local_replay"
    json_write(out/"clean_answer_models.json",dict(cta=cta,musique_ebc=ebc,source_hashes=source_hashes))
    json_write(out/"clean_answer_validation_grid.json",dict(cta=cta_grid,ebc=ebc_grid))
    result = {}
    for dataset in answer_dev.DATASETS:
        d = data[dataset]
        before,after = [],[]
        for qid in clean[dataset]["test"]:
            packet = d["e2e"][qid]["answer_layer_a0"]
            current = packet["record"]["original_answer"]
            base = d["score"](current,qid)
            c = choose_existing_candidate(original_answer=current,candidates=packet["cta_candidates"],model=cta)
            b = choose_existing_candidate(original_answer=current,candidates=packet["ebc_candidates"],
                                          model=ebc if dataset=="musique" else d["models"]["ebc"])
            answer, reason = joint_answer(current,c,b)
            for arm, value, why in ((before,packet["answer"],packet["joint_reason"]),(after,answer,reason)):
                metrics = d["score"](value,qid)
                arm.append(dict(question_id=qid,metric=metrics,current_metric=base,delta_f1=metrics["f1"]-base["f1"],
                                action=normalize_answer(value)!=normalize_answer(current),joint_reason=why))
        historic, fresh = summarize_answer(before), summarize_answer(after)
        assert historic["actions"] == {"2wikimultihopqa":5,"musique":19}[dataset]
        result[dataset] = dict(original=historic,clean=fresh,
            paired_delta_f1_pp=100*mean(y["metric"]["f1"]-x["metric"]["f1"] for x,y in zip(before,after,strict=True)))
        json_write(out/f"leakage_answer_per_question_{dataset}.json",dict(original=before,clean=after))
    return dict(results=result,validation_selection=dict(pooled_cta=cta_selection,musique_ebc=ebc_selection),
                train_validation_anchor="historical frozen train/val SAG Qwen answer records",
                test_anchor="frozen submitted main a0 and unchanged pre-gate candidates")


if __name__ == "__main__":
    manifest = freeze()
    if "--freeze-only" not in sys.argv:
        data = load_data()
        for dataset,splits in manifest["splits"].items():
            for split in ("validation","test"):
                assert splits[split] == data[dataset]["splits"][split]
        retrieval = compare_retrieval(data,manifest["splits"])
        print("MuSiQue CAPE clean:",retrieval["delta_pp"],flush=True)
        answers = compare_answer(data,manifest["splits"])
        payload = dict(status="complete",removed_training_ids=manifest["removed_training_ids"],
                       provider_calls=0,cape=retrieval,answer=answers)
        json_write(OUT/"leakage_retrain_impact.json",payload)
        print("Step 0 complete.",flush=True)

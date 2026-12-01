"""Shared Stage 3 split, fold-score, and ordered prompt cache validation."""
import hashlib
import json
from pathlib import Path
import random
import sys
from collections import Counter,defaultdict

BGE="BAAI/bge-reranker-v2-m3"
BGE_SHA="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
READER="mistralai/Mistral-7B-Instruct-v0.3"
READER_SHA="c170c708c41dac9275d15a8fff4eca08d52bab71"
SEEDS=(20260905,20260906,20260907)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_lines(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)


def split_oof(ids,groups,seed):
    clusters=defaultdict(list)
    for q in ids:
        clusters[groups[q]].append(q)
    ordered=sorted(clusters)
    random.Random(seed).shuffle(ordered)
    if len(ordered)<3:
        raise ValueError("three OOF folds need at least three distinct question groups")
    folds=[]
    for holdout in (ordered[i::3] for i in range(3)):
        held=set(holdout)
        rest=[g for g in ordered if g not in held]
        early_count=max(1,round(.15*len(rest)))
        fold={key:[q for group in group_list for q in clusters[group]]
              for key,group_list in (("fit",rest[early_count:]),("early",rest[:early_count]),("holdout",holdout))}
        assert len(set(fold["fit"]+fold["early"]+fold["holdout"]))==len(ids)
        folds.append(fold)
    assert Counter(q for f in folds for q in f["holdout"])==Counter(ids)
    return folds


def fold_average(results):
    if len(results)!=3 or not results[0].keys()==results[1].keys()==results[2].keys():
        raise ValueError("the three test fold score inventories must match")
    return {key:sum(scores[key] for scores in results)/3 for key in results[0]}


def reader_key(row):
    ids=row["ordered_top5_ids"]
    if len(ids)!=5 or len(set(ids))!=5:
        raise ValueError("Reader input must contain five distinct ordered documents")
    assert row["prompt"] and row["arm"]
    encoded=json.dumps([READER_SHA,row["dataset"],row["question_id"],ids,row["prompt"]],
                       ensure_ascii=False,separators=(",",":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def group_reader_inputs(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[reader_key(row)].append(row)
    return groups


def mock(directory):
    clean=load(directory/"clean_split_manifest.json")
    sampler=load(directory/"lora_sampling_preflight.json")
    smoke=sampler["five_sample_replay"]
    assert len(smoke)==5
    memberships={}
    for dataset,splits in clean["splits"].items():
        assert all(q not in splits["validation"]+splits["test"] for q in splits["train"])
        groups={q:q for q in splits["train"]}
        folds=split_oof(splits["train"],groups,SEEDS[0])
        memberships[dataset]=[{k:len(v) for k,v in fold.items()} for fold in folds]
    mock_scores=[{(r["dataset"],r["question_id"],"doc_a"):float(fold) for r in smoke} for fold in range(3)]
    assert set(fold_average(mock_scores).values())=={1.0}
    prompts=[dict(dataset=r["dataset"],question_id=r["question_id"],ordered_top5_ids=list("abcde"),
                  arm="sag",prompt=f'Answer the question {r["question_id"]}') for r in smoke]
    cache=group_reader_inputs(prompts+[{**r,"arm":"lambdamart"} for r in prompts])
    assert len(cache)==5 and all(len(rows)==2 for rows in cache.values())
    assert reader_key(prompts[0])!=reader_key({**prompts[0],"ordered_top5_ids":list("acbde")})
    train_pairs=sum(d["positive_pairs"]+d["hard_negative_pairs"]+d["random_negative_pairs"]
                    for d in sampler["datasets"].values())
    backfill=clean["stage3_missing_frozen_bge_candidate_pairs"]
    passes=train_pairs*(6+3*(2/3)*.85)
    write_json(directory/"stage3_dry_run.json",dict(
        status="pass_five_question_mock",models_loaded=False,gpu_used=False,samples=len(smoke),
        mock_same_top5_cache_hits=5,fold_membership_examples=memberships,reader_revision=READER_SHA,
        main_runs=9,oof_runs=9,train_pairs_per_epoch=train_pairs,backfill_pairs=backfill,lora_total_pair_passes=passes,
        expected_hours_scenarios=[backfill/350/3600+passes/120/3600+1.1,backfill/140/3600+passes/50/3600+2.6],
        timing_assumption="Two main epochs and one OOF epoch in this sizing scenario. The interval is based on assumed GPU throughput, not measured GPU execution.",
        production_groups="The real job uses normalized question-text groups; mock uses distinct question IDs to verify screening and separation."))
    print("Five-question Stage 3 mock passed")


if __name__=="__main__":
    mock(Path(sys.argv[1]))

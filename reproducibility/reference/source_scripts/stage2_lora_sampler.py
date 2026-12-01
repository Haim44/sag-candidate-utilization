"""Materialize the approved fixed-seed LoRA candidate sampler for the clean split."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage2_step0 import json_write
from run_phase0 import chain, load_data


def sample_row(feature, support_keys, seed):
    ids = [row["document_id"] for row in feature["runtime_candidates"]]
    keys = feature["document_keys"]
    positives = [doc for doc in ids if keys[doc] in support_keys]
    positive_ids = set(positives)
    hard = [doc for doc in feature["original_top10"] if doc not in positive_ids][:len(positives)]
    hard_ids = set(hard)
    remaining = sorted(set(ids) - positive_ids - hard_ids)
    row_seed = int.from_bytes(hashlib.sha256(f'{seed}\0{feature["id"]}'.encode()).digest()[:8], "big")
    random_ids = random.Random(row_seed).sample(remaining, min(7*len(positives),len(remaining)))
    assert len(set(positives+hard+random_ids)) == len(positives+hard+random_ids)
    assert set(positives+hard+random_ids) <= set(ids)
    assert len(hard)<=len(positives) and len(random_ids)<=7*len(positives)
    return dict(question_id=feature["id"],seed=seed,row_seed=row_seed,positive_ids=positives,
                hard_negative_ids=hard,random_negative_ids=random_ids,target_hard=len(positives),
                target_random=7*len(positives))


def main():
    decision = chain.load(OUT/"stage2_author_decisions.json")
    assert decision["lora"]["status"]=="approved_by_author"
    split = chain.load(OUT/"clean_split_manifest.json")["splits"]
    data = load_data()
    seed = 20260905
    scope = OUT/"local_replay"
    scope.mkdir(exist_ok=True)
    summary = {}
    smoke = []
    for dataset,d in data.items():
        picked = [sample_row(d["features"][q],d["gold"][q],seed)
                  for q in split[dataset]["train"] if q in d["features"]]
        assert not {r["question_id"] for r in picked} & set(split[dataset]["validation"]+split[dataset]["test"])
        eligible = [r for r in picked if r["positive_ids"]]
        counters = Counter(
            question_membership=len(split[dataset]["train"]),runtime_candidates_available=len(picked),
            zero_positive_questions=len(picked)-len(eligible),questions_with_pairs=len(eligible),
            positive_pairs=sum(len(r["positive_ids"]) for r in eligible),
            hard_negative_pairs=sum(len(r["hard_negative_ids"]) for r in eligible),
            random_negative_pairs=sum(len(r["random_negative_ids"]) for r in eligible),
            hard_shortfall_questions=sum(len(r["hard_negative_ids"])<r["target_hard"] for r in eligible),
            random_shortfall_questions=sum(len(r["random_negative_ids"])<r["target_random"] for r in eligible),
        )
        summary[dataset] = dict(counters)
        chain.dump_lines(scope/f"lora_sample_plan_{dataset}.jsonl",picked)
        for row in eligible[:2 if dataset!="hotpotqa" else 1]:
            qid = row["question_id"]
            assert sample_row(d["features"][qid],d["gold"][qid],seed)==row
            smoke.append(dict(dataset=dataset, question_id=qid,positive_n=len(row["positive_ids"]),
                              hard_n=len(row["hard_negative_ids"]),random_n=len(row["random_negative_ids"])))
    assert len(smoke)==5
    json_write(OUT/"lora_sampling_preflight.json",
               dict(status="candidate_sampler_only",seed=seed,provider_calls=0,model_inference_calls=0,
                    scope="Clean Train membership only. Fixed sampling seed from the historical split date.",
                    datasets=summary,five_sample_replay=smoke))
    print("LoRA sampling verified:",summary,flush=True)


if __name__ == "__main__":
    main()

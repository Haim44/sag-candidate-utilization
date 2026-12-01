"""Stage 2 Exp C. Replay Eq. (3) and a validation-frozen Top-5 boundary."""
from itertools import product
from statistics import mean
import warnings

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

from stage2_step0 import OUT,ROOT,json_write,load_data
from run_phase0 import CFG,chain
from scripts.develop_sag2_cape_v5_full2000 import metric_for_ranking
from scripts.run_cape_fullrank_h0_three_datasets import snapshot_events

GRID = list(product((0.0,.25,.5,.75),(-1.0,0.0,.05,.10,.20)))
ARMS = ("sag","no_fallback","original_max","top5_boundary")


def scores_for(d,ids,model):
    rows = [d["features"][qid] for qid in ids]
    lengths = np.cumsum([0]+[len(r["runtime_candidates"]) for r in rows])
    vectors = [c["features"] for r in rows for c in r["runtime_candidates"]]
    probabilities = model.predict_proba(vectors)[:,1]
    return {r["id"]:{c["document_id"]:float(p) for c,p in zip(r["runtime_candidates"],probabilities[start:end],strict=True)}
            for r,start,end in zip(rows,lengths[:-1],lengths[1:],strict=True)}


def replay(old,new,scores):
    p = [x for i,x in enumerate(new) if x not in old[:i+1]]
    b = [x for x in old if x not in new]
    p5 = [x for x in new[:5] if x not in old[:5]]
    b5 = [x for x in old[:5] if x not in new[:5]]
    ps,bs,p5s,b5s = [max((scores[x] for x in group),default=0.0) for group in (p,b,p5,b5)]
    return dict(original_top10=old,proposed_top10=new,P=p,B=b,s_P=ps,s_B=bs,margin=ps-bs,
                P5=p5,B5=b5,s_P5=p5s,s_B5=b5s,margin5=p5s-b5s,
                top5_membership_changed=bool(p5),ordered_top5_changed=old[:5]!=new[:5])


def candidates(d,ids,model):
    pool_scores = scores_for(d,ids,model)
    return {qid:replay(d["features"][qid]["original_top10"],
                       sorted(pool_scores[qid],key=lambda k:(-pool_scores[qid][k],k))[:10],pool_scores[qid])
            for qid in ids}


def eval_rule(old,new,changed,p,m,tau_p,tau_m):
    return new if changed and p>=tau_p and m>=tau_m else old


def auxiliary_reader_cache(dataset):
    root=ROOT/"output/audits/sag2_strengthening_a1_a4_20260917/A2_CAPE_ABLATION"
    contexts=snapshot_events(dataset)
    plans={(r["id"],r["arm"],r["fingerprint"]):r for r in chain.lines(root/f"reader_plan/{dataset}.jsonl")}
    cache={}
    for row in chain.lines(root/f"reader_run/{dataset}/predictions.jsonl"):
        if row.get("provider_failure") or row.get("error"):
            continue
        plan=plans[(row["id"],row["arm"],row["fingerprint"])]
        ordering=tuple(plan["ordered_event_ids"])
        if len(ordering)!=5 or ordering!=tuple(c["event_id"] for c in plan["contexts"]):
            continue
        if any(c["title"]!=contexts[c["event_id"]]["title"] or c["text"]!=contexts[c["event_id"]]["text"]
               for c in plan["contexts"]):
            continue
        cache.setdefault((row["id"],ordering),set()).add(row["answer"])
    return cache


def history_tuple(d,qid,row,auxiliary):
    cached = {}
    for ordering, answer in (("original_ranking","original"),("h0_ranking","h0")):
        ids = tuple(d["ranking"][qid][ordering][:5])
        text = d["reader"][qid]["answers"][answer]
        cached.setdefault(ids,[]).append(text)
    ids = tuple(row[:5])
    matches=set(cached[ids]) if ids in cached else auxiliary.get((qid,ids),set())
    if len(matches)!=1:
        return None
    return d["score"](next(iter(matches)),qid)["f1"]


def minimum_examples(observed):
    examples = []
    for name,check,new in (
        ("rank_six_to_one_without_top10_displacement",
         lambda r:not r["B"] and r["proposed_top10"][0]==r["original_top10"][5],
         ["d6","d1","d2","d3","d4","d5","d7","d8","d9","d10"]),
        ("new_tenth_document_same_ordered_top5",
         lambda r:r["ordered_top5_changed"] is False and len(r["B"])==1 and
         (entry:=r["proposed_top10"][-1]) not in r["original_top10"],
         ["d1","d2","d3","d4","d5","d6","d7","d8","d9","d11"]),
    ):
        match = next(((dataset,qid,row,config) for dataset,qid,row,config in observed if check(row)),None)
        if match:
            dataset,qid,row,config = match
            example = dict(example=name,source="frozen proposal",dataset=dataset,question_id=qid,**row)
            thresholds = config
        else:
            scores = {key:round(.95-.07*i,2) for i,key in enumerate(new)}
            scores.update({key:.20 for key in ("d10","d11") if key not in scores})
            example = dict(example=name,source="synthetic mathematical construction",dataset=None,question_id=None,
                           **replay([f"d{i}" for i in range(1,11)],new,scores))
            thresholds = dict(minimum_promotion_probability=.25,minimum_promotion_margin=.20)
        example["thresholds"]=thresholds
        example["original_max_accepts"]=bool(example["s_P"]>=thresholds["minimum_promotion_probability"]
                                             and example["margin"]>=thresholds["minimum_promotion_margin"])
        example["reader_input_change_if_accepted"]=example["ordered_top5_changed"]
        examples.append(example)
    return examples


def main():
    data = load_data()
    configs = chain.load(CFG)["assets"]["configs"]
    all_stats, selections, test_results = {},{},{}
    observed, evidence = [],[]
    for dataset,d in data.items():
        auxiliary=auxiliary_reader_cache(dataset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",InconsistentVersionWarning)
            model = joblib.load(d["model_path"])
        val = candidates(d,d["splits"]["validation"],model)
        validation_grid=[]
        for tau_p,tau_m in GRID:
            chosen = {qid:eval_rule(r["original_top10"],r["proposed_top10"],r["top5_membership_changed"],
                                 r["s_P5"],r["margin5"],tau_p,tau_m) for qid,r in val.items()}
            metrics = [metric_for_ranking(d["features"][q],ranking,d["gold"][q]) for q,ranking in chosen.items()]
            acts = sum(val[q]["original_top10"]!=ranking for q,ranking in chosen.items())
            validation_grid.append(dict(tau_p=tau_p,tau_m=tau_m,
                                        r5=mean(m["r5"] for m in metrics),c5=mean(m["c5"] for m in metrics),actions=acts))
        selected = max(validation_grid,key=lambda r:(r["r5"],r["c5"],-r["actions"],r["tau_m"],r["tau_p"]))
        selections[dataset]=dict(config=selected,grid=validation_grid,selection="max R@5, then Complete@5, then fewer changes")
        json_write(OUT/"local_replay/exp_c_validation_frozen.json",selections)
        rows = candidates(d,d["splits"]["test"],model)
        config = configs[dataset]
        threshold_p,threshold_m = config["minimum_promotion_probability"],config["minimum_promotion_margin"]
        counts = dict(top10_membership_changed=0,top5_membership_changed=0,ordered_top5_changed=0,
                      pure_reorder_B_empty=0,original_fallback_rejected=0)
        per_arm = {a:[] for a in ARMS}
        for qid,r in rows.items():
            old,new=r["original_top10"],r["proposed_top10"]
            accepted=eval_rule(old,new,new!=old,r["s_P"],r["margin"],threshold_p,threshold_m)
            assert accepted==d["ranking"][qid]["h0_ranking"]
            top5=eval_rule(old,new,r["top5_membership_changed"],r["s_P5"],r["margin5"],selected["tau_p"],selected["tau_m"])
            counts["top10_membership_changed"]+=bool(r["B"])
            counts["top5_membership_changed"]+=r["top5_membership_changed"]
            counts["ordered_top5_changed"]+=r["ordered_top5_changed"]
            counts["pure_reorder_B_empty"]+=not r["B"] and old!=new
            counts["original_fallback_rejected"]+=accepted==old and new!=old
            for arm,ranking in zip(ARMS,(old,new,accepted,top5),strict=True):
                scored=metric_for_ranking(d["features"][qid],ranking,d["gold"][qid])
                per_arm[arm].append(dict(question_id=qid,accepted=ranking!=old,
                                         r5=scored["r5"],c5=scored["c5"],reader_f1=history_tuple(d,qid,ranking,auxiliary)))
            observed.append((dataset,qid,r,config))
        all_stats[dataset]=dict(counts=counts,fractions={k:v/len(rows) for k,v in counts.items()},n=len(rows))
        test_results[dataset]={}
        for arm,each in per_arm.items():
            paired = [(r["reader_f1"],base["reader_f1"]) for r,base in zip(each,per_arm["sag"],strict=True)
                      if r["reader_f1"] is not None and base["reader_f1"] is not None]
            test_results[dataset][arm]=dict(n=len(each),acceptance_rate=mean(r["accepted"] for r in each),
                r5=mean(r["r5"] for r in each),c5=mean(r["c5"] for r in each),reader_cached_n=len(paired),
                reader_f1_on_cache_hits=mean(a for a,b in paired) if paired else None,
                reader_f1_delta_on_paired_cache_hits=mean(a-b for a,b in paired) if paired else None)
        evidence.append(dict(dataset=dataset,proposals=rows,arms=per_arm))
        print("Completed Exp C dataset",dataset,counts,flush=True)
    assert [v["counts"]["pure_reorder_B_empty"] for v in all_stats.values()]==[0,1,78]
    assert [v["counts"]["original_fallback_rejected"] for v in all_stats.values()]==[0,36,134]
    json_write(OUT/"exp_c_fallback_ablation.json",dict(provider_calls=0,minimal_examples=minimum_examples(observed),
               rank_only_stats=all_stats,four_rules_val_selected=selections,four_rules_test_metrics=test_results,
               cache_policy="Prefer submitted Reader cache. Supplemental A2 cache requires matching plan and prediction fingerprints and identical ordered document IDs, titles and text. Ambiguous or missing answer caches stay unscored.",
               top5_policy="Compare the strongest entrant and displaced document at the Top-5 boundary. With identical membership, retain baseline."))
    json_write(OUT/"local_replay/exp_c_per_question.json",evidence)


if __name__=="__main__":
    main()

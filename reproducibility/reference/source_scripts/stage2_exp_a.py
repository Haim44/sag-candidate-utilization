"""Stage 2 Exp A. Same-supervision CPU reranking and timing."""
from itertools import product
from pathlib import Path
from statistics import mean
import sys
import time

import joblib
import numpy as np

from stage2_step0 import OUT,ROOT,json_write,load_data
from run_phase0 import chain
from scripts.ablate_sag2_cape_feature_groups_20260917 import fit,select
from scripts.develop_sag2_cape_v5_full2000 import metric_for_ranking
from scripts.sag2_cape_v5 import FEATURE_NAMES,materialize_tail_reranking

sys.path.insert(0,str(OUT/"local_replay/dependencies/runtime"))
from lightgbm import LGBMRanker

GRID=list(product((7,15,31,47,63),(10,20,40,80)))
TIMING_TRACE=ROOT/"output/audits/sag2_ccr_scope_e2e_20260825"
ARMS=("sag_original","lambdamart_13","cape","cape_without_trajectory")
_THREADS=4


def arrays(d,split):
    rows=[d["features"][q] for q in d["features"] if q in split]
    candidates=[r["runtime_candidates"] for r in rows]
    x=np.array([v["features"] for each in candidates for v in each])
    y=[int(r["document_keys"][v["document_id"]] in d["gold"][r["id"]]) for r in rows for v in r["runtime_candidates"]]
    return x,np.array(y),[len(v) for v in candidates]


def lambdamart_order(model,row):
    scores=model.booster_.predict([r["features"] for r in row["runtime_candidates"]],num_threads=1)
    return sorted(zip([r["document_id"] for r in row["runtime_candidates"]],scores,strict=True),
                  key=lambda item:(-item[1],item[0]))[:10]


def choose_lambdamart(d,ids):
    x,y,groups=arrays(d,set(ids["train"]))
    val=[d["features"][q] for q in ids["validation"]]
    validation_x,_,validation_group=arrays(d,set(ids["validation"]))
    validation_rows=[r for r in d["features"].values() if r["id"] in set(ids["validation"])]
    assert set(q["id"] for q in validation_rows)=={q["id"] for q in val}
    offsets=np.cumsum([0]+validation_group)
    attempts, best=[],None
    for leaves,min_child in GRID:
        ranker=LGBMRanker(objective="lambdarank",boosting_type="gbdt",n_estimators=100,
                          learning_rate=.08,reg_lambda=1.0,num_leaves=leaves,min_child_samples=min_child,
                          lambdarank_truncation_level=13,n_jobs=_THREADS,random_state=20260905,
                          deterministic=True,force_col_wise=True,verbosity=-1)
        ranker.fit(x,y,group=groups,feature_name=list(FEATURE_NAMES))
        pred=ranker.booster_.predict(validation_x,num_threads=_THREADS)
        result=[]
        for row,a,b in zip(validation_rows,offsets[:-1],offsets[1:],strict=True):
            key=[c["document_id"] for c in row["runtime_candidates"]]
            rank=[k for k,_ in sorted(zip(key,pred[a:b],strict=True),key=lambda i:(-i[1],i[0]))[:10]]
            result.append(metric_for_ranking(row,rank,d["gold"][row["id"]]))
        v=dict(num_leaves=leaves,min_child_samples=min_child,
               r5=mean(x["r5"] for x in result),c5=mean(x["c5"] for x in result),r10=mean(x["r10"] for x in result))
        attempts.append(v)
        score=(v["r5"],v["c5"],v["r10"],-leaves,-min_child)
        if best is None or score>best[0]:
            best=(score,ranker,v)
    return best[1],best[2],attempts


def cape_order(model,selector,row):
    return materialize_tail_reranking(original_top10=row["original_top10"],runtime_candidates=row["runtime_candidates"],
                                      model=model,**selector["config"])["ranking"]


def describe(times):
    return dict(n=len(times),mean=float(np.mean(times)),median=float(np.median(times)),
                p95=float(np.quantile(times,.95))) if times else None


def timing_traces(dataset):
    if dataset=="hotpotqa":
        root=chain.HOT/"004_retrieval_v3/test"
        return [{p.stem:chain.load(p)["elapsed_seconds"] for p in sorted((root/f"trajectory_{t}/records").glob("*.json"))}
                for t in range(1,4)]
    result=[]
    for t in range(1,4):
        trace=chain.load(TIMING_TRACE/f"{dataset}/retrieval/trajectory_{t}/search_results.merged.json")
        result.append({f'{dataset}:{r["question_index"]}':r["sag2_trace"]["timing_steps"]["wall_total_observed"]
                       for r in trace["records"] if not r.get("error")
                       and r.get("sag2_trace",{}).get("timing_steps",{}).get("wall_total_observed") is not None})
    return result


def frozen_bge_latency(data,splits):
    import torch
    import transformers
    torch.set_num_threads(_THREADS)
    from scripts.run_sag2_bge_reranker_a4 import MODEL,load_model,passage
    tokenizer,model,_=load_model()
    result={}
    with torch.inference_mode():
        model(**tokenizer([("Benchmark warm-up","Warm up")],return_tensors="pt")).logits
        for dataset,d in data.items():
            qid=splits[dataset]["validation"][0]
            sample=d["samples"][qid]
            ids=[v["document_id"] for v in d["features"][qid]["runtime_candidates"]]
            start=time.perf_counter()
            logits=[]
            for i in range(0,len(ids),4):
                batch=[(sample["question"],passage(d["documents"][k])) for k in ids[i:i+4]]
                items=tokenizer(batch,padding=True,truncation=True,max_length=512,return_tensors="pt")
                logits.extend(model(**items).logits.reshape(-1).tolist())
            sorted(zip(ids,logits,strict=True),key=lambda r:(-r[1],r[0]))
            result[dataset]=dict(question_id=qid,candidates=len(ids),milliseconds=(time.perf_counter()-start)*1000,
                                 threads=_THREADS,torch=torch.__version__,transformers=transformers.__version__,
                                 benchmark_only_no_scores_retained=True)
            print("Completed frozen BGE single-query timing",dataset,flush=True)
    return result


def main():
    data=load_data()
    split=chain.load(OUT/"clean_split_manifest.json")["splits"]
    results={}
    for dataset,d in data.items():
        ids=split[dataset]
        rows=list(d["features"].values())
        train,val=set(ids["train"]),set(ids["validation"])
        full=fit(rows,train,{q:d["gold"][q] for q in train},tuple(range(13)))
        no_trajectory=fit(rows,train,{q:d["gold"][q] for q in train},tuple(range(6,13)))
        scores={}
        for arm,model in (("cape",full),("cape_without_trajectory",no_trajectory)):
            selected,grid=select(rows,val,{q:d["gold"][q] for q in val},model)
            scores[arm]=dict(selected=selected,validation_grid=grid["grid"],fit_count=1,
                             early_stopping=str(model.model.early_stopping),
                             trained_candidate_groups=len(train&d["features"].keys()))
            joblib.dump(model,OUT/f"local_replay/{dataset}_{arm}_clean.joblib",compress=3)
        lm,param,grid=choose_lambdamart(d,ids)
        scores["lambdamart_13"]=dict(selected=param,validation_grid=grid,fit_count=len(grid),early_stopping=False)
        joblib.dump(lm,OUT/f"local_replay/{dataset}_lambdamart_13.joblib",compress=3)
        json_write(OUT/f"local_replay/exp_a_{dataset}_validation_freeze.json",scores)
        evaluation=[]
        times={a:[] for a in ARMS[1:]}
        traces=timing_traces(dataset)
        with_times={a:[] for a in times}
        for qid in ids["test"]:
            row=d["features"][qid]
            proposed=dict(sag_original=row["original_top10"])
            stamp=time.perf_counter()
            proposed["lambdamart_13"]=[k for k,_ in lambdamart_order(lm,row)]
            times["lambdamart_13"].append((time.perf_counter()-stamp)*1000)
            for arm,model in (("cape",full),("cape_without_trajectory",no_trajectory)):
                stamp=time.perf_counter()
                proposed[arm]=cape_order(model,scores[arm]["selected"],row)
                times[arm].append((time.perf_counter()-stamp)*1000)
            if all(qid in trace for trace in traces):
                upstream=sum(trace[qid] for trace in traces)*1000
                for arm in times:
                    with_times[arm].append(upstream+times[arm][-1])
            metrics={arm:metric_for_ranking(row,ranking,d["gold"][qid]) for arm,ranking in proposed.items()}
            evaluation.append(dict(question_id=qid,metrics=metrics,rankings=proposed))
        json_write(OUT/f"local_replay/exp_a_{dataset}_per_question.json",evaluation)
        results[dataset]=dict(metrics={arm:{k:mean(r["metrics"][arm][k] for r in evaluation)
                                          for k in evaluation[0]["metrics"][arm]} for arm in ARMS},
                              n=len(evaluation),selection=scores,
                              scoring_only_cpu={a:describe(v) for a,v in times.items()},
                              end_to_end_with_trajectories={a:describe(v) for a,v in with_times.items()})
        print("Exp A reranking complete",dataset,results[dataset]["metrics"],flush=True)
    json_write(OUT/"exp_a_cpu_baselines.json",dict(provider_calls=0,per_dataset=results,
        lambdamart_13_bge="deferred_to_stage3_patch_b",
        tuning_budget="Twenty validation configurations for each learned arm. HGB one fixed fit plus 20 fallback configurations, LambdaMART 20 fits with no early stopping. Supervision and candidate pools match.",
        latency_scope="Score and sort includes fixed input features. With-trajectory latency combines measured local score/sort and the sum of the three historic retrieval wall times as serial-equivalent. No additional Reader generation is included.",
        bge_cpu_benchmark_status="running"))
    path=OUT/"exp_a_cpu_baselines.json"
    result=chain.load(path)
    result["frozen_bge_scoring_only_cpu_ms_per_query"]=frozen_bge_latency(data,split)
    result["bge_cpu_benchmark_status"]="complete"
    json_write(path,result)


if __name__=="__main__":
    main()

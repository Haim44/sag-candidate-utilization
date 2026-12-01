"""Evaluate the author-approved 13-feature Stage 2 reranking supplement."""
import argparse
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean
import sys

os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("MKL_NUM_THREADS","4")
HERE=Path(__file__).resolve().parent
STAGE2=HERE.parent
ROOT=STAGE2.parents[1]
sys.path[:0]=[str(STAGE2/"scripts"),str(ROOT),str(STAGE2/"local_replay/dependencies/runtime")]

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from stage2_step0 import json_write
from run_phase0 import CAPE, chain, sha
from scripts.audit_sag2_frozen_paired_mechanism import holm,paired_inference
from scripts.develop_sag2_cape_v5_full2000 import metric_for_ranking
from scripts.sag2_cape_v5 import FEATURE_NAMES

PROTOCOL=HERE/"protocol.json"
MANIFEST=STAGE2/"clean_split_manifest.json"
INDEX=STAGE2.parent/"00_phase0_audit/master_question_index.parquet"
FROZEN=HERE/"validation_selection.json"
RESULT=HERE/"reranker_comparison.json"
ROWS=HERE/"per_question"
MODELS=HERE/"models"
THREADS=4
METRICS=("r1","r2","r5","r10","c5","c10")
NEW=("lightgbm_binary_13","xendcg_13","ranknet_13")
REFERENCES=("sag_original","lambdamart_13","cape")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_paths(dataset,which,ids):
    if dataset!="hotpotqa":
        return [CAPE/f"001_label_free_features_v1/{dataset}.jsonl"]
    return [chain.HOT/f"006_answers/{which}/features/{qid}.json" for qid in ids
            if (chain.HOT/f"006_answers/{which}/features/{qid}.json").exists()]


def input_rows(dataset,which,splits):
    ids=splits[dataset][which]
    records=pq.read_table(INDEX,columns=["question_id","question","supporting_document_keys"],
                          filters=[("dataset","=",dataset),("split","=",which)]).to_pylist()
    labels={r["question_id"]:set(r["supporting_document_keys"]) for r in records}
    questions={r["question_id"]:r["question"] for r in records}
    path=source_paths(dataset,which,ids)
    if dataset=="hotpotqa":
        features={p.stem:read(p) for p in path}
    else:
        allowed=set(ids)
        features={}
        with path[0].open(encoding="utf-8-sig") as f:
            for line in f:
                row=json.loads(line)
                if row["id"] in allowed:
                    features[row["id"]]=row
    rows=[features[q] for q in ids if q in features]
    undocumented=set(ids)-features.keys()
    expected={"5a7558425542992db9473647"} if (dataset,which)==("hotpotqa","train") else set()
    assert undocumented==expected and set(ids)<=labels.keys()
    assert all(r["question"].strip()==questions[r["id"]].strip() for r in rows)
    return rows,{r["id"]:labels[r["id"]] for r in rows}


def matrix(rows,labels=None):
    lengths=np.array([len(row["runtime_candidates"]) for row in rows],dtype=int)
    assert np.min(lengths)>=10
    x=np.array([c["features"] for row in rows for c in row["runtime_candidates"]],dtype=np.float32)
    assert x.shape==(sum(lengths),len(FEATURE_NAMES)) and np.isfinite(x).all()
    if labels is None:
        return x,lengths
    y=np.array([int(row["document_keys"][c["document_id"]] in labels[row["id"]])
                for row in rows for c in row["runtime_candidates"]],dtype=np.int32)
    assert set(y)=={0,1}
    return x,y,lengths


def score_list(rows,lengths,values,labels):
    assert np.isfinite(values).all() and len(values)==sum(lengths)
    offsets=np.cumsum([0,*lengths])
    result=[]
    for row,start,end in zip(rows,offsets[:-1],offsets[1:],strict=True):
        ids=[c["document_id"] for c in row["runtime_candidates"]]
        assert len(set(ids))==len(ids)
        ordered=sorted(zip(ids,values[start:end],strict=True),key=lambda item:(-item[1],item[0]))
        ranks=[item[0] for item in ordered[:10]]
        metrics=metric_for_ranking(row,ranks,labels[row["id"]])
        result.append((ranks,metrics))
    return result


def point_metrics(records):
    return {metric:mean(r[metric] for r in records) for metric in METRICS}


class RankNet(nn.Module):
    def __init__(self,x,hidden_width):
        super().__init__()
        scale=x.std(axis=0)
        self.register_buffer("offset",torch.tensor(x.mean(axis=0),dtype=torch.float32))
        self.register_buffer("scale",torch.tensor(np.where(scale>1e-8,scale,1),dtype=torch.float32))
        self.network=nn.Sequential(nn.Linear(x.shape[1],hidden_width),nn.ReLU(),nn.Linear(hidden_width,1))

    def forward(self,x):
        return self.network((x-self.offset)/self.scale).squeeze(-1)


def training_pairs(y,lengths,question_batch_size,seed):
    offsets=np.cumsum([0,*lengths])
    pairs=[]
    for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
        pos=np.flatnonzero(y[lo:hi]==1)
        neg=np.flatnonzero(y[lo:hi]==0)
        if len(pos) and len(neg):
            pairs.append((lo,hi,np.repeat(pos,len(neg)),np.tile(neg,len(pos))))
    order=np.random.default_rng(seed).permutation(len(pairs))
    batches=[]
    for start in range(0,len(pairs),question_batch_size):
        positions, positives, negatives=[],[],[]
        offset=0
        for idx in order[start:start+question_batch_size]:
            lo,hi,p,n=pairs[idx]
            positions.extend(range(lo,hi))
            positives.extend((p+offset).tolist())
            negatives.extend((n+offset).tolist())
            offset+=hi-lo
        batches.append(tuple(torch.tensor(items,dtype=torch.long) for items in (positions,positives,negatives)))
    return batches,len(pairs)


def fit_network(x,batches,hp,settings,seed):
    torch.manual_seed(seed)
    input_tensor=torch.from_numpy(x)
    model=RankNet(x,hp["hidden_width"])
    optim=torch.optim.AdamW(model.parameters(),lr=settings["learning_rate"],weight_decay=hp["adamw_weight_decay"])
    rng=np.random.default_rng(seed)
    for _ in range(settings["epochs"]):
        for batch in rng.permutation(len(batches)):
            positions, positives, negatives=batches[batch]
            scores=model(input_tensor[positions])
            loss=F.softplus(scores[negatives]-scores[positives]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    return model.eval()


def predict(model,arm,x):
    if arm=="ranknet_13":
        with torch.inference_mode():
            return model(torch.from_numpy(x)).numpy()
    return model.predict(x,num_threads=THREADS)


def grid_for(arm,settings):
    if arm=="ranknet_13":
        return [dict(hidden_width=w,adamw_weight_decay=l2) for w,l2 in
                product(settings["hidden_width"],settings["adamw_weight_decay"])]
    return [dict(num_leaves=n,min_child_samples=m) for n,m in
            product(settings["num_leaves"],settings["min_child_samples"])]


def fit_all(protocol,splits):
    assert not RESULT.exists(), "supplemental test results already frozen"
    frozen={"stage2_clean_split_sha256":sha(MANIFEST),"protocol_sha256":sha(PROTOCOL),
            "evaluator_sha256":sha(Path(__file__)),"lightgbm_version":lgb.__version__,
            "torch_version":str(torch.__version__),"datasets":{}}
    joblib_root=MODELS
    joblib_root.mkdir(exist_ok=True)
    seed=protocol["training_seed"]
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    for dataset in splits:
        train,train_y=input_rows(dataset,"train",splits)
        valid,valid_y=input_rows(dataset,"validation",splits)
        assert len(train)==protocol["effective_train_questions"][dataset] and len(valid)==200
        train_x,y,train_len=matrix(train,train_y)
        val_x,val_len=matrix(valid)
        selected={}
        for arm,settings in protocol["arms"].items():
            attempts=[]
            best=None
            configs=grid_for(arm,settings)
            assert len(configs)==20
            if arm=="ranknet_13":
                train_batches,paired_questions=training_pairs(y,train_len,settings["question_batch_size"],seed)
                supervision=dict(paired_questions=paired_questions,
                    positive_negative_pairs=sum(len(batch[1]) for batch in train_batches))
            else:
                supervision=dict(labelled_candidate_rows=len(y),positive_candidate_rows=int(y.sum()))
            for config in configs:
                if arm=="ranknet_13":
                    trial=fit_network(train_x,train_batches,config,settings,seed)
                else:
                    constructor=lgb.LGBMClassifier if arm=="lightgbm_binary_13" else lgb.LGBMRanker
                    objective="binary" if arm=="lightgbm_binary_13" else "rank_xendcg"
                    fitted=constructor(objective=objective,boosting_type="gbdt",
                              learning_rate=settings["learning_rate"],n_estimators=settings["n_estimators"],
                              reg_lambda=settings["l2"],n_jobs=THREADS,random_state=seed,
                              deterministic=True,force_col_wise=True,verbosity=-1,**config)
                    extra={} if arm=="lightgbm_binary_13" else {"group":train_len.tolist()}
                    fitted.fit(train_x,y,feature_name=list(FEATURE_NAMES),**extra)
                    trial=fitted.booster_
                pred=predict(trial,arm,val_x)
                metrics=point_metrics([result for _,result in score_list(valid,val_len,pred,valid_y)])
                criterion=(metrics["r5"],metrics["c5"],metrics["r10"])
                attempts.append(dict(config=config,metrics=metrics))
                if best is None or criterion>best[0]:
                    best=(criterion,trial,attempts[-1])
            suffix="pt" if arm=="ranknet_13" else "txt"
            file=joblib_root/f"{dataset}_{arm}.{suffix}"
            if arm=="ranknet_13":
                torch.jit.trace(best[1],torch.from_numpy(val_x[:5])).save(str(file))
                reloaded=torch.jit.load(str(file)).eval()
            else:
                best[1].save_model(str(file))
                reloaded=lgb.Booster(model_file=str(file))
            assert np.allclose(predict(reloaded,arm,val_x),predict(best[1],arm,val_x),rtol=1e-7,atol=1e-7)
            selected[arm]=dict(selected=best[2],attempts=attempts,model_file=file.relative_to(HERE).as_posix(),
                               model_sha256=sha(file),supervision=supervision)
            print(f"{dataset} {arm} validation-selected R@5={100*best[0][0]:.3f} ({len(attempts)} fits)",flush=True)
        frozen["datasets"][dataset]=selected
        frozen["validation_selection_complete"]=False
        json_write(FROZEN,frozen)
    assert len(frozen["datasets"])==3
    frozen["validation_selection_complete"]=True
    json_write(FROZEN,frozen)


def evaluate(protocol,splits):
    assert not RESULT.exists(),"supplemental test results already frozen"
    val=read(FROZEN)
    assert val["validation_selection_complete"] and val["protocol_sha256"]==sha(PROTOCOL)
    assert val["stage2_clean_split_sha256"]==sha(MANIFEST) and val["evaluator_sha256"]==sha(Path(__file__))
    torch.set_num_threads(THREADS)
    ROWS.mkdir(exist_ok=True)
    aggregate,tests={},[]
    for dataset in splits:
        rows,labels=input_rows(dataset,"test",splits)
        frozen_path=STAGE2/f"local_replay/exp_a_{dataset}_per_question.json"
        reference={r["question_id"]:r for r in read(frozen_path)}
        assert set(reference)=={r["id"] for r in rows} and len(rows)==200
        test_x,lengths=matrix(rows)
        results=[]
        for row in rows:
            qid=row["id"]
            existing=reference[qid]
            results.append(dict(question_id=qid,question=row["question"],candidate_count=len(row["runtime_candidates"]),
                                rankings={k:existing["rankings"][k] for k in REFERENCES},
                                metrics={k:existing["metrics"][k] for k in REFERENCES}))
            for arm in REFERENCES:
                assert metric_for_ranking(row,existing["rankings"][arm],labels[qid])==existing["metrics"][arm]
        for arm in NEW:
            m=val["datasets"][dataset][arm]
            path=HERE/m["model_file"]
            assert sha(path)==m["model_sha256"]
            model=torch.jit.load(str(path)).eval() if arm=="ranknet_13" else lgb.Booster(model_file=str(path))
            values=predict(model,arm,test_x)
            for result,(ranking,metric) in zip(results,score_list(rows,lengths,values,labels),strict=True):
                result["rankings"][arm]=ranking
                result["metrics"][arm]=metric
        json_write(ROWS/f"{dataset}.json",results)
        metrics={arm:point_metrics([r["metrics"][arm] for r in results]) for arm in (*REFERENCES,*NEW)}
        changes={arm:{k:100*mean(r["metrics"][arm][k]-r["metrics"]["cape"][k] for r in results)
                      for k in METRICS} for arm in (*NEW,"lambdamart_13")}
        inference={}
        for arm in NEW:
            name=f"50095-stage2-supplement|{dataset}|{arm}|r5"
            stats=paired_inference(results,"r5","cape",arm,name)
            assert stats["cluster_N"]==(199 if dataset=="musique" else 200)
            assert np.isclose(stats["delta_pp"],changes[arm]["r5"])
            tests.append((f"{dataset}:{arm}",stats["raw_p"]))
            inference[arm]=stats
        aggregate[dataset]=dict(n=len(results),metrics_fraction=metrics,delta_vs_cape_pp=changes,
                                primary_r5_inference=inference,reference_per_question_sha256=sha(frozen_path))
        print(dataset,"test R@5", {a:round(m["r5"]*100,3) for a,m in metrics.items()},flush=True)
    assert len(tests)==9
    corrections=holm(tests,9)
    for ds,results in aggregate.items():
        for arm,inference in results["primary_r5_inference"].items():
            inference["holm_p"]=corrections[f"{ds}:{arm}"]
    json_write(RESULT,dict(status="complete",provider_model_api_calls=0,validation_selection_sha256=sha(FROZEN),
        protocol_sha256=sha(PROTOCOL),primary_family=protocol["inference"],per_dataset=aggregate))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("fit","test"))
    args=parser.parse_args()
    protocol=read(PROTOCOL)
    splits=read(MANIFEST)["splits"]
    (fit_all if args.phase=="fit" else evaluate)(protocol,splits)

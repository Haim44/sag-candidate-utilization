"""Fit and evaluate two additional same-supervision baselines in separate phases."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
STAGE2=HERE.parent
FIRST=STAGE2/"supplemental_reranking"
sys.path.insert(0,str(FIRST))

from run_supplement import (MANIFEST, input_rows, matrix, score_list, point_metrics,
                            paired_inference, holm, sha, json_write)
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROTOCOL=HERE/"protocol_round2.json"
FROZEN=HERE/"validation_selection_round2.json"
RESULTS=HERE/"reranker_comparison_round2.json"
MODELS=HERE/"models"
ARMS=("rank_svm_13","random_forest_13")
THREADS=4


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pair_data(x,y,lengths):
    offsets=np.cumsum([0,*lengths])
    differences=[]
    questions=0
    for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
        group=x[lo:hi]
        positive=group[y[lo:hi]==1]
        negative=group[y[lo:hi]==0]
        if len(positive) and len(negative):
            differences.append((positive[:,None,:]-negative[None,:,:]).reshape(-1,x.shape[1]))
            questions+=1
    forward=np.concatenate(differences,axis=0)
    pair_x=np.concatenate((forward,-forward),axis=0)
    pair_y=np.concatenate((np.ones(len(forward)),np.zeros(len(forward))))
    return pair_x,pair_y,questions,len(forward)


def score(model,arm,x):
    if arm=="rank_svm_13":
        return model["classifier"].decision_function(model["scaler"].transform(x))
    return model.predict_proba(x)[:,1]


def freeze_selection(protocol,splits):
    assert not RESULTS.exists(),"supplemental test results already frozen"
    MODELS.mkdir(exist_ok=True)
    fitted={"protocol_sha256":sha(PROTOCOL),"clean_split_sha256":sha(MANIFEST),
            "runner_sha256":sha(Path(__file__)),"scikit_learn_version":sklearn.__version__,"datasets":{}}
    seed=protocol["training_seed"]
    for dataset in splits:
        training,training_gold=input_rows(dataset,"train",splits)
        valid,valid_gold=input_rows(dataset,"validation",splits)
        assert len(training)==protocol["effective_train_questions"][dataset] and len(valid)==200
        x,y,lengths=matrix(training,training_gold)
        vx,vl=matrix(valid)
        scaler=StandardScaler().fit(x)
        sx,sy,nquestions,ndiffs=pair_data(scaler.transform(x),y,lengths)
        per_dataset={}
        for arm in ARMS:
            val_configs=[]
            best=None
            cfg=protocol[arm]
            if arm=="rank_svm_13":
                step=cfg["C_grid"]
                grid=[dict(C=float(c)) for c in np.logspace(step["start_log10"],step["end_log10"],step["count"])]
                supervision=dict(questions_with_opposing_labels=nquestions,positive_negative_pairs=ndiffs,
                                 signed_training_rows=2*ndiffs)
            else:
                grid=[dict(max_depth=d,min_samples_leaf=l) for d,l in product(cfg["max_depth"],cfg["min_samples_leaf"])]
                supervision=dict(candidate_rows=len(y),positive_rows=int(y.sum()),questions=len(training))
            assert len(grid)==20
            for hp in grid:
                if arm=="rank_svm_13":
                    classifier=LinearSVC(loss="squared_hinge",penalty="l2",dual=False,fit_intercept=False,
                                        max_iter=cfg["max_iterations"],tol=cfg["tolerance"],random_state=seed,
                                        **hp).fit(sx,sy)
                    assert classifier.n_iter_<cfg["max_iterations"]
                    model={"classifier":classifier,"scaler":scaler}
                else:
                    model=RandomForestClassifier(n_estimators=cfg["n_estimators"],n_jobs=THREADS,
                                                 bootstrap=cfg["bootstrap"],max_features=cfg["max_features"],
                                                 random_state=seed,**hp).fit(x,y)
                    # Sum tree probabilities in a fixed order, including for ties.
                    model.n_jobs=1
                values=score(model,arm,vx)
                vm=point_metrics([m for _,m in score_list(valid,vl,values,valid_gold)])
                attempt=dict(config=hp,metrics=vm)
                val_configs.append(attempt)
                key=(vm["r5"],vm["c5"],vm["r10"])
                if best is None or key>best[0]:
                    best=(key,model,attempt)
            path=MODELS/f"{dataset}_{arm}.joblib"
            joblib.dump(best[1],path,compress=3)
            verified=joblib.load(path)
            assert np.array_equal(score(verified,arm,vx),score(best[1],arm,vx))
            per_dataset[arm]=dict(attempts=val_configs,model_sha256=sha(path),selected=best[2],
                                  model_path=path.relative_to(HERE).as_posix(),supervision=supervision)
            print(f"{dataset} {arm} validation R@5={100*best[0][0]:.3f}, selected {best[2]['config']}",flush=True)
        fitted["datasets"][dataset]=per_dataset
        fitted["validation_complete"]=False
        json_write(FROZEN,fitted)
    fitted["validation_complete"]=True
    json_write(FROZEN,fitted)


def evaluate(splits):
    assert not RESULTS.exists(),"supplemental test results already frozen"
    val=read(FROZEN)
    assert val["validation_complete"] and val["runner_sha256"]==sha(Path(__file__))
    assert val["protocol_sha256"]==sha(PROTOCOL) and val["clean_split_sha256"]==sha(MANIFEST)
    primary=[]
    per_dataset={}
    paired_output=HERE/"per_question"
    paired_output.mkdir(exist_ok=True)
    for dataset in splits:
        rows,labels=input_rows(dataset,"test",splits)
        reference_path=FIRST/f"per_question/{dataset}.json"
        references={r["question_id"]:r for r in read(reference_path)}
        assert len(rows)==200 and references.keys()=={r["id"] for r in rows}
        evidence=[references[r["id"]] for r in rows]
        assert all(row["candidate_count"]==len(feature["runtime_candidates"]) for row,feature in zip(evidence,rows,strict=True))
        x,lengths=matrix(rows)
        for arm in ARMS:
            selected=val["datasets"][dataset][arm]
            path=HERE/selected["model_path"]
            assert sha(path)==selected["model_sha256"]
            model=joblib.load(path)
            rankings=score_list(rows,lengths,score(model,arm,x),labels)
            for sample,(ranking,metrics) in zip(evidence,rankings,strict=True):
                sample["rankings"][arm]=ranking
                sample["metrics"][arm]=metrics
        arms=tuple(evidence[0]["metrics"])
        arm_means={arm:point_metrics([row["metrics"][arm] for row in evidence]) for arm in arms}
        inference={}
        for arm in ARMS:
            name=f"50095-stage2-rerankers-round2|{dataset}|{arm}|R@5"
            r=paired_inference(evidence,"r5","cape",arm,name)
            assert r["cluster_N"]==(199 if dataset=="musique" else 200)
            primary.append((f"{dataset}:{arm}",r["raw_p"]))
            inference[arm]=r
        json_write(paired_output/f"{dataset}.json",evidence)
        per_dataset[dataset]=dict(n=len(evidence),metrics_fraction=arm_means,
                                  primary_r5_inference=inference,prior_per_question_sha256=sha(reference_path))
        print(dataset, {a: round(v["r5"]*100,3) for a,v in arm_means.items()},flush=True)
    assert len(primary)==6
    adjusted=holm(primary,6)
    for dataset,set_result in per_dataset.items():
        for arm,interval in set_result["primary_r5_inference"].items():
            interval["holm_p"]=adjusted[f"{dataset}:{arm}"]
    json_write(RESULTS,dict(status="complete",test_evaluations_per_arm_and_dataset=1,provider_model_api_calls=0,
                           protocol_sha256=sha(PROTOCOL),validation_sha256=sha(FROZEN),
                           per_dataset=per_dataset))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("phase",choices=("fit","test"))
    opts=parser.parse_args()
    splits=read(MANIFEST)["splits"]
    if opts.phase=="fit":
        freeze_selection(read(PROTOCOL),splits)
    else:
        evaluate(splits)

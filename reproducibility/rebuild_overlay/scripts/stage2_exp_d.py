"""Stage 2 Exp D. CPU-only local dense diagnostics and multipath CAPE-lite."""
import hashlib
from statistics import mean
import time

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
from sentence_transformers import SentenceTransformer

from stage2_step0 import OUT,ROOT,json_write,load_data
from run_phase0 import chain
from check_index import SOURCE,canonical,tokens
from scripts.develop_sag2_cape_v5_full2000 import document_key
from scripts.run_sag2_rrf_majority_three_datasets import retrieval_score,rrf_ranking,paired,holm
from scripts.sag2_cape_md_v1_optimized import toks

SCOPE=OUT/"local_replay"
DEPTH=10
DENSE_POOL=30
CPU_THREADS=6


def corpus(dataset,d):
    source,n=SOURCE[dataset]
    expected=chain.load(OUT.parent/"00_phase0_audit/phase0_report.json")["local_retrieval_assets"][dataset]
    manifest=SCOPE/f"exp_d_{dataset}_corpus.json"
    binary=SCOPE/f"exp_d_{dataset}_vectors.npy"
    if manifest.exists() and binary.exists():
        meta=chain.load(manifest)
        if meta["sha256"]==expected["vector_sha256"]["content_vector"]:
            return meta,np.load(binary,mmap_mode="r")
    index_url="http://127.0.0.1:9200/source_chunks/_search"
    query={"size":500,"sort":[{"chunk_id":"asc"}],
           "_source":["chunk_id","heading","content","content_vector"],
           "query":{"bool":{"filter":[{"term":{"source_config_id":source}}],
                            "must_not":[{"term":{"is_delete":True}}]}}}
    ids,docs,vectors=[],[],[]
    digest=hashlib.sha256()
    snapshot={}
    if dataset!="hotpotqa":
        for event in d["documents"].values():
            title,text=event["title"],event["text"]
            snapshot.setdefault(canonical(title,text),set()).add(document_key(title,text))
    mapping={}
    with requests.Session() as session:
        session.trust_env=False
        while True:
            response=session.post(index_url,json=query,timeout=30)
            response.raise_for_status()
            hits=response.json()["hits"]["hits"]
            if not hits:
                break
            for hit in hits:
                row=hit["_source"]
                key,title,body=row["chunk_id"],row["heading"],row["content"]
                embedded=np.array(row["content_vector"],dtype="<f4")
                assert embedded.shape==(1024,) and np.isfinite(embedded).all()
                digest.update(key.encode()+b"\0"+embedded.tobytes())
                ids.append(key)
                docs.append(dict(title=title,text=body))
                vectors.append(embedded)
                if dataset=="hotpotqa":
                    mapping[key]=title
                else:
                    exact=document_key(title,body)
                    found=snapshot[canonical(title,body)]
                    assert exact in found or len(found)==1
                    mapping[key]=exact if exact in found else next(iter(found))
            query["search_after"]=hits[-1]["sort"]
    assert n==len(ids)==len(set(ids))
    assert digest.hexdigest()==expected["vector_sha256"]["content_vector"]
    matrix=np.stack(vectors)
    matrix/=np.linalg.norm(matrix,axis=1,keepdims=True)
    np.save(binary,matrix)
    meta=dict(source_config_id=source,source_count=n,ids=ids,documents=docs,mapping=mapping,sha256=digest.hexdigest())
    json_write(manifest,meta)
    return meta,matrix


def query_vectors(model,texts,path):
    fingerprint=hashlib.sha256("\0".join(texts).encode()).hexdigest()
    cache=SCOPE/f"{path}_{fingerprint}.npy"
    if cache.exists():
        vectors=np.load(cache)
    else:
        vectors=model.encode(texts,batch_size=20,normalize_embeddings=True,show_progress_bar=True,device="cpu")
        np.save(cache,vectors)
    assert vectors.shape==(len(texts),1024) and np.isfinite(vectors).all()
    return vectors


def top_dense(queries,matrix,count):
    results=[]
    for i in range(0,len(queries),64):
        scores=queries[i:i+64]@matrix.T
        for vals in scores:
            prior=np.argsort(-vals,kind="stable")[:count]
            results.append(prior.tolist())
    return results


def diagnose(d,members,rankings,meta):
    records=[]
    for q in members:
        row=rankings[q]
        mapped=[meta["ids"][i] for i in row]
        metrics=retrieval_score(mapped,d["gold"][q],meta["mapping"])
        has_all=d["gold"][q]<={meta["mapping"][key] for key in mapped}
        records.append(dict(question_id=q,metrics=metrics,pool_complete=has_all,
                            visibility_gap=has_all and not metrics["c5"],ranked_chunk_ids=mapped))
    gap=sum(r["visibility_gap"] for r in records)
    complete=sum(r["pool_complete"] for r in records)
    return dict(n=len(records),metrics={k:mean(r["metrics"][k] for r in records) for k in records[0]["metrics"]},
                pool_complete=complete,visibility_gap_count=gap,visibility_gap_fraction=gap/len(records),
                visibility_gap_given_complete_fraction=gap/complete if complete else None),records


def multipath(d,dataset,meta,matrix,members,texts,dense,model,splits,doc_tokens):
    all_groups={}
    docs=meta["documents"]
    ids=meta["ids"]
    bm25=BM25Okapi([tokens(row["title"]+"\n"+row["text"]) for row in docs])
    second_texts=[f'{question} {docs[dense[q][0]]["title"]}' for q,question in zip(members,texts,strict=True)]
    second=top_dense(query_vectors(model,second_texts,dataset+"_second_hop"),matrix,DEPTH)
    for q,question,next_hop in zip(members,texts,second,strict=True):
        lexical=np.argsort(-bm25.get_scores(tokens(question)),kind="stable")[:DEPTH]
        routes=[[ids[i] for i in route] for route in (lexical,dense[q][:DEPTH],next_hop)]
        pool=sorted(set().union(*map(set,routes)))
        l0,rrf_scores=rrf_ranking(pool,routes)
        ranks=[{name:i+1 for i,name in enumerate(route)} for route in routes]
        full_rrf_order=sorted(pool,key=lambda key:(-rrf_scores[key],key))
        rr={name:i+1 for i,name in enumerate(full_rrf_order)}
        question_tokens=toks(question)
        feat=[]
        for key in pool:
            title,body=doc_tokens[key]
            places=[r.get(key,0) for r in ranks]
            feat.append([1/p if p else 0.0 for p in places]+
                [sum(0<p<=5 for p in places),sum(p>0 for p in places),1/rr[key],
                 len(question_tokens&title),len(question_tokens&body)])
        all_groups[q]=dict(candidates=pool,l0=l0[:DEPTH],routes=routes,features=feat)
    train_x,train_y=[],[]
    for q in splits["train"]:
        group=all_groups[q]
        train_x.extend(group["features"])
        train_y.extend(int(meta["mapping"][key] in d["gold"][q]) for key in group["candidates"])
    assert set(train_y)=={0,1}
    capelite=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.0,
                                           class_weight="balanced",random_state=20260905)
    capelite.fit(train_x,train_y)
    joblib.dump(capelite,SCOPE/f"cape_lite_{dataset}.joblib",compress=3)
    records=[]
    for q in splits["test"]:
        group=all_groups[q]
        vals=capelite.predict_proba(group["features"])[:,1]
        ranked=sorted(zip(group["candidates"],vals,strict=True),key=lambda row:(-row[1],row[0]))
        l0_score=retrieval_score(group["l0"],d["gold"][q],meta["mapping"])
        rerank=[row[0] for row in ranked[:DEPTH]]
        lite_score=retrieval_score(rerank,d["gold"][q],meta["mapping"])
        records.append(dict(question_id=q,l0=l0_score,cape_lite=lite_score,l0_top10=group["l0"],
                            cape_lite_top10=rerank,candidate_count=len(group["candidates"])))
    names=tuple(records[0]["l0"])
    return {arm:{key:mean(r[arm][key] for r in records) for key in names} for arm in ("l0","cape_lite")},records


def main():
    data=load_data()
    splits=chain.load(OUT/"clean_split_manifest.json")["splits"]
    model_path=ROOT/"modelscope_cache/models/Xorbits--bge-large-en-v1.5/snapshots/master"
    torch.set_num_threads(CPU_THREADS)
    model=SentenceTransformer(str(model_path),device="cpu",local_files_only=True)
    dense_results,multi_results,paired_family={}, {}, []
    started=time.monotonic()
    for dataset,d in data.items():
        meta,matrix=corpus(dataset,d)
        members=list(d["samples"]) if dataset!="hotpotqa" else list(splits[dataset]["test"])
        texts=[d["samples"][q]["question"] for q in members]
        vectors=query_vectors(model,texts,dataset+"_first_hop")
        dense=dict(zip(members,top_dense(vectors,matrix,DENSE_POOL),strict=True))
        dense_results[dataset],dr=diagnose(d,splits[dataset]["test"],dense,meta)
        json_write(SCOPE/f"exp_d_dense_only_{dataset}_test.json",dr)
        json_write(OUT/"exp_d_dense_only.json",dict(dense_only=dense_results,pool_depth=DENSE_POOL,top_k=[1,2,5,10],
                   embedding="Pinned local BGE-large-en-v1.5 CLS with L2 normalization and cosine, no query prefix",
                   provider_calls=0))
        print("Dense baseline available",dataset,dense_results[dataset],flush=True)
        if dataset=="hotpotqa" or time.monotonic()-started>=172800:
            continue
        doc_tokens={k:(toks(doc["title"]),toks(doc["title"]+"\n"+doc["text"]))
                    for k,doc in zip(meta["ids"],meta["documents"],strict=True)}
        metrics,per= multipath(d,dataset,meta,matrix,members,texts,dense,model,splits[dataset],doc_tokens)
        json_write(SCOPE/f"exp_d_multipath_{dataset}_test.json",per)
        groups=[d["samples"][r["question_id"]]["question"] for r in per]
        inference={}
        for key in metrics["l0"]:
            values=[r["cape_lite"][key]-r["l0"][key] for r in per]
            stats=paired(values,groups,f"50095-stage2-D|{dataset}|{key}")
            inference[key]=stats
            paired_family.append((f"{dataset}:{key}",stats["paired_randomization_p_two_sided"]))
        multi_results[dataset]=dict(metrics=metrics,paired=inference,
            query_count=len(members),train=len(splits[dataset]["train"]),validation=len(splits[dataset]["validation"]),
            test=len(per),validation_tuning_attempts=0,labels_used_in_candidate_generation=False)
        if dataset=="musique":
            hosp={}
            for hop in (2,3,4):
                subset=[r for r in per if len(d["samples"][r["question_id"]]["question_decomposition"])==hop]
                hosp[str(hop)]=dict(n=len(subset), metrics={arm:{key:mean(r[arm][key] for r in subset)
                                          for key in metrics[arm]} for arm in ("l0","cape_lite")})
            multi_results[dataset]["by_hop"]=hosp
    corrected=holm(paired_family)
    for dataset,m in multi_results.items():
        for key,value in m["paired"].items():
            value["holm_p"]=corrected[f"{dataset}:{key}"]
    json_write(OUT/"exp_d_local_multipath.json",dict(provider_calls=0,stop_loss_triggered=set(multi_results)!={"2wikimultihopqa","musique"},
        registered_family="12 CAPE-lite vs local RRF retrieval contrasts, 6 metrics x 2 datasets",
        first_hop_depth=DEPTH,second_hop_depth=DEPTH,second_query="Question followed by first dense hit title",
        rrf_k=60,multipath=multi_results,musique_by_hop=multi_results.get("musique",{}).get("by_hop",{}),
        full_hotpot_multipath_executed=False))


if __name__=="__main__":
    main()

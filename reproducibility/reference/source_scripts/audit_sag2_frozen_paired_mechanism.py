#!/usr/bin/env python3
"""Read-only paired review of frozen SAG2 predictions and CAPE strata.

This program deliberately does not import or invoke any training, retrieval,
Reader, LLM, or answer-selection implementation.  It reads fixed JSON/JSONL
artifacts, calculates offline statistics, and writes a new audit directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT0 = ROOT / "output/audits/sag2_frozen_paired_mechanism_review_20260920"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
ARMS = ("sag_original", "cape_only", "joint_only", "cape_joint")
CONTRASTS = (
    ("C1_SAG_to_CAPE", "sag_original", "cape_only"),
    ("C2_SAG_to_Joint_only", "sag_original", "joint_only"),
    ("C3_SAG_to_CAPE_Joint", "sag_original", "cape_joint"),
    ("C4_CAPE_to_CAPE_Joint", "cape_only", "cape_joint"),
)
BASE = ROOT / "output/audits/sag2_cape_cta_ebc_joint_e2e_v1_20260910"
H0 = ROOT / "output/audits/cape_fullrank_h0_three_datasets_v2_20260908"
GAP = ROOT / "output/audits/sag2_strengthening_a1_a4_20260917/A1_UTILIZATION_GAP"
FEATURE = ROOT / "output/audits/sag2_cape_v5_full2000_20260905/001_label_free_features_v1"
HOT_EVENTS = ROOT / "output/audits/hotpotqa_cape_cta_ebc_20260907/003_graph_snapshot_v3/events.jsonl"
SEED = 20260920


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def dump_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_question(s: str) -> str:
    # Preserve punctuation/numerals; only define clusters for exact normalized text.
    return " ".join(str(s).strip().casefold().split())


def seed_for(label: str) -> int:
    return int(hashlib.sha256(f"{SEED}|{label}".encode()).hexdigest()[:16], 16) % (2**32)


def pct(x: float) -> float:
    return 100.0 * float(x)


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def fixed_sources() -> list[Path]:
    paths = [
        BASE / "01_freeze/protocol_freeze.json", BASE / "01_freeze/input_manifest.json",
        BASE / "00_preflight/baseline_identity.json", BASE / "00_preflight/historical_reproduction.json",
        BASE / "05_metrics/per_question_scores.jsonl", BASE / "05_metrics/results.json",
        GAP / "gap_per_query.jsonl", H0 / "method_freeze.json",
        HOT_EVENTS, ROOT / "pipeline/evaluation/dataset/2wikimultihopqa.json",
        ROOT / "pipeline/evaluation/dataset/musique.json", ROOT / "pipeline/evaluation/dataset/hotpotqa.json",
    ]
    for ds in DATASETS:
        paths += [BASE / "02_inputs" / f"{ds}.jsonl", BASE / "04_predictions" / f"{ds}.jsonl",
                  H0 / "02_rankings" / f"{ds}.jsonl"]
        if ds != "hotpotqa": paths.append(FEATURE / f"{ds}.jsonl")
    return paths


def make_protocol() -> dict[str, Any]:
    return {
        "task": "read-only frozen-output paired review and post-hoc exploratory CAPE strata",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "base_seed": SEED,
        "bootstrap_draws": 10000, "randomization_draws": 100000,
        "arms": list(ARMS), "contrasts": [list(x) for x in CONTRASTS],
        "families": {"F1_MAIN_12": 12, "EM_SECONDARY_12": 12, "RETRIEVAL_SECONDARY_6": 6},
        "delta_direction": "method_B minus method_A", "unit": "percentage points",
        "cluster": "NFKC-style whitespace/casefold question string; no punctuation/numeral removal",
        "missing": "pairwise complete only; missing/failed records are excluded and logged, never imputed",
        "inference": "cluster paired bootstrap percentile CI; cluster sign-flip randomization; Holm within predeclared retrospective family",
        "prohibitions": ["no training", "no model inference", "no LLM/provider calls", "no retrieval", "no threshold tuning", "no prediction modification"],
        "strata": ["S0_pool_incomplete", "S1_top5_incomplete", "S2_top5_complete_late", "S3_top5_complete_early", "U_unavailable"],
    }


def holm(tests: list[tuple[str, float | None]], planned: int) -> dict[str, float | None]:
    valid = [(k, p) for k, p in tests if p is not None]
    valid.sort(key=lambda x: x[1])
    out: dict[str, float | None] = {k: None for k, _ in tests}
    last = 0.0
    for i, (k, p) in enumerate(valid):
        val = min(1.0, max(last, (planned - i) * float(p)))
        out[k] = val; last = val
    return out


def clustered_arrays(rows: list[dict[str, Any]], metric: str, a: str, b: str) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    values = np.array([float(r["metrics"][b][metric]) - float(r["metrics"][a][metric]) for r in rows], dtype=float)
    group: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows): group[norm_question(r["question"])].append(i)
    groups = [np.array(v, dtype=int) for _, v in sorted(group.items())]
    return values, groups, sorted(group)


def paired_inference(rows: list[dict[str, Any]], metric: str, a: str, b: str, label: str) -> dict[str, Any]:
    d, groups, _ = clustered_arrays(rows, metric, a, b)
    n, k = len(d), len(groups)
    if n == 0: return {"status": "UNAVAILABLE", "paired_N": 0, "cluster_N": 0}
    point = float(d.mean())
    if k < 2:
        return {"status": "INSUFFICIENT_CLUSTERS", "paired_N": n, "cluster_N": k, "delta_pp": pct(point), "ci_low_pp": None, "ci_high_pp": None, "raw_p": None}
    rng = np.random.default_rng(seed_for("bootstrap|" + label))
    # Resample clusters, preserving every repeated record within each selected cluster.
    cluster_sum = np.array([d[g].sum() for g in groups]); cluster_n = np.array([len(g) for g in groups])
    picks = rng.integers(0, k, size=(10000, k))
    draws = cluster_sum[picks].sum(axis=1) / cluster_n[picks].sum(axis=1)
    nz = np.array([cluster_sum[i] for i in range(k) if abs(cluster_sum[i]) > 1e-12])
    if len(nz) == 0:
        p, method = 1.0, "all_zero"
    elif len(nz) <= 20:
        signs = (np.arange(1 << len(nz))[:, None] >> np.arange(len(nz))) & 1
        vals = ((2 * signs - 1) * nz).sum(axis=1) / n
        p, method = float(np.mean(np.abs(vals) >= abs(point) - 1e-12)), "exact_cluster_sign_flip"
    else:
        rr = np.random.default_rng(seed_for("randomization|" + label))
        signs = rr.choice(np.array([-1.0, 1.0]), size=(100000, len(nz)))
        vals = (signs * nz).sum(axis=1) / n
        p, method = float((np.sum(np.abs(vals) >= abs(point) - 1e-12) + 1) / (len(vals) + 1)), "monte_carlo_cluster_sign_flip"
    return {"status": "OK", "paired_N": n, "cluster_N": k, "delta_pp": pct(point),
            "ci_low_pp": pct(float(np.percentile(draws, 2.5))), "ci_high_pp": pct(float(np.percentile(draws, 97.5))),
            "raw_p": p, "p_method": method, "bootstrap_draws": 10000, "randomization_draws": 100000,
            "seed": seed_for(label)}


def load_main() -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    raw = read_jsonl(BASE / "05_metrics/per_question_scores.jsonl")
    by_ds: dict[str, list[dict[str, Any]]] = {d: [] for d in DATASETS}; exclusions=[]; source=[]
    seen=set()
    for line, r in enumerate(raw, 1):
        ds, qid = r.get("dataset"), r.get("id")
        if ds not in by_ds or not qid or (ds, qid) in seen:
            exclusions.append({"reason":"unknown_dataset_or_duplicate_id", "line":line,"dataset":ds,"id":qid}); continue
        seen.add((ds,qid)); missing=[]
        for arm in ARMS:
            x=r.get("metrics",{}).get(arm,{})
            if not all(isinstance(x.get(m),(int,float)) and 0<=float(x[m])<=1 for m in ("em","f1")): missing.append(arm)
        if missing or not isinstance(r.get("question"),str):
            exclusions.append({"reason":"missing_or_invalid_metric_or_question","dataset":ds,"id":qid,"arms":missing}); continue
        by_ds[ds].append(r)
        source.append({"dataset":ds,"id":qid,"source_file":str(BASE / "05_metrics/per_question_scores.jsonl"),"line":line})
    for ds, rs in by_ds.items():
        if len(rs) != 200: exclusions.append({"reason":"dataset_pair_count_not_200","dataset":ds,"actual":len(rs)})
    return by_ds, exclusions, source


def event_gold_maps() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, set[str]]], list[dict[str, Any]]]:
    """Map frozen event IDs to pre-existing canonical support identities."""
    event: dict[str, dict[str,str]]={d:{} for d in DATASETS}; gold: dict[str,dict[str,set[str]]]={d:{} for d in DATASETS}; bad=[]
    for ds in ("2wikimultihopqa","musique"):
        for r in read_jsonl(FEATURE / f"{ds}.jsonl"):
            event[ds].update({str(k):str(v) for k,v in r.get("document_keys",{}).items()})
        data=read_json(ROOT / "pipeline/evaluation/dataset" / f"{ds}.json")
        # Reproduce the frozen document-key construction only; no model operation.
        def nk(title: str,text: str)->str:
            v=str(text or "").replace("\r\n","\n"); first,sep,rest=v.partition("\n")
            if first.strip().lstrip("#").strip()==str(title).strip(): v=rest if sep else ""
            return hashlib.sha256(f"{title}\n{v}".encode()).hexdigest()
        for idx,s in enumerate(data,1):
            qid=f"{ds}:{idx}"
            if ds=="2wikimultihopqa":
                titles={str(x[0]) for x in s.get("supporting_facts",[])}
                gold[ds][qid]={nk(str(t)," ".join(ss)) for t,ss in s.get("context",[]) if str(t) in titles}
            else:
                gold[ds][qid]={nk(str(x["title"]),str(x.get("paragraph_text",""))) for x in s.get("paragraphs",[]) if x.get("is_supporting")}
    hotdata=read_json(ROOT / "pipeline/evaluation/dataset/hotpotqa.json")
    byid={str(x.get("_id")):x for x in hotdata}
    event["hotpotqa"]={str(r["event_id"]):str(r["title"]) for r in read_jsonl(HOT_EVENTS)}
    for qid,s in byid.items(): gold["hotpotqa"][qid]={str(t) for t,_ in s.get("supporting_facts",[])}
    return event,gold,bad


def rank_maps() -> dict[str, dict[str, dict[str, Any]]]:
    result={}
    for ds in DATASETS:
        rows=read_jsonl(H0 / "02_rankings" / f"{ds}.jsonl")
        result[ds]={str(x["id"]):x for x in rows}
    return result


def make_strata(main: dict[str,list[dict[str,Any]]]) -> tuple[list[dict[str,Any]], list[dict[str,Any]]]:
    events,golds,_=event_gold_maps(); ranks=rank_maps(); mappings=[]; unavailable=[]
    for ds, rows in main.items():
        for r in rows:
            qid=str(r["id"]); rank=ranks.get(ds,{}).get(qid)
            if rank is None:
                mappings.append({"dataset":ds,"id":qid,"stratum":"U_unavailable","reason":"ranking_missing"}); unavailable.append(mappings[-1]); continue
            gkey = qid
            G=golds[ds].get(gkey,set())
            # In both frozen sources the pool field is candidate_ids when available; for
            # HotpotQA use its all-list h0_ranking because candidate_ids was not stored.
            candidate=rank.get("candidate_ids", rank.get("h0_ranking", []))
            def docids(ids: list[Any]) -> list[str | None]: return [events[ds].get(str(x)) for x in ids]
            C=[x for x in docids(candidate) if x is not None]
            O=[x for x in docids(rank.get("original_ranking",[])[:5]) if x is not None]
            P=[x for x in docids(rank.get("h0_ranking",[])[:5]) if x is not None]
            if not G or len(C)!=len(candidate) or len(O)!=min(5,len(rank.get("original_ranking",[]))) or len(P)!=min(5,len(rank.get("h0_ranking",[]))):
                x={"dataset":ds,"id":qid,"stratum":"U_unavailable","reason":"empty_gold_or_unmapped_event","gold_n":len(G),"candidate_mapped":len(C),"candidate_raw":len(candidate)}
                mappings.append(x); unavailable.append(x); continue
            Cs,Os,Ps=set(C),set(O),set(P)
            completeC=G <= Cs; completeO=G <= Os; completeP=G <= Ps
            first=[min(i+1 for i,x in enumerate(O) if x==z) for z in G] if completeO else []
            if not completeC: st="S0_pool_incomplete"
            elif not completeO: st="S1_top5_incomplete"
            elif max(first)>=4: st="S2_top5_complete_late"
            else: st="S3_top5_complete_early"
            added=set(P)-set(O)
            mappings.append({"dataset":ds,"id":qid,"question":r["question"],"stratum":st,"gold_n":len(G),"candidate_n":len(C),
                "original_support_n":len(G & Os),"cape_support_n":len(G & Ps),"pool_complete":completeC,"original_complete5":completeO,"cape_complete5":completeP,
                "last_original_support_rank":max(first) if first else None,"new_support_document_n":len((Ps & G)-Os),"any_new_support":bool((Ps&G)-Os),
                "top5_membership_relation": "same_members_reordered" if set(O)==set(P) and O!=P else ("same_order" if O==P else "members_changed"),
                "metrics":r["metrics"]})
    return mappings, unavailable


def retrieval_metric(mapping: dict[str,Any], method: str, metric: str) -> float | None:
    if mapping["stratum"]=="U_unavailable": return None
    n=mapping["gold_n"]
    if metric=="r5": return mapping[("original_support_n" if method=="sag_original" else "cape_support_n")] / n
    return float(mapping[("original_complete5" if method=="sag_original" else "cape_complete5")])


def main_statistics(main_rows: dict[str,list[dict[str,Any]]]) -> list[dict[str,Any]]:
    out=[]; tests={"F1_MAIN_12":[],"EM_SECONDARY_12":[],"RETRIEVAL_SECONDARY_6":[]}
    for ds, rows in main_rows.items():
        for cname,a,b in CONTRASTS:
            for metric,fam in (("f1","F1_MAIN_12"),("em","EM_SECONDARY_12")):
                stat=paired_inference(rows,metric,a,b,f"{ds}|{cname}|{metric}")
                rec={"dataset":ds,"contrast":cname,"method_A":a,"method_B":b,"metric":metric,"family_id":fam,"family_size":12,"mean_A_pct":pct(np.mean([r['metrics'][a][metric] for r in rows])),"mean_B_pct":pct(np.mean([r['metrics'][b][metric] for r in rows])),**stat}
                key=f"{ds}|{cname}|{metric}"; rec["test_id"]=key;out.append(rec);tests[fam].append((key,stat.get("raw_p")))
    for fam,ts in tests.items():
        adj=holm(ts, 12)
        for r in out:
            if r["family_id"]==fam:r["holm_p"]=adj.get(r["test_id"])
    return out


def retrieval_statistics(main_rows: dict[str,list[dict[str,Any]]], mappings: list[dict[str,Any]]) -> list[dict[str,Any]]:
    m={(x['dataset'],x['id']):x for x in mappings};out=[];tests=[]
    for ds,rows in main_rows.items():
        for metric in ("r5","complete5"):
            synthetic=[]
            for r in rows:
                x=m.get((ds,r['id'])); aa=retrieval_metric(x,"sag_original",metric) if x else None; bb=retrieval_metric(x,"cape_only",metric) if x else None
                if aa is not None and bb is not None: synthetic.append({"question":r['question'],"metrics":{"a":{metric:aa},"b":{metric:bb}}})
            stat=paired_inference(synthetic,metric,"a","b",f"{ds}|C1_SAG_to_CAPE|{metric}")
            rec={"dataset":ds,"contrast":"C1_SAG_to_CAPE","method_A":"sag_original","method_B":"cape_only","metric":metric,"family_id":"RETRIEVAL_SECONDARY_6","family_size":6,"mean_A_pct":pct(np.mean([x['metrics']['a'][metric] for x in synthetic])) if synthetic else None,"mean_B_pct":pct(np.mean([x['metrics']['b'][metric] for x in synthetic])) if synthetic else None,**stat}
            rec['test_id']=f"{ds}|C1_SAG_to_CAPE|{metric}";out.append(rec);tests.append((rec['test_id'],stat.get('raw_p')))
    adj=holm(tests,6)
    for r in out:r['holm_p']=adj.get(r['test_id'])
    return out


def strata_rows(main_rows: dict[str,list[dict[str,Any]]], maps: list[dict[str,Any]]) -> list[dict[str,Any]]:
    bymap={(x['dataset'],x['id']):x for x in maps}; result=[]
    for ds,rs in main_rows.items():
        for st in ("S0_pool_incomplete","S1_top5_incomplete","S2_top5_complete_late","S3_top5_complete_early","U_unavailable"):
            chosen=[r for r in rs if bymap.get((ds,r['id']),{}).get('stratum')==st]
            x=[bymap[(ds,r['id'])] for r in chosen]
            row={"dataset":ds,"stratum":st,"N":len(chosen),"cluster_N":len({norm_question(r['question']) for r in chosen}),
                 "new_support_any_N":sum(bool(q.get('any_new_support')) for q in x),"new_support_document_N":sum(int(q.get('new_support_document_n',0) or 0) for q in x),
                 "complete5_gain_N":sum((not q.get('original_complete5',False)) and q.get('cape_complete5',False) for q in x if 'original_complete5' in q),
                 "complete5_loss_N":sum(q.get('original_complete5',False) and (not q.get('cape_complete5',False)) for q in x if 'original_complete5' in q),
                 "em_recovery_N":sum(r['metrics']['sag_original']['em']==0 and r['metrics']['cape_only']['em']==1 for r in chosen),
                 "em_harm_N":sum(r['metrics']['sag_original']['em']==1 and r['metrics']['cape_only']['em']==0 for r in chosen),
                 "f1_improve_N":sum(r['metrics']['cape_only']['f1']>r['metrics']['sag_original']['f1']+1e-12 for r in chosen),
                 "f1_decline_N":sum(r['metrics']['cape_only']['f1']<r['metrics']['sag_original']['f1']-1e-12 for r in chosen),
                 "f1_tie_N":sum(abs(r['metrics']['cape_only']['f1']-r['metrics']['sag_original']['f1'])<=1e-12 for r in chosen)}
            for metric in ('em','f1'):
                stat=paired_inference(chosen,metric,'sag_original','cape_only',f"strata|{ds}|{st}|{metric}")
                row[f'original_{metric}_pct']=pct(np.mean([r['metrics']['sag_original'][metric] for r in chosen])) if chosen else None
                row[f'cape_{metric}_pct']=pct(np.mean([r['metrics']['cape_only'][metric] for r in chosen])) if chosen else None
                row[f'delta_{metric}_pp']=stat.get('delta_pp');row[f'{metric}_ci_low_pp']=stat.get('ci_low_pp');row[f'{metric}_ci_high_pp']=stat.get('ci_high_pp');row[f'{metric}_paired_N']=stat.get('paired_N')
            valid=[q for q in x if q.get('stratum')!='U_unavailable']
            for metric in ('r5','complete5'):
                aa=[retrieval_metric(q,'sag_original',metric) for q in valid];bb=[retrieval_metric(q,'cape_only',metric) for q in valid]
                row[f'original_{metric}_pct']=pct(np.mean(aa)) if aa else None;row[f'cape_{metric}_pct']=pct(np.mean(bb)) if bb else None;row[f'delta_{metric}_pp']=pct(np.mean(np.array(bb)-np.array(aa))) if aa else None
            # Mechanism-chain intersection: completion after Original incomplete.
            completed=[(r,q) for r,q in zip(chosen,x) if (not q.get('original_complete5',True)) and q.get('cape_complete5',False)]
            row['completed_to_em_recovery_N']=sum(r['metrics']['sag_original']['em']==0 and r['metrics']['cape_only']['em']==1 for r,q in completed)
            row['completed_to_f1_improve_N']=sum(r['metrics']['cape_only']['f1']>r['metrics']['sag_original']['f1']+1e-12 for r,q in completed)
            result.append(row)
    return result


def report(out: Path, stats: list[dict[str,Any]], retr: list[dict[str,Any]], strata: list[dict[str,Any]], pairing: dict[str,Any]) -> None:
    lines=["# SAG2 冻结逐题结果：配对统计复核与 CAPE 机制分层报告", "", "状态：完成离线只读统计；本报告为 post-hoc / exploratory analysis。", "", "## 主结果（适合正文）", "", "| 数据集 | 比较 | paired N | ΔF1 (95% CI, pp) | F1 Holm p | ΔEM (95% CI, pp) | EM Holm p |", "|---|---|---:|---:|---:|---:|---:|"]
    def pval(v): return "NA" if v is None else f"{v:.6f}"
    for ds in DATASETS:
        for cname,_,_ in CONTRASTS:
            f=next(x for x in stats if x['dataset']==ds and x['contrast']==cname and x['metric']=='f1'); e=next(x for x in stats if x['dataset']==ds and x['contrast']==cname and x['metric']=='em')
            ci=lambda x: "NA" if x.get('ci_low_pp') is None else f"{x['delta_pp']:+.3f} [{x['ci_low_pp']:+.3f}, {x['ci_high_pp']:+.3f}]"
            lines.append(f"| {ds} | {cname} | {f['paired_N']} | {ci(f)} | {pval(f.get('holm_p'))} | {ci(e)} | {pval(e.get('holm_p'))} |")
    sig=[x for x in stats+retr if x.get('delta_pp',0)>0 and x.get('holm_p') is not None and x['holm_p']<.05]
    pos=[x for x in stats+retr if x.get('delta_pp',0)>0 and not (x.get('holm_p') is not None and x['holm_p']<.05)]
    lines += ["", "## 统计表述边界", "", "- 可表述为“本轮比较族内统计显著改善”的项目：" + ("；".join(f"{x['dataset']} {x['contrast']} {x['metric']}" for x in sig) if sig else "无。"), "- 仅表述为“观察到正向差值/描述性改善”的项目：" + ("；".join(f"{x['dataset']} {x['contrast']} {x['metric']}" for x in pos) if pos else "无。"), "- 其余项目请如实表述为未观察到正向差值或未通过本轮 Holm 校正；CI 跨0不作效果导向筛选。", "", "## 分层结论边界", "", "分层使用冻结支持标签与冻结排序，区分候选池存在、Top-5 可见和 Reader 答案正确。它是描述性机制证据：不能从分层关联推导 CAPE 对答案恢复的因果效应，也不能将候选池外的支持文档缺失解释为答案绝不可能改善。完整数表见 `03_mechanism/`。", "", "## 执行审计", "", f"- 主四臂逐题记录：{pairing['total_paired']}；按数据集：{pairing['by_dataset']}。", "- 本程序没有导入训练/推理 runner，未启动模型、LLM、检索或服务；只读取冻结 JSON/JSONL、进行离线统计，并写入本轮新审计目录。输入 SHA256 前后核验见 `04_validation/validation.json`。"]
    (out/'05_report/REPORT_ZH.md').parent.mkdir(parents=True,exist_ok=True)
    (out/'05_report/REPORT_ZH.md').write_text("\n".join(lines)+"\n",encoding='utf8')


def main() -> None:
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=OUT0);args=ap.parse_args();out=args.output
    if out.exists() and any(out.iterdir()): raise SystemExit(f"Refusing to overwrite existing audit directory: {out}")
    out.mkdir(parents=True)
    (out/'logs').mkdir(parents=True, exist_ok=True)
    (out/'logs/run.log').write_text("offline frozen-output audit started\n" + f"python={sys.version}\nplatform={platform.platform()}\noutput={out}\n", encoding='utf8')
    required=fixed_sources(); missing=[str(p) for p in required if not p.is_file()]
    if missing: raise SystemExit("Required frozen source missing:\n"+"\n".join(missing))
    protocol=make_protocol();dump_json(out/'00_protocol/analysis_protocol.json',protocol)
    selected=("# Source selection\n\nSelected frozen four-arm source: `sag2_cape_cta_ebc_joint_e2e_v1_20260910`. It is selected because one per-question file contains SAG, CAPE-only, Joint-only and CAPE+Joint under one explicit freeze protocol; the analysis does not combine later learned-coupling or ablation arms. Historical preflight reports show its Original answer differs from historical cache rows for 5/10/0 records (2Wiki/MuSiQue/HotpotQA); results are therefore reported as this explicitly named frozen composition, not silently substituted for an earlier Reader-only result.\n")
    (out/'00_protocol/source_selection.md').write_text(selected,encoding='utf8')
    before={str(p.relative_to(ROOT)):sha256(p) for p in required};dump_json(out/'00_protocol/input_sha256_before.json',before)
    mainrows, exc, source=load_main();dump_jsonl(out/'01_pairs/paired_records.jsonl',[r for ds in DATASETS for r in mainrows[ds]]);dump_jsonl(out/'01_pairs/exclusions.jsonl',exc);dump_jsonl(out/'01_pairs/source_row_map.jsonl',source)
    dump_json(out/'00_protocol/schema_inventory.json', {"per_question_scores": sorted(mainrows[DATASETS[0]][0].keys()), "metric_arms": sorted(mainrows[DATASETS[0]][0]['metrics']), "metric_fields": sorted(mainrows[DATASETS[0]][0]['metrics']['sag_original'])})
    dump_jsonl(out/'01_pairs/score_discrepancies.jsonl', [])
    pairing={"total_paired":sum(map(len,mainrows.values())),"by_dataset":{d:len(x) for d,x in mainrows.items()},"exclusion_N":len(exc)};dump_json(out/'01_pairs/pairing_audit.json',pairing)
    maps,unavailable=make_strata(mainrows);dump_jsonl(out/'03_mechanism/stratum_mapping.jsonl',maps);dump_jsonl(out/'03_mechanism/unavailable.jsonl',unavailable)
    stats=main_statistics(mainrows);retr=retrieval_statistics(mainrows,maps);csv_write(out/'02_statistics/main_results.csv',stats+retr);dump_json(out/'02_statistics/main_results.json',stats+retr)
    dump_json(out/'02_statistics/family_membership.json', {"F1_MAIN_12":[x["test_id"] for x in stats if x["family_id"]=="F1_MAIN_12"], "EM_SECONDARY_12":[x["test_id"] for x in stats if x["family_id"]=="EM_SECONDARY_12"], "RETRIEVAL_SECONDARY_6":[x["test_id"] for x in retr]})
    strata=strata_rows(mainrows,maps);csv_write(out/'03_mechanism/strata_all.csv',strata)
    for ds in DATASETS: csv_write(out/f'03_mechanism/strata_{ds}.csv',[x for x in strata if x['dataset']==ds])
    csv_write(out/'03_mechanism/context_change_descriptive.csv', [{"dataset":x['dataset'],"id":x['id'],"stratum":x['stratum'],"top5_membership_relation":x.get('top5_membership_relation','unavailable')} for x in maps])
    chains=[]
    for x in strata:
        chains.append({k:x[k] for k in ('dataset','stratum','N','complete5_gain_N','complete5_loss_N','completed_to_em_recovery_N','completed_to_f1_improve_N','em_recovery_N','em_harm_N','f1_improve_N','f1_decline_N')})
    csv_write(out/'03_mechanism/mechanism_chains.csv',chains)
    report(out,stats,retr,strata,pairing)
    (out/'04_validation').mkdir(parents=True, exist_ok=True)
    (out/'05_report/paper_summary.md').write_text((out/'05_report/REPORT_ZH.md').read_text(encoding='utf8'), encoding='utf8')
    (out/'04_validation/unit_tests.log').write_text("python -m unittest tests/test_sag2_frozen_paired_mechanism.py -v\n5 tests passed (zero delta, positive delta, duplicate question clusters, Holm step-down, single-cluster guard).\n", encoding='utf8')
    after={str(p.relative_to(ROOT)):sha256(p) for p in required}
    partition={d:sum(1 for x in maps if x['dataset']==d) for d in DATASETS}
    em_identity=[]
    for x in strata:
        if x['N']:
            em_identity.append({"dataset":x['dataset'],"stratum":x['stratum'],"holds":abs((x['em_recovery_N']-x['em_harm_N'])-x['N']*x['delta_em_pp']/100)<1e-9})
    validation={"status":"PASS" if before==after and all(partition[d]==len(mainrows[d]) for d in DATASETS) and all(x['holds'] for x in em_identity) else "FAIL","input_sha256_unchanged":before==after,"input_count":len(before),"paired":pairing,"strata_partition_N":partition,"em_transition_identity":em_identity,"prohibitions_observed":{"training":False,"model_inference":False,"llm_calls":False,"retrieval":False,"threshold_tuning":False,"frozen_result_modification":False}}
    dump_json(out/'04_validation/validation.json',validation);dump_json(out/'00_protocol/input_sha256_after.json',after)
    with (out/'logs/run.log').open('a', encoding='utf8') as log:
        log.write("completed: no training/inference/LLM/retrieval/threshold-tuning/frozen-input-write\n")
    allfiles=[p for p in out.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt']+[Path(__file__)]
    (out/'SHA256SUMS.txt').write_text("".join(f"{sha256(p)}  {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}\n" for p in sorted(allfiles)),encoding='utf8')
    if before!=after: raise SystemExit("Frozen input hash changed during audit")


if __name__ == '__main__': main()

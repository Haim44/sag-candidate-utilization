"""Rebuild revision appendix summaries from frozen scores and decision traces."""

from collections import Counter
import json
import re
from statistics import mean

import numpy as np

from appendix_math import SEED, calibration, cluster_weights, curve, majority_at, stats
from replay_tables import average, close, load
from stage3_cloud_contract import reader_key


def replay_risk(folder, ssot):
    risk_expected = ssot["stage2_risk_and_calibration"]["exp_b_risk_coverage"]["per_dataset"]
    cal_expected = ssot["stage2_risk_and_calibration"]["exp_b_calibration"]["per_dataset"]
    curves = calibrations = 0
    for record in load(folder/"exp_b_per_question.json"):
        d, rows, scored = (record[k] for k in ("dataset", "proposals", "calibration_candidates"))
        numpy_column = lambda name: np.array([r[name] for r in rows])
        native = numpy_column("native_action")
        eligible = sorted((i for i,r in enumerate(rows) if r["utility"] is not None),key=lambda i:(-rows[i]["utility"],rows[i]["question_id"]))
        weights, count = cluster_weights(record["question_clusters"])
        curves_for_d = curve(weights,numpy_column("relaxed_joint_delta"),eligible)
        results = dict(bootstrap_clusters=count,bootstrap_draws=len(weights),seed=SEED,
            native_points=dict(joint=stats(numpy_column("native_delta"),native),
            majority_at_native_joint_coverage=majority_at(int(native.sum()),numpy_column("majority_confidence"),numpy_column("majority_delta"))),
            curve_points=curves_for_d)
        close(results,risk_expected[d],f"Exp B risk/{d}")
        overall = {event:calibration(scored,event) for event in ("gain","harm")}
        by_branch = {branch:{event:calibration([r for r in scored if r["branch"]==branch],event) for event in ("gain","harm")} for branch in ("CTA","EBC")}
        close(dict(overall=overall,by_branch=by_branch),cal_expected[d],f"Exp B calibration/{d}")
        curves+=len(curves_for_d)
        calibrations+=6
    return dict(risk_coverage_curve_points=curves,calibration_panels=calibrations)


def replay_fallback(folder, ssot):
    target = ssot["stage2_eq3"]
    results = 0
    for record in load(folder/"exp_c_per_question.json"):
        d = record["dataset"]
        arms, proposals = record["arms"],record["proposals"]
        originals = {r["question_id"]:r["accepted"] for r in arms["original_max"]}
        summary = dict(top10_membership_changed=sum(r["top10_membership_changed"] for r in proposals.values()),
            top5_membership_changed=sum(r["top5_membership_changed"] for r in proposals.values()),
            ordered_top5_changed=sum(r["ordered_top5_changed"] for r in proposals.values()),
            pure_reorder_B_empty=sum(not r["top10_membership_changed"] and r["top10_order_changed"] for r in proposals.values()),
            original_fallback_rejected=sum(not originals[q] and r["top10_order_changed"] for q,r in proposals.items()))
        close(dict(counts=summary,fractions={k:v/len(proposals) for k,v in summary.items()},n=len(proposals)),target["rank_only_stats"][d],f"Exp C proposals/{d}")
        for arm, rows in arms.items():
            paired=[(r["reader_f1"],b["reader_f1"]) for r,b in zip(rows,arms["sag"],strict=True) if r["reader_f1"] is not None and b["reader_f1"] is not None]
            values=dict(n=len(rows),acceptance_rate=mean(r["accepted"] for r in rows),r5=mean(r["r5"] for r in rows),
                c5=mean(r["c5"] for r in rows),reader_cached_n=len(paired),reader_f1_on_cache_hits=mean(a for a,_ in paired) if paired else None,
                reader_f1_delta_on_paired_cache_hits=mean(a-b for a,b in paired) if paired else None)
            close(values,target["four_rules_test_metrics"][d][arm],f"Exp C/{d}/{arm}")
            results+=1
    return results


def replay_dense(folder, ssot):
    expected = ssot["stage2_dense_only"]["dense_only"]
    for d, result in expected.items():
        rows=load(folder/f"exp_d_dense_only_{d}.json")
        complete=sum(r["pool_complete"] for r in rows)
        gap=sum(r["visibility_gap"] for r in rows)
        actual=dict(n=len(rows),metrics=average([r["metrics"] for r in rows],result["metrics"]),pool_complete=complete,
                    visibility_gap_count=gap,visibility_gap_fraction=gap/len(rows),visibility_gap_given_complete_fraction=gap/complete if complete else None)
        close(actual,result,f"Exp D dense-only/{d}")
    return len(expected)


def verify_reader_assets(repo, downloads):
    audit=load(repo/"reference/mistral_format_audit.json")
    meta=load(repo/"reference/open_reader_meta_and_check.json")
    def source(name):
        rel = f"data/mistral/{name}"
        local = repo/rel
        return local if local.is_file() else downloads/rel
    seen={}
    sag=Counter()
    with source("open_reader_caches.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r=json.loads(line)
            key=reader_key(r)
            close(key,r["cache_key"],"Mistral cache key")
            reason=r["finish_reason"]
            close(seen.setdefault(key,reason),reason,"cached finish reason")
            if r["split"]=="test" and r["arm"]=="sag":
                missing=not re.search(r"answer:",r["generated_text"],re.I)
                sag.update({"total":1,"missing_frozen_marker":int(missing),"missing_frozen_marker_and_length":int(missing and reason=="length")})
    close(Counter(seen.values()),audit["distinct_generations"]["finish_reasons"],"Mistral finish inventory")
    close(dict(sag),{k:audit["sag_test"]["total"][k] for k in sag},"SAG format inventory")
    with source("open_reader_check100.jsonl").open(encoding="utf-8") as stream:
        checks=[json.loads(line) for line in stream]
    close(len(checks),100,"Mistral consistency requests")
    close(mean(r["original"]["generated_text"]==r["repeat"]["generated_text"] for r in checks),
          meta["exact_text_consistency"],"Mistral exact text consistency")
    close(mean(r["original_em"]==r["repeat_em"] for r in meta["per_question_consistency"]),meta["em_consistency"],"Frozen EM consistency")
    with source("supplement_frozen_unrun_requests.jsonl").open(encoding="utf-8") as stream:
        pending={reader_key(r) for line in stream for r in (json.loads(line),)}
    close(len(pending),950,"frozen pending requests")
    if pending & seen.keys():
        raise ValueError("Pending supplemental requests already appear in frozen Mistral cache")
    return dict(distinct_generations=len(seen),consistency_requests=len(checks),supplemental_pending=len(pending))


def run(reference):
    ssot=load(reference/"master_ssot_metrics.json")
    folder=reference/"appendix_evidence"
    result=replay_risk(folder,ssot)
    result["fallback_rule_dataset_rows"]=replay_fallback(folder,ssot)
    result["dense_only_dataset_rows"]=replay_dense(folder,ssot)
    return result

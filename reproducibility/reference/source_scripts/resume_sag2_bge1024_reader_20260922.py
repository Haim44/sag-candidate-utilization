#!/usr/bin/env python3
"""Bounded BGE-1024 Reader recovery without editing any frozen artifact.

Default only materializes verified frozen caches.  With --execute, reuse successful frozen predictions and
request only missing, changed Top-5 contexts.  The first call can be capped at
one for a service smoke test; subsequent calls resume the same output safely.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_sag2_a4_bge_reader as frozen_reader
from scripts import plan_sag2_a4_bge_reader as frozen_plan

SRC = ROOT / "output/audits/sag2_remaining_audit_20260922_v1/BGE1024"
OUT = ROOT / "output/audits/sag2_bge1024_reader_recovery_20260922_v1"
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")


def rows(path: Path) -> list[dict]:
    return frozen_reader.read_jsonl(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    frozen_reader.write_json(path, value)


def finalize() -> dict:
    from scripts import analyze_sag2_candidate_utilization_gap as gap
    from scripts.score_cape_fullrank_h0_three_datasets_retrieval import holm, paired

    results = {}
    per_question = []
    pvalues = {"f1": [], "em": []}
    source_hashes = {}
    for dataset in DATASETS:
        manifest, new = prepare(dataset)
        if len(new) != 200:
            raise RuntimeError(f"{dataset}: only {len(new)}/200 Reader results; no full-test statistics")
        old_path = frozen_plan.BASE / "reader_run" / dataset / "predictions.jsonl"
        old = {str(r["id"]): r for r in rows(old_path) if not r.get("provider_failure") and not r.get("error")}
        if len(old) != 200 or set(old) != set(new):
            raise RuntimeError(f"{dataset}: frozen BGE512 Reader pairing incomplete")
        manifest_ids = {str(r["id"]) for r in manifest}
        if set(new) != manifest_ids:
            raise RuntimeError(f"{dataset}: BGE1024 IDs differ from frozen manifest")
        evaluator = gap.score_factory(dataset)
        scored = []
        for row in manifest:
            qid = str(row["id"])
            if new[qid]["question"] != old[qid]["question"] or new[qid]["question"] != row["question"]:
                raise RuntimeError(f"{dataset}/{qid}: question mismatch")
            if new[qid]["ordered_event_ids"] != row["ordered_event_ids"]:
                raise RuntimeError(f"{dataset}/{qid}: new Reader context mismatch")
            if row["provider_call_required"]:
                if new[qid].get("source") != "NEW_BGE1024_CONTEXT_PROVIDER":
                    raise RuntimeError(f"{dataset}/{qid}: changed context lacks new Reader answer")
            elif new[qid]["answer"] != old[qid]["answer"]:
                raise RuntimeError(f"{dataset}/{qid}: exact-context cache differs from BGE512")
            a = evaluator(old[qid]["answer"], qid)
            b = evaluator(new[qid]["answer"], qid)
            scored.append({"dataset": dataset, "id": qid, "question": row["question"],
                           "bge512_em": a["em"], "bge1024_em": b["em"],
                           "bge512_f1": a["f1"], "bge1024_f1": b["f1"],
                           "changed_context": bool(row["provider_call_required"])})
        per_question.extend(scored)
        result = {"paired_N": 200, "new_context_N": sum(r["changed_context"] for r in scored),
                  "means_pct": {arm: {metric: 100 * sum(r[f"{arm}_{metric}"] for r in scored) / 200
                                       for metric in ("em", "f1")} for arm in ("bge512", "bge1024")}}
        for metric in ("f1", "em"):
            stat = paired([r[f"bge1024_{metric}"] - r[f"bge512_{metric}"] for r in scored],
                          [r["question"] for r in scored], f"bge1024-recovery-20260922|{dataset}|{metric}")
            result[metric] = stat
            pvalues[metric].append((dataset, stat["paired_randomization_p_two_sided"]))
        results[dataset] = result
        for path in (SRC / "reader_plan" / f"{dataset}_manifest.jsonl",
                     SRC / "reader_run" / dataset / "predictions.jsonl", old_path,
                     OUT / "reader_run" / dataset / "predictions.jsonl"):
            source_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = sha(path)
        attempts = OUT / "reader_run" / dataset / "provider_attempts.jsonl"
        if attempts.exists():
            attempt_rows = rows(attempts)
            if len(attempt_rows) != result["new_context_N"] or any(r.get("status") != "SUCCESS" for r in attempt_rows):
                raise RuntimeError(f"{dataset}: provider attempt count/status does not match changed contexts")
            source_hashes[str(attempts.relative_to(ROOT)).replace("\\", "/")] = sha(attempts)
    adjusted = {metric: holm(pvalues[metric]) for metric in ("f1", "em")}
    for metric in ("f1", "em"):
        for dataset in DATASETS:
            results[dataset][metric]["holm_adjusted_p_3"] = adjusted[metric][dataset]
    final = {"status": "COMPLETE_READER_SENSITIVITY_200_EACH", "reader_model_alias": frozen_reader.MODEL,
             "endpoint": "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
             "hosted_snapshot": "unavailable", "comparison": "BGE1024 minus BGE512",
             "bootstrap_draws": 10000, "holm_families": "F1: three datasets; EM: separate three datasets",
             "results": results, "new_provider_success_N": sum(r["new_context_N"] for r in results.values()),
             "source_sha256": source_hashes}
    write_json(OUT / "FINAL_READER_RESULTS.json", final)
    csv_path = OUT / "bge1024_reader_sensitivity.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["dataset", "metric", "paired_N", "bge512_pct", "bge1024_pct", "delta_pp", "ci95_low_pp", "ci95_high_pp", "raw_p", "holm_p_3", "wins", "losses", "ties"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset in DATASETS:
            result = results[dataset]
            for metric in ("f1", "em"):
                stat = result[metric]
                writer.writerow({"dataset": dataset, "metric": metric, "paired_N": 200,
                                 "bge512_pct": result["means_pct"]["bge512"][metric],
                                 "bge1024_pct": result["means_pct"]["bge1024"][metric],
                                 "delta_pp": stat["mean_delta_pp"],
                                 "ci95_low_pp": stat["bootstrap_95_ci_pp"][0],
                                 "ci95_high_pp": stat["bootstrap_95_ci_pp"][1],
                                 "raw_p": stat["paired_randomization_p_two_sided"],
                                 "holm_p_3": stat["holm_adjusted_p_3"], **stat["wlt"]})
    with (OUT / "reader_per_question.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in per_question:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    lines = ["# BGE-v2-m3 512→1024 Reader 敏感性（恢复完成）", "",
             "固定checkpoint、候选池、排序规则和Reader协议。检索长度变化仅在Top5上下文改变时触发新的Reader请求；历史缓存答案不改写。",
             "", "|数据集|指标|512|1024|Δpp|95%配对CI pp|raw p|Holm p（三项）|N|",
             "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for dataset in DATASETS:
        result = results[dataset]
        for metric in ("f1", "em"):
            stat = result[metric]
            lines.append(f"|{dataset}|{metric.upper()}|{result['means_pct']['bge512'][metric]:.3f}|{result['means_pct']['bge1024'][metric]:.3f}|{stat['mean_delta_pp']:+.3f}|[{stat['bootstrap_95_ci_pp'][0]:.3f}, {stat['bootstrap_95_ci_pp'][1]:.3f}]|{stat['paired_randomization_p_two_sided']:.6f}|{stat['holm_adjusted_p_3']:.6f}|200|")
    lines += ["", "三数据集共77个新上下文请求均成功；原有523条精确上下文缓存复用。F1与EM各自构成三项Holm比较族，配对Bootstrap重复10000次，同题文本按簇重采样。", "",
              "服务端权重snapshot及tokenizer revision仍不可追溯；只验证了同一endpoint、模型别名、提示模板与推理参数，因此不宣称托管后端二进制版本完全一致。历史403记录保留。", "",
              "逐题结果、来源SHA256、请求记录与完整统计见本目录。无重新训练、无阈值调整、无旧预测覆盖。"]
    (OUT / "REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_paths = [OUT / "FINAL_READER_RESULTS.json", csv_path, OUT / "reader_per_question.jsonl", OUT / "REPORT_ZH.md"]
    output_paths.extend((OUT / "reader_run" / dataset / "predictions.jsonl") for dataset in DATASETS)
    output_paths.extend((OUT / "reader_run" / dataset / "provider_attempts.jsonl") for dataset in ("2wikimultihopqa", "hotpotqa"))
    write_json(OUT / "output_sha256.json", {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in output_paths})
    return final


def prepare(dataset: str) -> tuple[list[dict], dict[str, dict]]:
    manifest_path = SRC / "reader_plan" / f"{dataset}_manifest.jsonl"
    source_path = SRC / "reader_run" / dataset / "predictions.jsonl"
    manifest = rows(manifest_path)
    assert len(manifest) == len({str(r["id"]) for r in manifest}) == 200
    by_id = {str(r["id"]): r for r in manifest}
    source = {str(r["id"]): r for r in rows(source_path) if not r.get("provider_failure") and not r.get("error")}
    assert set(source) <= set(by_id)
    assert all(not by_id[qid]["provider_call_required"] for qid in source)
    assert sum(r["provider_call_required"] for r in manifest) == {"2wikimultihopqa": 75, "musique": 0, "hotpotqa": 2}[dataset]
    output_path = OUT / "reader_run" / dataset / "predictions.jsonl"
    output = {str(r["id"]): r for r in rows(output_path)}
    assert len(output) == len(rows(output_path))
    assert set(output) <= set(by_id)
    for qid, item in source.items():
        if qid not in output:
            frozen_reader.append_jsonl(output_path, item)
            output[qid] = item
        else:
            assert output[qid]["answer"] == item["answer"]
    write_json(OUT / "reader_run" / dataset / "source_manifest.json", {
        "source_manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "source_manifest_sha256": sha(manifest_path),
        "source_predictions": str(source_path.relative_to(ROOT)).replace("\\", "/"),
        "source_predictions_sha256": sha(source_path),
        "frozen_successful_reuse_N": len(source),
        "new_required_N": sum(r["provider_call_required"] for r in manifest),
    })
    return manifest, output


async def run(dataset: str, max_new: int) -> dict:
    from pipeline.core.ai.factory import close_all_clients, create_llm_client
    from pipeline.core.config import get_settings
    from scripts.run_paired_end_to_end_qa import build_qa_messages, extract_answer
    from scripts.sag2_local_official_trajectory import READER_MAX_TOKENS, provider_accounting
    from scripts.sag2_provider_request_cache import CachedLLMClient

    manifest, output = prepare(dataset)
    settings = get_settings()
    expected_base = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    if (settings.llm_model != frozen_reader.MODEL or settings.llm_base_url != expected_base
            or settings.llm_enable_think or not math.isclose(settings.llm_top_p, 1.0)
            or not settings.llm_api_key):
        raise RuntimeError("Reader endpoint/model/settings do not match the frozen protocol")
    missing = [r for r in manifest if str(r["id"]) not in output]
    if any(not r["provider_call_required"] for r in missing):
        raise RuntimeError("an exact-context frozen cache row is unexpectedly missing")
    if not missing or max_new == 0:
        return {"dataset": dataset, "paired_N": len(output), "remaining_N": len(missing), "new_calls_this_run": 0}
    attempts = OUT / "reader_run" / dataset / "provider_attempts.jsonl"
    base = await create_llm_client(scenario="general", model_config={"model": frozen_reader.MODEL, "temperature": 0.0, "top_p": 1.0, "with_retry": False})
    client = CachedLLMClient(
        base, attempt_log=attempts, credential_slot="user_supplied_20260922",
        namespace=f"sag2-a4-bge-reader-{dataset}-20260918",
        model_config={"model": frozen_reader.MODEL, "temperature": 0.0, "top_p": 1.0,
                      "max_tokens": READER_MAX_TOKENS, "enable_thinking": False,
                      "prompt_protocol": "sag-paper-e2e-qa-v1"},
        accepted_finish_reasons=("stop",),
    )
    calls = successes = 0
    stop_reason = None
    try:
        for row in missing[:max_new]:
            rendered = [frozen_reader.provider_safe_text(str(x["text"])) for x in row["contexts"]]
            passages = [f"{x['title']}\n{text}" for x, (text, _) in zip(row["contexts"], rendered)]
            calls += 1
            try:
                response = await client.chat(build_qa_messages(str(row["question"]), passages),
                                             temperature=0.0, max_tokens=READER_MAX_TOKENS,
                                             seed=frozen_reader.SEED)
                if response.model != frozen_reader.MODEL:
                    raise RuntimeError("Reader response model alias changed")
                answer = extract_answer(response.content).strip()
                if not answer:
                    raise RuntimeError("empty answer")
            except Exception as exc:
                message = str(exc)
                stop_reason = "STOP_403" if "403" in message or "AccessDenied.Unpurchased" in message else f"STOP_{type(exc).__name__}"
                break
            item = {"id": row["id"], "dataset": dataset, "question_index": row["question_index"],
                    "question": row["question"], "answer": answer, "source": "NEW_BGE1024_CONTEXT_PROVIDER",
                    "ordered_event_ids": row["ordered_event_ids"],
                    "request_fingerprint_sha256": row["request_fingerprint_sha256"],
                    "provider_text_sanitized": any(changed for _, changed in rendered),
                    "provider_failure": False, "error": None}
            frozen_reader.append_jsonl(OUT / "reader_run" / dataset / "predictions.jsonl", item)
            output[str(row["id"])] = item
            successes += 1
    finally:
        await client.close()
        await base.close()
        await close_all_clients()
    result = {"dataset": dataset, "paired_N": len(output), "remaining_N": 200 - len(output),
              "new_calls_this_run": calls, "new_successes_this_run": successes,
              "stop_reason": stop_reason, "provider_accounting": provider_accounting(attempts),
              "hosted_snapshot": "unavailable"}
    write_json(OUT / "reader_run" / dataset / "status.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        print(json.dumps(finalize(), ensure_ascii=False, sort_keys=True), flush=True)
        return
    if args.max_new < 0 or args.max_new > 77:
        parser.error("--max-new must be in [0, 77]")
    datasets = (args.dataset,) if args.dataset else DATASETS
    if args.execute and not args.dataset:
        parser.error("--execute requires --dataset")
    for dataset in datasets:
        if args.execute:
            result = asyncio.run(run(dataset, args.max_new))
        else:
            manifest, output = prepare(dataset)
            result = {"dataset": dataset, "paired_N": len(output),
                      "remaining_N": len(manifest) - len(output), "new_calls_this_run": 0}
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

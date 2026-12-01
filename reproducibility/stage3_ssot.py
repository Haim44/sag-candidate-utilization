"""Assemble the Stage 3 result archive after verified cloud return and CPU evaluation."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from shutil import copy2, copytree
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from stage3_cloud_contract import SEEDS, lines, load, write_json
from stage3_transfer import inventory, sha, verify


RANK_METRICS = ("r1", "r2", "r5", "r10", "c5", "c10")
CPU_ARMS = ("sag_original", "cape", "cape_without_trajectory", "rank_svm_13", "random_forest_13", "ranknet_13")
GPU_ARMS = ("sag", "frozen_bge", "cape", "lambdamart", "lora_mean", "fusion")
LORA_ARMS = tuple(f"lora_{seed}" for seed in SEEDS)


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(field for row in rows for field in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: format(v, ".12f") if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def arm_means(rows, metrics):
    rows = tuple(rows)
    return {m: mean(r[m] for r in rows) for m in metrics}


def paired(values, groups, seed):
    labels = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    indices = np.array([labels[g] for g in groups])
    sums, sizes = np.bincount(indices, weights=values), np.bincount(indices)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(sizes), (10_000, len(sizes)))
    bootstrap = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    observed = abs(sum(values))
    nonzero = sums[abs(sums) > 1e-12]
    n = len(nonzero)
    exact = n <= 20
    draws = (1 << n) if exact else 100_000
    hits = 0
    for start in range(0, draws, 4096):
        stop = min(start+4096, draws)
        if exact:
            signs = ((np.arange(start, stop)[:, None] >> np.arange(n)) & 1)*2-1
        else:
            signs = rng.integers(0, 2, (stop-start, n), dtype=np.int8)*2-1
        hits += int((abs(signs @ nonzero) >= observed-1e-12).sum())
    return dict(delta=float(np.mean(values)), ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                p_raw=(hits if exact else hits+1)/(draws if exact else draws+1), n=len(values), clusters=len(sizes),
                randomization_draws=draws, bootstrap_draws=10000, p_method="exact" if exact else "monte_carlo", seed=seed)


def family(name, inputs, groups, contrasts, metrics):
    tests = []
    for dataset, dataset_rows in inputs.items():
        ids = list(groups[dataset])
        for treatment, reference in contrasts:
            for metric in metrics:
                diff = [dataset_rows[q][treatment][metric]-dataset_rows[q][reference][metric] for q in ids]
                stats = paired(diff, list(groups[dataset].values()), SEEDS[0]+len(tests))
                tests.append(dict(family=name, dataset=dataset, treatment=treatment, reference=reference, metric=metric,
                    treatment_mean=mean(dataset_rows[q][treatment][metric] for q in ids),
                    reference_mean=mean(dataset_rows[q][reference][metric] for q in ids), **stats))
    running = 0.
    for i, row in enumerate(sorted(tests, key=lambda r: r["p_raw"])):
        running = max(running, min(1., row["p_raw"]*(len(tests)-i)))
        row["p_holm"] = running
    return tests


def compare_to_anchors(arms, sag, cape):
    return [(cape, sag), *((a, b) for a in arms if a not in (sag, cape) for b in (sag, cape))]


def add_seed_mean(arms, metrics):
    arms["lora_mean"] = {m: mean(arms[seed][m] for seed in LORA_ARMS) for m in metrics}


def run(args):
    migration, cloud, result = args.migration, args.cloud_return, args.results
    verify(cloud, cloud / "CLOUD_RETURN_SHA256.json")
    refs, inputs = migration / "reference", migration / "inputs"
    out = args.archive.parent / args.archive.stem
    out.mkdir(parents=True, exist_ok=False)
    from audit_stage3_raw_return import audit
    write_json(out / "cloud_asset_contract_audit.json", audit(inputs, cloud))
    split = load(inputs / "clean_split_manifest.json")["splits"]
    groups, cpu, gpu, secondary, exp_a = {}, {}, {}, {}, {}
    for dataset, memberships in split.items():
        questions = {q["question_id"]: q for q in lines(inputs / dataset / "questions.jsonl")}
        test = memberships["test"]
        groups[dataset] = {q: questions[q]["group"] for q in test}
        assert len(set(groups[dataset].values())) == (199 if dataset == "musique" else 200)
        r2 = {r["question_id"]: r["metrics"] for r in load(refs / f"{dataset}_cpu_round2.json")}
        a = {r["question_id"]: r["metrics"] for r in load(refs / f"exp_a_{dataset}_per_question.json")}
        cpu[dataset] = {q: {arm: (a[q] if arm == "cape_without_trajectory" else r2[q])[arm] for arm in CPU_ARMS}
                        for q in test}
        gpu[dataset] = {q: dict(sag=a[q]["sag_original"], cape=a[q]["cape"]) for q in test}
        from stage3_rank import metrics
        for row in lines(inputs / dataset / "reader_known_inputs.jsonl"):
            if row["arm"] == "frozen_bge":
                qid = row["question_id"]
                gpu[dataset][qid]["frozen_bge"] = metrics(questions[qid], row["ordered_top10_ids"])
        for arm in ("lambdamart", "fusion", *LORA_ARMS):
            rows = load(cloud / dataset / f"retrieval_{arm}.json")["per_question"]
            assert {r["question_id"] for r in rows} == set(test)
            for row in rows:
                gpu[dataset][row["question_id"]][arm] = {k: row[k] for k in RANK_METRICS}
        for q in test:
            add_seed_mean(gpu[dataset][q], RANK_METRICS)
        if dataset != "hotpotqa":
            rows = load(refs / f"exp_d_multipath_{dataset}_test.json")
            secondary[dataset] = {r["question_id"]: {m: r[m] for m in ("l0", "cape_lite")} for r in rows}
        arms = {arm: arm_means((row[arm] for row in gpu[dataset].values()), RANK_METRICS)
                for arm in (*GPU_ARMS, *LORA_ARMS)}
        cpu_benchmark = load(refs / "exp_a_cpu_baselines.json")
        timings = [load(cloud / dataset / f"main_training_{seed}.json") for seed in SEEDS]
        upstream = cpu_benchmark["per_dataset"][dataset]["end_to_end_with_trajectories"]
        cpu_score = cpu_benchmark["per_dataset"][dataset]["scoring_only_cpu"]
        baseline_upstream = upstream["cape"]["mean"] - cpu_score["cape"]["mean"]
        exp_a[dataset] = dict(retrieval_metrics=arms,
            lora_seed_sd={k: stdev(arms[a][k] for a in LORA_ARMS) for k in RANK_METRICS},
            tuning_budget_comparison=dict(
                cape=cpu_benchmark["per_dataset"][dataset]["selection"]["cape"],
                lambdamart=load(cloud / dataset / "lambdamart_selection.json"),
                fusion=load(cloud / dataset / "fusion_selection.json"),
                lora_main=timings, lora_oof=[load(cloud / dataset / f"fold_{k}.json") for k in range(3)]),
            latency_ms_per_query=dict(scoring_only_cpu=cpu_score | {
                "frozen_bge": cpu_benchmark["frozen_bge_scoring_only_cpu_ms_per_query"][dataset]},
                scoring_only_gpu={f"lora_{r['seed']}": r["mean_score_latency_ms"] for r in timings},
                end_to_end_with_trajectories=upstream | {
                    f"lora_{r['seed']}": baseline_upstream+r["mean_score_latency_ms"] for r in timings}))

    reader = load(result / "open_reader_test_metrics_per_question.json")
    for rows in reader.values():
        for arms in rows.values():
            add_seed_mean(arms, ("em", "f1"))
    answer_source = load(result / "open_reader_answer_layer_per_question.json")
    answer = {d: {qid: {} for qid in groups[d]} for d in split}
    for d, arms in answer_source.items():
        for arm, rows in arms.items():
            for row in rows:
                answer[d][row["question_id"]][arm] = row
    tests = {
        "cpu_retrieval_six_arms": family("cpu_retrieval_six_arms", cpu, groups, compare_to_anchors(CPU_ARMS, "sag_original", "cape"), RANK_METRICS),
        "gpu_retrieval_six_arms": family("gpu_retrieval_six_arms", gpu, groups, compare_to_anchors(GPU_ARMS, "sag", "cape"), RANK_METRICS),
        "mistral_reader": family("mistral_reader", reader, groups, compare_to_anchors(GPU_ARMS, "sag", "cape"), ("em", "f1")),
        "mistral_answer_layer": family("mistral_answer_layer", answer, groups, [(a, "sag") for a in ("majority", "cta", "ebc", "joint")] + [("joint", "majority")], ("em", "f1")),
        "mistral_cascade": family("mistral_cascade", answer, groups, [("cape_joint", a) for a in ("sag", "cape", "joint")], ("em", "f1")),
        "exp_d_second_backbone": family("exp_d_second_backbone", secondary, groups, [("cape_lite", "l0")], RANK_METRICS),
    }
    reader_table = {d: {a: arm_means((r[a] for r in rows.values()), ("em", "f1"))
                        for a in (*GPU_ARMS, *LORA_ARMS)} for d, rows in reader.items()}
    for values in reader_table.values():
        values["lora_seed_sd"] = {m: stdev(values[a][m] for a in LORA_ARMS) for m in ("em", "f1")}
    meta = load(result / "open_reader_meta_and_check.json")
    assert meta["em_consistency_status"] == "complete"
    gate = load(cloud / "smoke_gate.json")
    if gate["status"] != "pass":
        raise ValueError("GPU smoketest not passed")
    time_extension = cloud / "rtx3090_time_authorization.json"
    execution = dict(smoke_gate=gate, elapsed_gpu_seconds=float((cloud / "total_gpu_session_seconds.txt").read_text()))
    extension_note = ""
    if time_extension.is_file():
        assert gate["authority_record_sha256"] == sha(time_extension)
        execution["time_extension"] = load(time_extension)
        execution["initial_smoke_gate"] = load(cloud / "smoke_gate_before_time_authorization.json")
        execution["recheck_without_extension"] = load(cloud / "smoke_gate_recheck_original.json")
        assert gate["unmodified_recheck_sha256"] == sha(cloud / "smoke_gate_recheck_original.json")
        extension_note = ("The measured GPU was an AutoDL RTX 3090. The author extended the original "
                          "6.5-hour budget after the functional smoke passed. The original gate and "
                          "authorization are preserved in `stage3_execution_metadata.json`.\n\n")
    env_versions = {}
    for name in ("lora", "vllm"):
        freeze = cloud / f"env_{name}_pip_freeze.txt"
        env_versions[name] = [line for line in freeze.read_text(encoding="utf-8").splitlines()
                              if line.lower().startswith(("torch==", "transformers==", "peft==", "vllm==", "lightgbm=="))]
    execution["environment_versions"] = env_versions
    recovery = cloud / "fusion_interface_repair.json"
    if recovery.is_file():
        execution["fusion_interface_recovery"] = load(recovery)
        extension_note += ("The initial run stopped after the nine main and nine OOF LoRA fits. "
                           "The fusion arm then resumed with an explicit fourteen-feature interface, using "
                           "the preserved score files and the same HGB model settings and validation grid. "
                           "The execution duration excludes the interruption.\n\n")
    write_json(out / "stage3_execution_metadata.json", execution)
    historical_registry = load(refs / "original_table_s1_registry.json")
    assert historical_registry["family_count"] == 13 and historical_registry["test_count"] == 87
    answer_layer = load(result / "open_reader_answer_layer.json")
    write_json(out / "master_ssot_metrics.json", dict(version_metadata=meta, execution=execution,
        unified_reader_main_table=reader_table, new_reader_answer_layer=answer_layer,
        holm_families_registry=dict(original_table_s1=historical_registry, revision=tests),
        stage2_risk_and_calibration={n: load(refs / f"{n}.json") for n in ("exp_b_risk_coverage", "exp_b_calibration")},
        stage2_eq3=load(refs / "exp_c_fallback_ablation.json"), stage2_dense_only=load(refs / "exp_d_dense_only.json"),
        stage2_second_backbone=load(refs / "exp_d_local_multipath.json"),
        cloud_return_manifest_sha256=sha(cloud / "CLOUD_RETURN_SHA256.json")))
    write_json(out / "exp_a_lora_bge_results.json", dict(per_dataset=exp_a,
        downsampling_config=load(refs / "lora_sampling_preflight.json"), split=load(inputs / "clean_split_manifest.json")["counts"]))
    csv_file(out / "exp_a_lora_per_question.csv", [dict(dataset=d, question_id=q, arm=a, **m)
        for d, rows in gpu.items() for q, arms in rows.items() for a, m in arms.items()])
    tables = out / "master_tables_csv"
    copy2(refs / "original_tables_recheck.csv", out / "original_tables_recheck.csv")
    csv_file(tables / "cpu_retrieval_arm_metrics.csv", [
        dict(dataset=d, arm=a, n=len(rows), **arm_means((r[a] for r in rows.values()), RANK_METRICS))
        for d, rows in cpu.items() for a in CPU_ARMS])
    csv_file(tables / "gpu_retrieval_arm_metrics.csv", [
        dict(dataset=d, arm=a, n=len(groups[d]), **r["retrieval_metrics"][a],
             **({f"{m}_seed_sd": v for m, v in r["lora_seed_sd"].items()} if a == "lora_mean" else {}))
        for d, r in exp_a.items() for a in (*GPU_ARMS, *LORA_ARMS)])
    csv_file(tables / "mistral_reader_arm_metrics.csv", [
        dict(dataset=d, arm=a, n=len(groups[d]), **r[a],
             **({f"{m}_seed_sd": v for m, v in r["lora_seed_sd"].items()} if a == "lora_mean" else {}))
        for d, r in reader_table.items() for a in (*GPU_ARMS, *LORA_ARMS)])
    csv_file(tables / "mistral_answer_layer_arm_metrics.csv", [
        dict(dataset=d, arm=a, **r) for d, arms in answer_layer["results"].items() for a, r in arms.items()])
    for name, rows in tests.items():
        csv_file(tables / f"{name}.csv", [r | {"ci95_low": r["ci95"][0], "ci95_high": r["ci95"][1],
            "delta_pp_3dp": f"{r['delta']*100:.3f}"} for r in rows])
    csv_file(tables / "original_table_s1.csv", [dict(zip(historical_registry["heading"], r, strict=True))
                                                  for r in historical_registry["rows"]])
    for name in ("open_reader_meta_and_check.json", "open_reader_answer_layer.json",
                 "open_reader_test_metrics_per_question.json", "open_reader_answer_layer_per_question.json"):
        copy2(result / name, out / name)
    copy2(refs / "exp_c_hotpotqa_per_question.json", out)
    copytree(refs / "exp_b_figures", out / "exp_b_figures")
    (out / "stage3_execution_log.md").write_text(
        f"# Access-2026-50095 Stage 3\n\nGPU record\n\n```\n{(cloud/'gpu.csv').read_text(encoding='utf-8')}\n```\n\n"
        f"Total session seconds before return {float((cloud/'total_gpu_session_seconds.txt').read_text()):.3f}.\n\n"
        f"Smoke-gate estimated hours {gate['projected_hours']:.6f}.\n\n"
        f"{extension_note}"
        f"Environment packages\n\n- env_lora `{'`, `'.join(env_versions['lora'])}`\n"
        f"- env_vllm `{'`, `'.join(env_versions['vllm'])}`\n\n"
        f"Reader {meta['repo_id']} at {meta['commit_sha']}, tokenizer SHA-256 {meta['tokenizer_sha256']}, "
        f"vLLM {meta['vllm_version']}. The authenticated cloud-return manifest covers both environment freezes, "
        "all GPU logs, scores, checkpoints and generation caches.\n", encoding="utf-8")
    write_json(out / "MANIFEST_SHA256.json", dict(files=inventory(out, (p for p in out.rglob("*") if p.is_file()))))
    temporary = args.archive.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(out).as_posix())
    if temporary.stat().st_size >= 20_000_000:
        raise ValueError("Stage 3 reporting ZIP is over the 20 MB limit")
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Stage 3 reporting ZIP failed integrity check")
    temporary.replace(args.archive)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--migration", required=True, type=Path)
    parser.add_argument("--cloud-return", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    run(parser.parse_args())

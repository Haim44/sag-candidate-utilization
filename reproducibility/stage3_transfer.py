"""Hash checks and clock budget for the Stage 3 cloud run and return transfer."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path
from collections import Counter

from stage3_cloud_contract import SEEDS, lines, load, write_json


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root, files):
    return {p.relative_to(root).as_posix(): dict(size_bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)}


def verify(root, path):
    files = load(path)["files"]
    for name, metadata in files.items():
        file = root / name
        if not file.is_file() or file.stat().st_size != metadata["size_bytes"] or sha(file) != metadata["sha256"]:
            raise ValueError(f"missing or changed asset: {name}")
    print(f"Verified {len(files)} files", flush=True)


def estimate(source, output, rtx3080=False):
    lora = load(output / "lora_smoke.json")
    reader = load(output / "reader_smoke.json")
    plan = load(source / "lora_config.json")
    elapsed_smoke = float((output / "smoke_wallclock_seconds.txt").read_text(encoding="ascii"))
    expected_gpu = "3080" if rtx3080 else "4090"
    assert expected_gpu in lora["gpu"] and expected_gpu in reader["gpu"] and reader["samples"] == 5
    totals = Counter()
    for dataset in load(source / "clean_split_manifest.json")["splits"]:
        directory = source / dataset
        questions = lines(directory / "questions.jsonl")
        pairs = lines(directory / "lora_train_pairs.jsonl")
        train_counts = Counter(r["question_id"] for r in pairs)
        candidate_counts = Counter()
        for q in questions:
            candidate_counts[q["split"]] += len(q["candidates"])
        main_epochs = len(SEEDS)*plan["main"]["epochs"]
        totals["fresh_bge_pairs"] += len(lines(directory / "missing_bge_pairs.jsonl"))
        totals["lora_fit_passes"] += main_epochs*len(pairs)
        totals["lora_score_passes"] += (main_epochs+len(SEEDS))*candidate_counts["validation"] + len(SEEDS)*candidate_counts["test"]
        for fold in load(directory / "oof_folds.json"):
            epochs = plan["oof"]["epochs"]
            totals["lora_fit_passes"] += epochs * sum(train_counts[q] for q in fold["fit"])
            totals["lora_score_passes"] += epochs * sum(train_counts[q] for q in fold["early"])
            totals["lora_score_passes"] += candidate_counts["validation"] + candidate_counts["test"]
        totals["lora_score_passes"] += candidate_counts["train"]
    assert totals["fresh_bge_pairs"] == 168_263
    seconds = dict(smoke=elapsed_smoke,
        bge_backfill=totals["fresh_bge_pairs"]/lora["frozen_pairs_per_second"],
        lora_fit=totals["lora_fit_passes"]/lora["train_pairs_per_second"],
        lora_scoring=totals["lora_score_passes"]/lora["score_pairs_per_second"],
        reader_8192_cap=reader["elapsed_seconds"]*(7197+100)/5 + reader["load_seconds"],
        cpu_fits_reloads_and_transfer_reserve=45*60)
    projected = sum(seconds.values())/3600
    passed = rtx3080 or (projected <= 6.5 and elapsed_smoke <= 300)
    write_json(output / "smoke_gate.json", dict(status="pass" if passed else "pause", counts=dict(totals),
        estimate_seconds=seconds, projected_hours=projected, threshold_hours=None if rtx3080 else 6.5,
        hardware_profile="windows_rtx3080" if rtx3080 else "rtx4090",
        estimation_basis="Measured five-item Reader batch with no cache-hit credit, max fitting epochs, and measured BGE smoke batch rates. CPU fits, reloads and transfer use a 45-minute planning allowance."))
    print(f"Stage 3 smoke gate {'PASS' if passed else 'PAUSE'}: projected {projected:.3f} h", flush=True)
    if not passed:
        raise SystemExit(2)


def seal_return(source, output):
    meta = load(output / "open_reader_meta_and_check.json")
    assert meta["sag_count"] == 2997 and meta["consistency_n"] == 100 and meta["requested_rows"] == 7197
    answers = lines(output / "open_reader_caches.jsonl")
    checks = lines(output / "open_reader_check100.jsonl")
    assert len(answers) == 7197 and len(checks) == 100
    assert all(isinstance(row["answer"], str) and isinstance(row["generated_text"], str) for row in answers)
    assert load(output / "lora_completed.json")["main_runs"] == load(output / "lora_completed.json")["oof_runs"] == 9
    split = load(source / "clean_split_manifest.json")["splits"]
    for dataset in split:
        directory = output / dataset
        for label in ("lambdamart", "fusion"):
            assert len(load(directory / f"{label}_selection.json")["validation_grid"]) == 20
        required = ["fusion_hgb.joblib", "lambdamart_13_bge.txt", "frozen_bge_backfill.jsonl", "oof_train.jsonl",
                    "oof_validation_three_fold_mean.jsonl", "oof_test_three_fold_mean.jsonl"]
        required += [f"{name}/adapter_model.safetensors" for name in
                     [*(f"seed_{seed}" for seed in SEEDS), *(f"oof_adapter_{k}" for k in range(3))]]
        assert all((directory / name).stat().st_size > 0 for name in required)
    manifest = output / "CLOUD_RETURN_SHA256.json"
    write_json(manifest, dict(files=inventory(output, (p for p in output.rglob("*") if p.is_file() and p != manifest))))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("verify", "estimate", "seal-return", "verify-return"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rtx3080", action="store_true")
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.input, args.input / "CLOUD_INPUT_SHA256.json")
    elif args.mode == "estimate":
        estimate(args.input, args.output, args.rtx3080)
    elif args.mode == "seal-return":
        seal_return(args.input, args.output)
    else:
        verify(args.input, args.input / "CLOUD_RETURN_SHA256.json")

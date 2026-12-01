"""Run Stage 3's CUDA workloads in env_lora. The launcher owns the GPU gate."""
from argparse import ArgumentParser
from collections import defaultdict
import gc
from itertools import islice
from pathlib import Path
from statistics import mean
import sys
import time

from stage3_cloud_contract import BGE, BGE_SHA, SEEDS, fold_average, lines, load, write_json
from stage3_env_lora import batches, fit, key, save_scores, scores, tokens


def inventory(data):
    documents = load(data / "documents.json")
    questions = lines(data / "questions.jsonl")
    by_id = {q["question_id"]: q for q in questions}

    def hydrate(row):
        question = by_id[row["question_id"]]
        doc = documents[row["doc_id"]]
        title, text = doc["title"].strip(), doc["text"].strip()
        return row | dict(question=question["question"], passage=f"{title}\n{text}" if title else text)

    return questions, hydrate


def candidate_rows(dataset, questions, hydrate, split):
    return [hydrate(dict(dataset=dataset, question_id=q["question_id"], doc_id=doc, label=label))
            for q in questions if q["split"] == split for doc, label in q["labels"].items()]


def smoke(source, target, tokenizer, base, config, worst_case_padding=False):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    _, hydrate = inventory(source)
    train = [hydrate(row) for row in islice(lines(source / "lora_train_pairs.jsonl"), 160)]
    train.sort(key=lambda r: len(r["passage"]), reverse=True)
    batch = train[:config["batch_size"]]
    rank = config["rank"]
    raw = base()
    torch.cuda.reset_peak_memory_stats()
    longest = batch[:4]
    scores(raw, tokenizer, longest, 4, mixed_precision=False)
    start = time.perf_counter()
    scores(raw, tokenizer, longest, 4, mixed_precision=False)
    elapsed_frozen = time.perf_counter() - start
    scores(raw, tokenizer, batch, config["batch_size"])
    start = time.perf_counter()
    scores(raw, tokenizer, batch, config["batch_size"])
    elapsed_score = time.perf_counter() - start
    model = get_peft_model(raw, LoraConfig(task_type=TaskType.SEQ_CLS, r=rank, lora_alpha=2*rank,
        lora_dropout=config["dropout"], target_modules=["query", "value"], bias="none"))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
        lr=config["learning_rate"], weight_decay=config["weight_decay"])
    label = torch.tensor([r["label"] for r in batch], device="cuda", dtype=torch.float32)
    prepared = (tokenizer([(r["question"], r["passage"]) for r in batch], padding="max_length",
                          max_length=512, truncation=True, return_tensors="pt").to("cuda")
                if worst_case_padding else tokens(tokenizer, batch))
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(**prepared).logits.flatten().float(), label)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    elapsed_train = time.perf_counter() - start
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite LoRA smoke loss")
    write_json(target / "lora_smoke.json", dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        cuda=torch.version.cuda, revision=BGE_SHA, config=config, loss=float(loss.detach()),
        max_allocated_bytes=torch.cuda.max_memory_allocated(), batch_pairs=len(batch),
        smoke_batch_token_length=prepared["input_ids"].shape[1],
        train_pairs_per_second=len(batch)/elapsed_train, score_pairs_per_second=len(batch)/elapsed_score,
        frozen_pairs_per_second=len(longest)/elapsed_frozen))


def timed_scores(model, tokenizer, rows, inference_batch=32):
    import torch

    groups = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)
    result, durations = {}, {}
    scores(model, tokenizer, rows[:inference_batch], inference_batch)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for qid, group in groups.items():
            elapsed_ms = 0.
            for batch in batches(group, inference_batch):
                inputs = tokens(tokenizer, batch)
                started, finished = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                started.record()
                output = model(**inputs).logits
                finished.record()
                finished.synchronize()
                elapsed_ms += started.elapsed_time(finished)
                result.update((key(r), z) for r, z in zip(batch, output.float().flatten().tolist(), strict=True))
            durations[qid] = elapsed_ms
    return result, durations


def lora(source, target, tokenizer, base, plan, inference_batch=32):
    import torch

    dataset = source.name
    questions, hydrate = inventory(source)
    train = [hydrate(row) for row in lines(source / "lora_train_pairs.jsonl")]
    fit_ids = {q["question_id"] for q in questions if q["split"] == "train"}
    assert {r["question_id"] for r in train} <= fit_ids
    valid = candidate_rows(dataset, questions, hydrate, "validation")
    test = candidate_rows(dataset, questions, hydrate, "test")
    full_train = candidate_rows(dataset, questions, hydrate, "train")
    main_config, oof_config = plan["main"], plan["oof"]
    for seed in SEEDS:
        model, stats = fit(base, tokenizer, train, valid, main_config, seed)
        model.save_pretrained(target / f"seed_{seed}")
        save_scores(target / f"main_validation_{seed}.jsonl", scores(model, tokenizer, valid, inference_batch))
        prediction, timings = timed_scores(model, tokenizer, test, inference_batch)
        save_scores(target / f"main_test_{seed}.jsonl", prediction)
        write_json(target / f"main_training_{seed}.json", dict(config=main_config, seed=seed,
            score_latency_ms_by_query=timings, mean_score_latency_ms=mean(timings.values()),
            fit_pairs=len(train), early_stopping_pairs=len(valid), inference_batch_size=inference_batch, **stats))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    predictions, validation_predictions, test_predictions = {}, [], []
    for idx, fold in enumerate(load(source / "oof_folds.json")):
        fit_set, early, holdout = (set(fold[k]) for k in ("fit", "early", "holdout"))
        assert fit_set | early | holdout == fit_ids and not (fit_set & early or fit_set & holdout or early & holdout)
        fit_rows = [r for r in train if r["question_id"] in fit_set]
        early_rows = [r for r in train if r["question_id"] in early]
        model, stats = fit(base, tokenizer, fit_rows, early_rows, oof_config, SEEDS[0])
        model.save_pretrained(target / f"oof_adapter_{idx}")
        held = scores(model, tokenizer, [r for r in full_train if r["question_id"] in holdout], inference_batch)
        assert held.keys().isdisjoint(predictions.keys())
        predictions.update(held)
        val_score = scores(model, tokenizer, valid, inference_batch)
        test_score = scores(model, tokenizer, test, inference_batch)
        validation_predictions.append(val_score)
        test_predictions.append(test_score)
        for name, values in (("train_holdout", held), ("validation", val_score), ("test", test_score)):
            save_scores(target / f"oof_{idx}_{name}.jsonl", values)
        write_json(target / f"fold_{idx}.json", dict(config=oof_config, seed=SEEDS[0], membership=fold,
            fit_pairs=len(fit_rows), early_stopping_pairs=len(early_rows), **stats))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert predictions.keys() == {key(r) for r in full_train}
    save_scores(target / "oof_train.jsonl", predictions)
    save_scores(target / "oof_validation_three_fold_mean.jsonl", fold_average(validation_predictions))
    save_scores(target / "oof_test_three_fold_mean.jsonl", fold_average(test_predictions))


def main(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    expected_gpu = "3080" if args.rtx3080 else "4090"
    if Path(sys.prefix).name != "env_lora" or not torch.cuda.is_available() or expected_gpu not in torch.cuda.get_device_name():
        raise RuntimeError(f"expected the isolated env_lora environment on RTX {expected_gpu}")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 support is required by the frozen LoRA protocol")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def base():
        model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True).to("cuda")
        if args.rtx3080 and args.mode in ("lora", "smoke"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model

    plan = load(args.input / "lora_config.json")
    dirs = [args.input / d for d in load(args.input / "clean_split_manifest.json")["splits"]]
    if args.mode == "smoke":
        smoke(dirs[0], args.output, tokenizer, base, plan["main"], worst_case_padding=args.rtx3080)
    elif args.mode == "frozen":
        model = base().float()
        counts = {}
        for source in dirs:
            _, hydrate = inventory(source)
            rows = [hydrate(r) for r in lines(source / "missing_bge_pairs.jsonl")]
            rows.sort(key=lambda r: len(r["question"]) + len(r["passage"]))
            assert all(r["split"] in ("train", "validation") for r in rows)
            values = scores(model, tokenizer, rows, 4, mixed_precision=False)
            save_scores(args.output / source.name / "frozen_bge_backfill.jsonl", values)
            counts[source.name] = len(values)
        assert sum(counts.values()) == 168_263
        write_json(args.output / "frozen_bge_backfill_completed.json", dict(revision=BGE_SHA, counts=counts,
            max_length=512, batch_size=4, precision="float32"))
    else:
        for source in dirs:
            lora(source, args.output / source.name, tokenizer, base, plan, 8 if args.rtx3080 else 32)
        write_json(args.output / "lora_completed.json", dict(main_runs=9, oof_runs=9, revision=BGE_SHA,
            gpu=torch.cuda.get_device_name(), native_bf16=True, gradient_checkpointing=bool(args.rtx3080)))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "frozen", "lora"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rtx3080", action="store_true")
    main(parser.parse_args())

"""Run the pinned Mistral Reader in env_vllm, with ordered-prompt cache keys."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
from itertools import islice
import os
from pathlib import Path
import random
import re
import sys
import time

from stage3_cloud_contract import READER, READER_SHA, group_reader_inputs, lines, load, reader_key, write_json, write_lines


EXTRA_ARMS = ("lambdamart", "lora_20260905", "lora_20260906", "lora_20260907", "fusion")


def parse_answer(text):
    return re.split(r"answer:", text, flags=re.IGNORECASE)[-1].strip()


def requests(source, output, smoke):
    manifest = load(source / "clean_split_manifest.json")
    known, extra = [], []
    for dataset, split in manifest["splits"].items():
        rows = lines(source / dataset / "reader_known_inputs.jsonl")
        expected = {(s, qid, arm) for s, qids in split.items() for qid in qids
                    for arm in (("sag", "cape", "frozen_bge") if s == "test" else ("sag",))}
        actual = {(r["split"], r["question_id"], r["arm"]) for r in rows if r["dataset"] == dataset}
        assert actual == expected and len(rows) == len(expected)
        known.extend(rows)
        if not smoke:
            for arm in EXTRA_ARMS:
                dynamic = lines(output / dataset / f"reader_{arm}.jsonl")
                assert len(dynamic) == 200 and {r["question_id"] for r in dynamic} == set(split["test"])
                assert all(r["dataset"] == dataset and r["arm"] == arm and r["split"] == "test" for r in dynamic)
                extra.extend(dynamic)
    assert sum(r["arm"] == "sag" for r in known) == 2997
    skip_keys = {(r["dataset"], r["question_id"]) for r in manifest["skipped"]}
    assert all((r["dataset"], r["question_id"]) not in skip_keys for r in known + extra)
    sag = [r for r in known if r["arm"] == "sag"]
    if smoke:
        longest = sorted(sag, key=lambda r: len(r["prompt"]), reverse=True)[:5]
        return longest, [], manifest["skipped"]
    return sag, [r for r in known if r["arm"] != "sag"] + extra, manifest["skipped"]


def generation(engine, params, tokenizer, entries, cap, smoke=False):
    rendered = [tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                add_generation_prompt=True) for _, r in entries]
    counts = [len(tokens) for tokens in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
    if any(n + params.max_tokens > cap for n in counts):
        raise ValueError(f"full prompt exceeds the frozen context cap: max input tokens {max(counts)}")
    results = engine.generate(rendered, params, use_tqdm=False)
    rows = {}
    for (fingerprint, row), result, n in zip(entries, results, counts, strict=True):
        attempt = result.outputs[0]
        text = attempt.text
        answer = parse_answer(text)
        if smoke and (not answer or attempt.finish_reason == "length"):
            raise ValueError(f"empty or length-capped Reader output for {row['dataset']}/{row['question_id']}/{row['arm']}")
        rows[fingerprint] = dict(cache_key=fingerprint, generated_text=text, answer=answer,
                                 input_tokens=n, output_tokens=len(attempt.token_ids), finish_reason=attempt.finish_reason,
                                 empty_parsed_answer=not answer)
    return rows


def main(args):
    if args.rtx3080:
        # vLLM 0.10.2 V1 CPU offload requires UVA/pinned host memory. V0 in
        # eager mode supports ordinary CPU RAM, including WSL2.
        os.environ["VLLM_USE_V1"] = "0"
    import torch
    from vllm import LLM, SamplingParams, __version__

    expected_gpu = "3080" if args.rtx3080 else "4090"
    if (Path(sys.prefix).name != "env_vllm" or not torch.cuda.is_available()
            or expected_gpu not in torch.cuda.get_device_name() or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError(f"expected env_vllm on RTX {expected_gpu} with native BF16")
    reader_engine = dict(cpu_offload_gb=8., swap_space=0, max_num_seqs=8, max_num_batched_tokens=8192) if args.rtx3080 else {}
    settings = load(args.input / "reader_protocol.json")
    tokenizer_digest = hashlib.sha256((args.model / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer_digest != settings["tokenizer_sha256"]:
        raise ValueError("Mistral tokenizer SHA-256 drift")
    sag, counterfactual, skipped = requests(args.input, args.output, args.smoke)
    max_context = settings["max_model_len"]
    stamp = time.monotonic()
    engine = LLM(model=str(args.model), tokenizer=str(args.model), dtype="bfloat16", enforce_eager=True,
                 gpu_memory_utilization=.9, max_model_len=max_context, tensor_parallel_size=1, **reader_engine)
    load_seconds = time.monotonic() - stamp
    params = SamplingParams(**{name: settings[name] for name in ("temperature", "top_p", "max_tokens", "seed")})
    tokenizer = engine.get_tokenizer()
    base_metadata = dict(repo_id=READER, commit_sha=READER_SHA, tokenizer_sha256=tokenizer_digest, vllm_version=__version__,
                         torch_version=torch.__version__, cuda_version=torch.version.cuda, settings=settings,
                         dtype="bfloat16", gpu_memory_utilization=.9, enforce_eager=True, load_seconds=load_seconds,
                         hardware_profile="windows_rtx3080" if args.rtx3080 else "rtx4090",
                         vllm_engine="v0" if args.rtx3080 else "automatic", engine_options=reader_engine)
    if args.smoke:
        start = time.monotonic()
        values = generation(engine, params, tokenizer, [(reader_key(r), r) for r in sag], max_context, smoke=True)
        elapsed = time.monotonic() - start
        free, total = torch.cuda.mem_get_info()
        write_json(args.output / "reader_smoke.json", base_metadata | dict(gpu=torch.cuda.get_device_name(),
            samples=len(values), elapsed_seconds=elapsed, free_vram_bytes=free, total_vram_bytes=total))
        write_lines(args.output / "reader_smoke_outputs.jsonl", values.values())
        return
    cache = {}
    shards = args.output / "reader_shards"
    for path in sorted(shards.glob("batch_*.jsonl")):
        for row in lines(path):
            if row["cache_key"] in cache:
                raise ValueError(f"duplicate generation cache key in {path}")
            cache[row["cache_key"]] = row
    groups = group_reader_inputs(sag + counterfactual)
    assert cache.keys() <= groups.keys()
    queued = ((k, rows[0]) for k, rows in groups.items() if k not in cache)
    while batch := list(islice(queued, 64)):
        values = generation(engine, params, tokenizer, batch, max_context)
        write_lines(shards / f"batch_{len(cache):05d}.jsonl", values.values())
        cache.update(values)
        print(f"Reader {len(cache)}/{len(groups)} distinct requests", flush=True)
    assert cache.keys() == groups.keys()
    check = random.Random(settings["seed"]).sample([r for r in sag if r["split"] == "test"], 100)
    repeat = generation(engine, params, tokenizer, [(reader_key(r), r) for r in check], max_context)
    checks = [dict(dataset=row["dataset"], question_id=row["question_id"], original=cache[key], repeat=repeat[key],
                  text_equal=cache[key]["generated_text"] == repeat[key]["generated_text"])
              for row in check for key in (reader_key(row),)]
    write_lines(args.output / "open_reader_check100.jsonl", checks)
    write_lines(args.output / "open_reader_caches.jsonl", (row | cache[key] for key, rows in groups.items() for row in rows))
    sizes, hits = Counter(), Counter()
    for rows in groups.values():
        for index, row in enumerate(rows):
            sizes[row["arm"]] += 1
            hits[row["arm"]] += int(index != 0)
    write_json(args.output / "open_reader_meta_and_check.json", base_metadata | dict(
        sag_count=len(sag), skipped=skipped, test_rows_by_arm=dict(Counter(r["arm"] for r in sag+counterfactual if r["split"] == "test")),
        distinct_finish_reasons=dict(Counter(row["finish_reason"] for row in cache.values())),
        distinct_empty_parsed_answers=sum(row["empty_parsed_answer"] for row in cache.values()),
        requested_rows=len(sag)+len(counterfactual), distinct_ordered_top5_generations=len(groups),
        reused_rows=len(sag)+len(counterfactual)-len(groups), consistency_n=len(checks),
        exact_text_consistency=sum(r["text_equal"] for r in checks)/len(checks),
        cache_by_arm={a: dict(requested=n, reused=hits[a], hit_rate=hits[a]/n) for a, n in sizes.items()},
        elapsed_seconds=time.monotonic()-stamp, em_consistency_status="pending_local_evaluation"))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rtx3080", action="store_true")
    main(parser.parse_args())

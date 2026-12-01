"""Verify and materialize Stage 3's local, read-only inputs before renting GPU time."""
from argparse import ArgumentParser
from collections import Counter
from itertools import chain as concatenate
from pathlib import Path
from shutil import copy2
from statistics import mean
import math
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

STAGE3 = Path(__file__).resolve().parent
BASE = STAGE3.parent
STAGE2 = BASE / "01_stage2_offline_cpu"
REPLAY = STAGE2 / "local_replay"
SUPPORT = BASE / "phase0_replay_support"
sys.path[:0] = [str(STAGE2 / "scripts"), str(SUPPORT), str(BASE.parent)]

from run_phase0 import BGE, BGE_SHA, chain, load_data, normalized_question, sha
from scripts.run_paired_end_to_end_qa import QA_SYSTEM_PROMPT, build_qa_messages
from scripts.sag2_cape_exact_document_adapter import normalize_chunk
from stage3_cloud_contract import SEEDS, lines, load, split_oof, write_json, write_lines


SKIPS = {
    "musique": {q: "excluded_leakage_clean_split" for q in ("musique:15", "musique:67")},
    "hotpotqa": {"5a7558425542992db9473647": "skipped_upstream_empty_context"},
}
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
TOKENIZER_SHA = "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49"
EXPECTED_TRAIN = dict(zip(DATASETS, (600, 598, 599), strict=True))
EXPECTED_CAPE = dict(zip(DATASETS, (0.91875, 0.8470833333333333, 0.975), strict=True))
SAMPLE_CLASSES = {"positive_ids": 1, "hard_negative_ids": 0, "random_negative_ids": 0}


def prepare_dataset(dataset, data, ids, out):
    cache_path = BGE / "rankings" / f"{dataset}.jsonl"
    cache_meta = load(BGE / f"ranking_run_summary_{dataset}.json")
    assert cache_meta["revision"] == BGE_SHA and cache_meta["max_length"] == 512
    assert sha(cache_path) == cache_meta["datasets"][dataset]["ranking_sha256"]
    bge = {row["id"]: row for row in lines(cache_path)}
    test_rows = lines(REPLAY / f"lora_sample_plan_{dataset}.jsonl")
    samples = {r["question_id"]: r for r in test_rows}
    assert len(samples) == len(test_rows) == len(ids["train"]) and samples.keys() == set(ids["train"])
    rank_path = REPLAY / f"exp_a_{dataset}_per_question.json"
    rankings = {r["question_id"]: r for r in load(rank_path)}
    assert rankings.keys() == bge.keys() == set(ids["test"])
    assert math.isclose(mean(r["metrics"]["cape"]["r5"] for r in rankings.values()), EXPECTED_CAPE[dataset], abs_tol=1e-12)
    historical_inputs = {r["id"]: r for r in load(chain.CAPE / "03_reader_inputs" / f"{dataset}.json")["records"]}
    reader_documents = {
        doc: {"title": row["title"], "text": normalize_chunk(row["title"], row["text"]) if dataset != "hotpotqa" else row["text"]}
        for doc, row in data["documents"].items()
    }

    questions, pair_plan, missing, frozen, reader = [], [], [], [], []
    document_ids = set()
    for split, qids in ids.items():
        for qid in qids:
            feature = data["features"][qid]
            question = feature["question"]
            original = feature["original_top10"]
            candidates = feature["runtime_candidates"]
            doc_ids = [c["document_id"] for c in candidates]
            gold = data["gold"][qid]
            labels = {doc: int(feature["document_keys"][doc] in gold) for doc in doc_ids}
            assert len(doc_ids) == len(labels) and len(original) == len(set(original)) == 10
            assert set(original) <= labels.keys()
            assert all(len(c["features"]) == 13 for c in candidates)
            document_ids.update(doc_ids)
            questions.append(dict(question_id=qid, question=question, group=normalized_question(question),
                                  split=split, original_top10=original, candidates=candidates,
                                  document_keys=feature["document_keys"], gold_document_keys=sorted(gold), labels=labels))
            existing = {s["event_id"]: float(s["score"]) for s in bge.get(qid, {}).get("scores", [])
                        if math.isfinite(float(s["score"]))}
            assert existing.keys() <= labels.keys()
            for doc in doc_ids:
                identifier = dict(dataset=dataset, question_id=qid, doc_id=doc, split=split)
                if doc in existing:
                    frozen.append(dict(**identifier, score=existing[doc]))
                else:
                    assert split in ("train", "validation")
                    missing.append(identifier)
            if split == "train":
                sample = samples[qid]
                assert sample["seed"] == SEEDS[0]
                expected_positive = {doc for doc in doc_ids if labels[doc]}
                assert set(sample["positive_ids"]) == expected_positive
                assert sample["target_hard"] == len(expected_positive) and sample["target_random"] == 7 * len(expected_positive)
                drawn = list(concatenate.from_iterable(sample[k] for k in SAMPLE_CLASSES))
                assert len(drawn) == len(set(drawn))
                for cls, label in SAMPLE_CLASSES.items():
                    for doc in sample[cls]:
                        assert labels[doc] == label
                        pair_plan.append(dict(dataset=dataset, question_id=qid, doc_id=doc, label=label, sample_class=cls))

            arms = {"sag": original}
            if split == "test":
                assert rankings[qid]["rankings"]["sag_original"] == original
                assert set(bge[qid]["bge_top10"]) <= labels.keys()
                saved = historical_inputs[qid]
                assert saved["original_event_ids"] == original[:5]
                assert [reader_documents[doc] for doc in original[:5]] == [
                    {k: item[k] for k in ("title", "text")} for item in saved["original_contexts"]]
                arms.update(cape=rankings[qid]["rankings"]["cape"], frozen_bge=bge[qid]["bge_top10"])
            for arm, order in arms.items():
                reader.append(reader_row(dataset, question, qid, split, arm, order, reader_documents))

    documents = {doc: {k: data["documents"][doc][k] for k in ("title", "text")} for doc in sorted(document_ids)}
    for doc, item in documents.items():
        normalized = reader_documents[doc]["text"]
        if normalized != item["text"]:
            item["reader_text"] = normalized
    groups = {r["question_id"]: r["group"] for r in questions if r["split"] == "train"}
    if dataset == "musique":
        assert len({r["group"] for r in questions if r["split"] == "test"}) == 199
    folds = split_oof(ids["train"], groups, SEEDS[0])
    for fold in folds:
        fit, early, holdout = ({groups[q] for q in fold[k]} for k in ("fit", "early", "holdout"))
        assert not (fit & early or fit & holdout or early & holdout)

    directory = out / dataset
    write_json(directory / "documents.json", documents)
    for name, rows in (("questions", questions), ("lora_train_pairs", pair_plan), ("missing_bge_pairs", missing),
                       ("frozen_bge_available", frozen), ("reader_known_inputs", reader)):
        write_lines(directory / f"{name}.jsonl", rows)
    write_json(directory / "oof_folds.json", folds)
    print(dataset, len(questions), len(missing), len(pair_plan), flush=True)
    return dict(counts={k: len(v) for k, v in ids.items()}, missing_bge_pairs=len(missing),
                lora_pairs=len(pair_plan), candidate_pairs=len(missing)+len(frozen),
                reader_expected_known_rows=len(reader), oof=[{k: len(v) for k, v in f.items()} for f in folds],
                cape_test_r5=EXPECTED_CAPE[dataset], frozen_bge_source_sha256=sha(cache_path),
                cape_ranking_source_sha256=sha(rank_path))


def reader_row(dataset, question, qid, split, arm, order, documents):
    top5 = order[:5]
    assert len(set(top5)) == 5
    passages = [f"{documents[doc]['title']}\n{documents[doc]['text']}" for doc in top5]
    messages = build_qa_messages(question, passages)
    # The pinned Mistral template accepts user and assistant roles. The text
    # of the original SAG system instruction is carried in the user turn.
    prompt = "\n\n".join(m.content for m in messages)
    return dict(dataset=dataset, question_id=qid, split=split, arm=arm, ordered_top5_ids=top5,
                ordered_top10_ids=order[:10], prompt=prompt)


def local_reader_inputs(out, data, splits):
    for dataset, split in splits.items():
        records = []
        d = data[dataset]
        if dataset != "hotpotqa":
            runtime = {str(r["id"]): {str(c["event_id"]): c for c in r["candidates"]} for r in
                       chain.load(chain.ANS / f"001_inputs_v1/{dataset}/runtime_inputs.json")["records"]}
        for name, qids in split.items():
            for qid in qids:
                t, f = d["trajectories"][qid], d["features"][qid]
                answers = t["trajectory_answers"]
                ids = [[str(event) for event in view] for view in t["trajectory_event_ids"]]
                if dataset == "hotpotqa":
                    contexts = [list(view[:5]) for view in f["trajectory_contexts"]]
                    ids = [[str(doc["event_id"]) for doc in view] for view in contexts]
                else:
                    contexts = [[runtime[qid][event] for event in view[:5]] for view in ids]
                assert len(answers) == len(ids) == len(contexts) == 3
                records.append(dict(dataset=dataset, id=qid, split=name, question=f["question"],
                                    trajectory_answers=answers, trajectory_event_ids=ids,
                                    trajectory_contexts=contexts, gold_answers=d["labels"][qid]))
        write_lines(out / f"{dataset}_local_reader_inputs.jsonl", records)


def original_table_s1(path):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as submission:
        document = ET.fromstring(submission.read("word/document.xml"))
    tables = []
    for table in document.findall("w:body/w:tbl", ns):
        rows = [["".join(t.text or "" for t in c.findall(".//w:t", ns)) for c in r.findall("w:tc", ns)]
                for r in table.findall("w:tr", ns)]
        if rows and rows[0] == ["Comparison family", "Comparison", "No. of tests", "Bootstrap", "Holm"]:
            tables.append(rows)
    assert len(tables) == 1
    header, *rows = tables[0]
    assert len(rows) == 13 and sum(int(row[2]) for row in rows) == 87
    write_json(STAGE3 / "original_table_s1_registry.json", dict(
        manuscript=path.name, manuscript_sha256=sha(path), family_count=13, test_count=87,
        heading=header, rows=rows))


def main(manuscript):
    out = STAGE3 / "local_replay" / "cloud_inputs"
    original = load(STAGE2 / "clean_split_manifest.json")
    split = original["splits"]
    data = load_data()
    removed = []
    for dataset in DATASETS:
        for qid, reason in SKIPS.get(dataset, {}).items():
            assert qid in data[dataset]["splits"]["train"]
            if dataset == "hotpotqa":
                assert qid not in data[dataset]["features"]
                split[dataset]["train"].remove(qid)
            else:
                assert qid not in split[dataset]["train"]
            removed.append(dict(dataset=dataset, question_id=qid, split="train", reason=reason))
        assert [len(split[dataset][k]) for k in ("train", "validation", "test")] == [EXPECTED_TRAIN[dataset], 200, 200]
        assert len(set(concatenate.from_iterable(split[dataset].values()))) == EXPECTED_TRAIN[dataset] + 400
    assert sha(SUPPORT / "mistral_tokenizer.json") == TOKENIZER_SHA
    result = {d: prepare_dataset(d, data[d], split[d], out) for d in DATASETS}
    assert sum(r["missing_bge_pairs"] for r in result.values()) == 168_263
    assert sum(r["lora_pairs"] for r in result.values()) == 34_758
    assert sum(sum(r["counts"].values()) for r in result.values()) == 2_997
    write_json(out / "clean_split_manifest.json", original | {"counts": {d: r["counts"] for d, r in result.items()}, "skipped": removed})
    train_config = dict(rank=8, dropout=0.05, learning_rate=2e-5, weight_decay=0.01, batch_size=8, patience=1)
    write_json(out / "lora_config.json", dict(seeds=SEEDS, main=train_config | {"epochs": 2},
        oof=train_config | {"epochs": 1}, basis="Rank 8 is within the permitted 8/16 range. Epoch caps match the Stage 2 duration-sizing scenario. Single fixed configuration per run preserves the 9 main and 9 OOF fits."))
    write_json(out / "reader_protocol.json", dict(system=QA_SYSTEM_PROMPT, protocol="sag-paper-e2e-qa-v1",
        tokenizer_sha256=TOKENIZER_SHA, max_model_len=8192, max_tokens=128, temperature=0, top_p=1,
        seed=SEEDS[0], system_message_placement="prefix in Mistral user turn"))
    local_reader_inputs(STAGE3 / "local_replay" / "cpu_inputs", data, split)
    source = STAGE2 / "exp_b_figures"
    destination = STAGE3 / "exp_b_figures"
    destination.mkdir(exist_ok=True)
    figures = sorted(f for f in source.iterdir() if f.suffix in (".png", ".pdf"))
    assert len(figures) == 12
    for figure in figures:
        copy2(figure, destination / figure.name)
        assert sha(figure) == sha(destination / figure.name)
    exp_c, = [row for row in load(REPLAY / "exp_c_per_question.json") if row["dataset"] == "hotpotqa"]
    assert len(exp_c["proposals"]) == 200
    write_json(STAGE3 / "exp_c_hotpotqa_per_question.json", exp_c)
    assert load(STAGE3 / "exp_c_hotpotqa_per_question.json") == exp_c
    original_table_s1(manuscript)
    write_json(STAGE3 / "stage3_local_input_audit.json", dict(
        status="local_inputs_verified_gpu_pending", datasets=result, skipped=removed, provider_inference_calls=0,
        reader_sag_questions=2997, reader_tokenizer_sha256=TOKENIZER_SHA, high_resolution_figure_count=len(figures),
        exp_c_hotpotqa_source_sha256=sha(REPLAY / "exp_c_per_question.json"),
        cloud_inputs_sha256={p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--manuscript", type=Path, required=True)
    main(parser.parse_args().manuscript)

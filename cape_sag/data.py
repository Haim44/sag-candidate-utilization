"""Raw input validation, question identities, and corpus preparation."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")
HOT_POT_FIXES = {
    "Let Freedom Ring: Winning the War of Liberty over Liberalism",
    "Napoleon Leading the Army Over the Alps (Kehinde Wiley)",
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def sample_id(dataset, index, sample):
    return str(sample["_id"]) if dataset == "hotpotqa" else f"{dataset}:{index}"


def prepare(work):
    manifest = read(ROOT / "data/input_manifest.json")
    split = read(ROOT / "configs/splits.json")
    raw_data = {}
    for name, entry in manifest["raw_data"].items():
        raw = gzip.decompress((ROOT / "data/raw" / f"{name}.gz").read_bytes())
        if len(raw) != entry["size_bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Raw input checksum mismatch: {name}")
        if len(json.loads(raw)) != entry["records"]:
            raise ValueError(f"Raw input row count mismatch: {name}")
        raw_data[name] = raw

    mappings = {}
    for dataset in DATASETS:
        samples = json.loads(raw_data[f"{dataset}.json"])
        mappings[dataset] = [
            {"question_index": index, "question_id": sample_id(dataset, index, row),
             "source_id": row.get("_id", row.get("id"))}
            for index, row in enumerate(samples, 1)
        ]
        combined = [qid for ids in split["splits"][dataset].values() for qid in ids]
        combined.extend(row["question_id"] for row in split["skipped"] if row["dataset"] == dataset)
        if len(combined) != len(set(combined)) or set(combined) != {r["question_id"] for r in mappings[dataset]}:
            raise ValueError(f"Split membership mismatch: {dataset}")
        for part, ids in split["splits"][dataset].items():
            if len(ids) != split["counts"][dataset][part]:
                raise ValueError(f"Split count mismatch: {dataset}/{part}")

    runtime = work / "sag"
    shutil.copytree(ROOT / "vendor/sag", runtime, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    tokenizer = runtime / "pipeline/modules/load/chunking/tokenizer/assets/tokenizer.json"
    compressed_tokenizer = tokenizer.with_suffix(".json.gz")
    tokenizer.write_bytes(gzip.decompress(compressed_tokenizer.read_bytes()))
    compressed_tokenizer.unlink()
    corpus_dir = runtime / "pipeline/evaluation/dataset"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for name, raw in raw_data.items():
        (work / "raw").mkdir(parents=True, exist_ok=True)
        (work / "raw" / name).write_bytes(raw)
        (corpus_dir / name).write_bytes(raw)

    hotpot = json.loads(raw_data["hotpotqa_corpus.json"])
    title_filled = []
    repaired = []
    for row in hotpot:
        if row["title"] not in HOT_POT_FIXES:
            continue
        if not row["text"].strip():
            row["text"] = row["title"]
            repaired.append(row["title"])
        if row["text"].strip() == row["title"]:
            title_filled.append(row["title"])
    if sorted(title_filled) != sorted(HOT_POT_FIXES):
        raise ValueError("HotpotQA empty-body input contract changed")
    if repaired:
        write(corpus_dir / "hotpotqa_corpus.json", hotpot)
    write(work / "question_mapping.json", mappings)
    write(work / "preparation.json", {
        "raw_files_verified": len(raw_data), "counts": split["counts"],
        "hotpotqa_title_filled_inputs": title_filled, "hotpotqa_repairs_applied": repaired,
    })
    return runtime

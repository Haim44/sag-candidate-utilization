"""Reproduce the SAG candidate-utilization pipeline from benchmark inputs."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from .data import DATASETS, prepare, read, write
from .ranking import rank


def runtime_command(runtime, *arguments):
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("Install uv and run uv sync --locked in the prepared SAG directory.")
    if not (runtime / ".env").is_file():
        raise SystemExit(f"Configure {runtime / '.env'} using .env.example before running SAG.")
    environment = dict(os.environ, PYTHONPATH=str(runtime), PYTHONUTF8="1")
    subprocess.run([uv, "run", "--locked", "python", *arguments], cwd=runtime, env=environment, check=True)


def retrieve(work, dataset, source, concurrency):
    runtime = work / "sag"
    destination = work / "runs" / dataset
    index_path = destination / "index.json"
    contract_path = destination / "retrieval_config.json"
    contract = {"source_config_id": source, "max_concurrency": concurrency, "strategy": "sag2", "top_k": 10}
    if contract_path.exists() and read(contract_path) != contract:
        raise ValueError("Retrieval settings changed. Use a fresh --work directory.")
    if index_path.exists() and read(index_path)["source_config_id"] != source:
        raise ValueError("A different SAG source was used here. Prepare a new --work directory.")
    if not index_path.exists():
        runtime_command(runtime, "-m", "scripts.export_cape_index", source, str(index_path))
    write(contract_path, contract)
    for view in range(1, 4):
        target = destination / f"trajectory_{view}"
        if (target / "search_results.json").is_file():
            continue
        runtime_command(
            runtime, "scripts/run_search_benchmark.py", "--dataset-name", dataset, "--strategy", "sag2",
            "--source-config-id", source, "--max-concurrency", str(concurrency),
            "--top-k", "10", "--sag2-rerank-top-k", "10", "--sag2-max-results", "10",
            "--output-dir", str(target),
        )
        if not (target / "search_results.json").is_file():
            raise RuntimeError(f"SAG did not write retrieval results: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Validate inputs and materialize a local SAG workspace")
    commands.add_parser("init", help="Initialize the local SAG SQL and Elasticsearch schemas")
    for command in ("ingest", "retrieve", "rank", "reader"):
        stage = commands.add_parser(command)
        stage.add_argument("dataset", choices=DATASETS)
        if command == "retrieve":
            stage.add_argument("--source", required=True, help="source_config_id reported by ingest")
            stage.add_argument("--concurrency", type=int, default=1)
        if command == "reader":
            stage.add_argument("--split", choices=("train", "validation", "test", "all"), default="test")
            stage.add_argument("--max-tokens", type=int)
            stage.add_argument("--qwen-no-thinking", action="store_true",
                               help="Send enable_thinking=false to Qwen-compatible servers")
    commands.add_parser("adopt", help="Fit and apply CTA/EBC using locally generated answers")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.command == "prepare":
        print(f"Verified raw inputs and clean splits. SAG runtime: {prepare(work)}")
        return
    if not (work / "preparation.json").is_file():
        parser.error("Run prepare first.")
    if args.command == "init":
        runtime_command(work / "sag", "scripts/init_database.py")
        runtime_command(work / "sag", "scripts/init_elasticsearch.py")
    elif args.command == "ingest":
        runtime_command(work / "sag", "scripts/run_upload.py", "--dataset", args.dataset)
    elif args.command == "retrieve":
        if args.concurrency < 1:
            parser.error("--concurrency must be positive")
        retrieve(work, args.dataset, args.source, args.concurrency)
    elif args.command == "rank":
        rank(work, args.dataset)
    elif args.command == "reader":
        from .reader import run

        run(work, args.dataset, args.split, args.max_tokens, args.qwen_no_thinking)
    elif args.command == "adopt":
        from .adoption import run

        run(work)


if __name__ == "__main__":
    main()

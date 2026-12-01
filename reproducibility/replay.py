"""Download a pinned GitHub Release asset and replay the frozen paper results."""

from argparse import ArgumentParser
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
MAX_RELEASE_ASSET = 2 * 1024**3


def descriptor(path):
    with path.open("rb") as stream:
        return dict(size_bytes=path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def fetch(asset, target, local, base_url):
    if local is not None:
        shutil.copyfile(local / asset["name"], target)
    else:
        with urlopen(f"{base_url}/{quote(asset['name'], safe='')}", timeout=60) as source, target.open("wb") as stream:
            remaining = asset["size_bytes"]
            while chunk := source.read(min(1024**2, remaining+1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError(f"Release asset exceeds locked size: {asset['name']}")
                stream.write(chunk)
    if descriptor(target) != {k: asset[k] for k in ("size_bytes", "sha256")}:
        raise ValueError(f"Release asset hash or size differs: {asset['name']}")


def extract(archive, asset, root):
    files = asset["members"]
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(files) or set(names) != files.keys():
            raise ValueError(f"Unexpected archive inventory in {archive.name}")
        for name, expected in files.items():
            path = PurePosixPath(name)
            if not path.parts or name != path.as_posix() or path.is_absolute() or any(part in {".", ".."} or ":" in part or "\\" in part for part in path.parts):
                raise ValueError(f"Unsafe archive member: {name}")
            destination = root.joinpath(*path.parts)
            if z.getinfo(name).file_size != expected["size_bytes"]:
                raise ValueError(f"Archive member size differs: {name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, destination.open("xb") as stream:
                shutil.copyfileobj(source, stream)
            if descriptor(destination) != expected:
                raise ValueError(f"Archive member hash differs: {name}")


def github_release(manifest):
    repo, tag = manifest.get("repository"), manifest.get("tag")
    if not repo or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not tag:
        raise ValueError("The distribution manifest needs the public repository and fixed Release tag")
    proc = subprocess.run(["git", "ls-remote", "--tags", f"https://github.com/{repo}.git", f"refs/tags/{tag}",
                           f"refs/tags/{tag}^{{}}"], check=True, capture_output=True, text=True)
    refs = {ref: digest for digest, ref in (line.split() for line in proc.stdout.splitlines())}
    tagged = refs.get(f"refs/tags/{tag}^{{}}", refs.get(f"refs/tags/{tag}"))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if tagged != head:
        raise ValueError(f"Clean checkout {head} does not match public tag {tag} ({tagged})")
    return f"https://github.com/{repo}/releases/download/{quote(tag, safe='')}", head


def restore_segmented(manifest, destination):
    """Restore losslessly compressed repository files and verify their original bytes."""
    for name, record in manifest.get("segmented_files", {}).items():
        path = PurePosixPath(name)
        if path.is_absolute() or any(part in {".",".."} for part in path.parts):
            raise ValueError(f"Unsafe restoration destination: {name}")
        output = destination.joinpath(*path.parts)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="access50095_gzip_") as scratch:
            compressed = Path(scratch)/"frozen.gz"
            with compressed.open("wb") as stream:
                for name in record["parts"]:
                    part = ROOT/name
                    if descriptor(part) != manifest["repository_inputs"][name]:
                        raise ValueError(f"Compressed part differs: {name}")
                    with part.open("rb") as source:
                        shutil.copyfileobj(source,stream)
            with gzip.open(compressed,"rb") as source, output.open("xb") as stream:
                shutil.copyfileobj(source,stream)
        if descriptor(output)!={k:record[k] for k in ("size_bytes","sha256")}:
            raise ValueError(f"Restored file differs: {output}")


def restore_shared_raw(manifest, destination):
    """Verify the project-level input copies used by the paper."""
    for logical_name, record in manifest["shared_raw_files"].items():
        logical = PurePosixPath(logical_name)
        path = PurePosixPath(record["repository_path"])
        if (logical.parts[:2] != ("data", "raw") or len(logical.parts) != 3
                or path != logical.with_suffix(".json.gz")):
            raise ValueError(f"Unexpected shared raw-data path: {logical_name}")
        source = ROOT.parent / path
        if descriptor(source) != record["gzip"]:
            raise ValueError(f"Compressed shared input differs: {source}")
        target = destination / logical
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(source, "rb") as compressed, target.open("xb") as stream:
            shutil.copyfileobj(compressed, stream)
        if descriptor(target) != {key: record[key] for key in ("size_bytes", "sha256")}:
            raise ValueError(f"Shared raw input differs: {logical_name}")


def verify_historical_files(repository, restored):
    import json

    inventory_path=repository/"reference/terminal_instruction_inventory.json"
    if not inventory_path.is_file():
        return None
    families=json.loads(inventory_path.read_bytes())["families"]
    result={}
    for name, record in families.items():
        local=repository/name
        path=local if local.is_file() else restored/name
        with path.open("rb") as stream:
            rows=sum(bool(line.strip()) for line in stream)
        if rows!=record["rows"]:
            raise ValueError(f"Historical row inventory differs: {name}")
        result[name]=rows
    return dict(files=len(families),rows=sum(result.values()),counts=result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, help="Read an exact copy of the Release assets for a local dry run")
    parser.add_argument("--report", type=Path, default=ROOT / "clean_replay_verification.json")
    parser.add_argument("--restore-data", type=Path, help="Restore segmented data to a new directory after verification")
    args = parser.parse_args()
    for option in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(option, "2")
    from replay_tables import run
    from replay_appendix import run as replay_appendix, verify_reader_assets

    manifest = json.loads((ROOT / "release_assets.json").read_bytes())
    if args.assets_dir is None:
        base_url, commit = github_release(manifest)
    else:
        base_url, commit = None, None
    for name, expected in manifest["repository_inputs"].items():
        if descriptor(ROOT / name) != expected:
            raise ValueError(f"Repository input differs: {name}")
    with TemporaryDirectory(prefix="access50095_replay_") as scratch:
        workspace = Path(scratch)
        verified = []
        for asset in manifest["assets"]:
            name = asset["name"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.zip", name) or not 0 < asset["size_bytes"] < MAX_RELEASE_ASSET:
                raise ValueError(f"Invalid Release asset metadata: {name}")
            archive = workspace / name
            fetch(asset, archive, args.assets_dir, base_url)
            extract(archive, asset, workspace)
            verified.append(name)
        restore_segmented(manifest,workspace)
        restore_shared_raw(manifest, workspace)
        local_rankings = ROOT / "reference" / "rankings"
        result = run(local_rankings if local_rankings.is_dir() else workspace / "inputs", ROOT / "reference")
        result["revision_appendices"] = replay_appendix(ROOT / "reference")
        terminal_audit=ROOT/"reference/mistral_format_audit.json"
        if terminal_audit.is_file():
            result["frozen_reader_assets"] = verify_reader_assets(ROOT, workspace)
        history=verify_historical_files(ROOT,workspace)
        if history:
            result["historical_evidence_verified"]=history
        if args.restore_data:
            args.restore_data.mkdir(parents=True,exist_ok=False)
            data = ROOT / "data"
            shutil.copytree(data,args.restore_data/"data")
            if (workspace/"data").is_dir():
                shutil.copytree(workspace/"data",args.restore_data/"data",dirs_exist_ok=True)
            for name in manifest.get("segmented_files",{}):
                if name.startswith("data/"):
                    continue
                path=args.restore_data/name
                path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(workspace/name,path)
    report = dict(status="PASS_LOCAL" if args.assets_dir else "PASS", asset_source="local_release_fixture" if args.assets_dir else "github_release",
                  commit=commit, models_trained=False, inference_performed=False, rescoring_performed=False,
                  verified_release_assets=verified, restored_repository_files=len(manifest.get("segmented_files",{})),
                  verified_shared_raw_files=len(manifest["shared_raw_files"]),
                  **result)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Report: {args.report.resolve()}", flush=True)


if __name__ == "__main__":
    main()

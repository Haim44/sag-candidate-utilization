# CAPE on SAG

Code-first reproduction of candidate-pool evidence reranking and risk-aware answer adoption for Access-2026-50095. The inputs are the three SAG benchmark question subsets, their base corpora, and the revision's exact clean splits. Extraction, indexing, retrieval, training, answer generation, and scoring create local files under `work/`.

Start with this repository to regenerate artifacts. For the published tables and exact replay from the authors' frozen experimental records, use the [Stage 4 evidence archive](https://github.com/Haim44/access-2026-50095-reproduction/releases/tag/access50095-stage4-20261201-v2).

## Requirements

- Python 3.11 or later, [uv](https://docs.astral.sh/uv/), and Docker Compose.
- An OpenAI-compatible chat endpoint and a BGE-large-en-v1.5 embedding endpoint for SAG. The benchmark used Qwen3.6-Flash for the SAG chat model and 1,024-dimensional BGE embeddings.
- An OpenAI-compatible chat endpoint for the optional Reader step. The caller supplies credentials and compute. Indexing and research-scale regeneration make model calls.

## 1. Prepare and validate

```bash
python -m pip install -r requirements.txt
python -m cape_sag prepare
python -m unittest discover -s tests
```

`prepare` validates all six raw files against `data/input_manifest.json`, checks that train, validation, test and excluded IDs account for all samples, and writes `work/question_mapping.json`. The checked-in raw payloads stay compressed. See [dataset attribution](data/ATTRIBUTION.md) and [method provenance](PROVENANCE.md).

## 2. Build a local SAG index

```bash
cd work/sag
cp .env.example .env
uv sync --locked
docker compose up -d mysql elasticsearch
docker compose ps
cd ../..
```

Edit `work/sag/.env` before starting ingestion. Set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL_NAME`, and the database settings. For the supplied Compose file keep `STORAGE_PROFILE=mysql_es` and set `ELASTIC_PASSWORD=` for its local Elasticsearch service. Use isolated local services. On PowerShell use `Copy-Item .env.example .env`.

```bash
python -m cape_sag init
python -m cape_sag ingest 2wikimultihopqa
python -m cape_sag ingest musique
python -m cape_sag ingest hotpotqa
```

Wait for MySQL and Elasticsearch to be ready before running `init`. Each ingest then produces a `source_info.json` under `work/sag/pipeline/evaluation/source/SAG/` with a `source_config_id`. Use that exact ID for the same dataset in the next step. The upstream snapshot supplies chunking, extraction prompts, embedding, and indexing.

## 3. Reconstruct the three SAG trajectories and run CAPE

```bash
python -m cape_sag retrieve 2wikimultihopqa --source YOUR_2WIKI_SOURCE_CONFIG_ID
python -m cape_sag rank 2wikimultihopqa
```

Repeat both commands for `musique` and `hotpotqa` with their source IDs. Retrieval records the observable SAG evidence ranks, first-view pre-rerank candidate IDs and query-to-entity clues. CAPE uses the pre-rerank candidates plus the three Top-10 lists, computes the 13 features, fits the 15-leaf HGB structure on the designated train samples, and applies the revision's frozen gate settings. Reports contain SAG/CAPE per-question rankings, Recall@1/2/5/10, and complete-evidence coverage at 5/10.

## 4. Generate and evaluate answers

```bash
export CAPE_READER_BASE_URL=https://your-provider.example/v1
export CAPE_READER_MODEL=qwen3.6-flash
export CAPE_READER_API_KEY=your_key
for dataset in 2wikimultihopqa musique hotpotqa; do
    python -m cape_sag reader "$dataset" --split all --qwen-no-thinking
done
python -m cape_sag adopt
```

On PowerShell set environment variables with `$env:NAME = 'value'` and run the Reader command for each dataset. Use `--split test` for the paired SAG/CAPE Reader comparison only. For a self-hosted OpenAI-compatible endpoint supply its URL and model. Use an independent `--work` directory for separate experiment runs. The raw generations and caches stay local and successful requests can be reused on retry. `adopt` fits CTA and EBC from the locally regenerated SAG train answers, selects their thresholds on validation, and applies the same models to SAG and CAPE test answers. The three auxiliary trajectory answers are shared.

## Scope

The clean rerun tests input checksums, split membership, and the ranking and answer logic without model calls. A fresh model-backed run depends on the configured services, provider model versions, and regenerated indexes. The public MuSiQue corpus contains 11,656 records, while the historical index contains 11,658. The historical HotpotQA run used local repairs. This code-first workflow supplies the core SAG → CAPE → Reader → CTA/EBC method. The [Stage 4 archive](https://github.com/Haim44/access-2026-50095-reproduction) carries exact table replay and the full comparative suite evidence.

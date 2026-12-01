# SAG Candidate Utilization

A multi-hop retrieval-augmented generation research system based on [SAG](https://github.com/Zleap-AI/SAG). It combines trajectory-aware evidence reranking and risk-aware answer adoption in one pipeline. This is the code repository for *Candidate Utilization Gap in Multi-Hop Retrieval-Augmented Generation: Trajectory-Aware Evidence Reranking and Risk-Aware Answer Adoption* (Access-2026-50095).

[Architecture](#architecture) · [Quick start](#quick-start) · [Repository layout](#repository-layout) · [Benchmark and evidence](#benchmark-and-evidence)

## Architecture

The system builds on SAG's event–entity index and multi-trajectory retrieval. It uses a fixed candidate pool and reading budget to study how evidence reaches the Reader and how existing answer candidates are selected for the final response.

```mermaid
flowchart LR
    Corpus[Benchmark corpus] --> SAG[SAG indexing and retrieval]
    Question[Question] --> SAG
    SAG --> Pool[Candidate pool and trajectory ranks]
    Pool --> CAPE[CAPE evidence reranking]
    CAPE --> Reader[Top-5 Reader]
    SAG --> Views[Trajectory answers and evidence]
    Views --> CTA[CTA cross-trajectory aggregation]
    Views --> EBC[EBC evidence-based recovery]
    Reader --> CTA
    Reader --> EBC
    Reader --> Joint[Joint risk-aware adoption]
    CTA --> Joint
    EBC --> Joint
    Joint --> Answer[Final answer]
```

| Component | Role in the system |
| --- | --- |
| SAG | Chunks and indexes the source documents, extracts events and entities, and forms the candidate pool and retrieval trajectories. |
| CAPE | Reranks the fixed pool using cross-trajectory, lexical, and structural features. A validation-selected gate compares the proposed list with the SAG ranking. |
| Reader | Generates the current answer from the ordered Top-5 evidence. |
| CTA, EBC, and Joint | CTA aggregates evidence-supported answers across trajectories. EBC recovers eligible candidates supported in individual views. CTA and EBC score candidate gains and harms relative to the current answer. Joint arbitrates between their decisions. |
| CUG analysis | Evaluates candidate availability, evidence visibility, answer formation, and answer adoption at question level. Reference labels support training and offline diagnosis. Runtime decisions use the available evidence and candidate features. |

## Quick start

### 1. Prepare the inputs

Install Python 3.11 or later, [uv](https://docs.astral.sh/uv/), and Docker Compose. SAG uses OpenAI-compatible chat and embedding endpoints. The paper setup used Qwen3.6-Flash and 1,024-dimensional BGE-large-en-v1.5 embeddings.

```bash
git clone https://github.com/Haim44/sag-candidate-utilization.git
cd sag-candidate-utilization
python -m pip install -r requirements.txt
python reproduce.py prepare
python -m unittest discover -s tests
```

Preparation verifies the six raw files and all split memberships, then writes the question mapping and SAG workspace under `work/`. See [dataset attribution](data/ATTRIBUTION.md) for source versions and licenses.

### 2. Build the SAG index

```bash
cd work/sag
cp .env.example .env
uv sync --locked
docker compose up -d mysql elasticsearch
docker compose ps
cd ../..
```

Configure `work/sag/.env` with your `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL_NAME`, and the local storage settings. For the supplied Compose services, use `STORAGE_PROFILE=mysql_es` and `ELASTIC_PASSWORD=`. On PowerShell, use `Copy-Item .env.example .env` to create the file.

When MySQL and Elasticsearch are ready, initialize the schemas and index each corpus.

```bash
python reproduce.py init
python reproduce.py ingest 2wikimultihopqa
python reproduce.py ingest musique
python reproduce.py ingest hotpotqa
```

Each ingest writes a `source_info.json` under `work/sag/pipeline/evaluation/source/SAG/`. Record its `source_config_id` for the corresponding dataset.

### 3. Retrieve candidates and rank evidence

```bash
python reproduce.py retrieve 2wikimultihopqa --source YOUR_2WIKI_SOURCE_CONFIG_ID
python reproduce.py rank 2wikimultihopqa
```

Run the same two commands for `musique` and `hotpotqa` with their respective source IDs. This stage reconstructs the three SAG trajectories, trains the CAPE scorer on the designated train samples, and applies the frozen gate configuration. It outputs per-question rankings, Recall@1/2/5/10, and complete-evidence coverage at 5/10.

### 4. Generate answers and run risk-aware adoption

```bash
export CAPE_READER_BASE_URL=https://your-provider.example/v1
export CAPE_READER_MODEL=qwen3.6-flash
export CAPE_READER_API_KEY=your_key
for dataset in 2wikimultihopqa musique hotpotqa; do
    python reproduce.py reader "$dataset" --split all --qwen-no-thinking
done
python reproduce.py adopt
```

For PowerShell, set variables with `$env:NAME = 'value'` and run the Reader command once per dataset. The example uses a Qwen-compatible endpoint. Other OpenAI-compatible endpoints can use their own model IDs and supported decoding options. Use `--split test` for the paired Reader comparison by itself.

`adopt` fits CTA and EBC using locally generated SAG train answers, selects thresholds on validation, and applies the same models to both SAG and CAPE test answers. Both use the same three auxiliary trajectory answers. The output includes SAG, CAPE, CTA, EBC, Joint, and CAPE+Joint predictions and metrics. Use a separate `--work` directory for an independent run.

## Repository layout

| Path | Contents |
| --- | --- |
| `reproduce.py` | Entry point for preparation, indexing, retrieval, ranking, generation, and adoption. |
| `vendor/sag/` | Pinned SAG benchmark runtime, prompts, indexing scripts, and local service configuration. |
| `cape_sag/` | Pipeline orchestration, document mapping, CAPE, Reader, and answer-adoption integration. |
| `answer_method/` | CTA, EBC, gain/harm estimation, and Joint arbitration. |
| `data/` and `configs/` | Benchmark questions, base corpora, exact question splits, and method parameters. |
| [`reproducibility/`](reproducibility/) | Reviewer-facing frozen evidence, prompts, settings, per-question metrics, and table replay. |
| `work/` | Local runtime, index exports, trajectories, generated answers, and evaluation outputs. |

## Benchmark and evidence

The workflow starts from the 2WikiMultiHopQA, MuSiQue, and HotpotQA benchmark inputs. It builds its own extracted records, answer caches, and evaluation files locally. Fresh results depend on the configured model services and rebuilt index. For example, the public MuSiQue corpus contains 11,656 records and the historical index contains 11,658. HotpotQA also used historical local repairs. See [method and data provenance](PROVENANCE.md).

The quick start regenerates the system's SAG, CAPE, Reader, and answer-adoption outputs. For exact replay of the specified original tables and revision results, use the [reproducibility supplement](reproducibility/) at the [fixed Release](https://github.com/Haim44/sag-candidate-utilization/releases/tag/access50095-reproducibility-v1). The replay verifies and downloads its two candidate-pool attachments automatically, then writes a clean-checkout verification report. The paper's CUG state-stratification tables and figures use a separate diagnostic workflow.

This project uses the retrieval architecture from [SAG](https://github.com/Zleap-AI/SAG) and the research runtime from [SAG Benchmark](https://github.com/Zleap-AI/SAG-Benchmark). The pinned source revision and adaptations are documented in [PROVENANCE.md](PROVENANCE.md).

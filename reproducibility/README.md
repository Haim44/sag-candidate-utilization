# Access-2026-50095 reproducibility supplement

This directory contains the frozen evidence and verification code for the original manuscript and its revision. The [project quick start](../README.md#quick-start) describes how to regenerate the system's outputs from the source corpora. This supplement replays reported results from the released question-level records.

## Clean-checkout replay

Use Git and Python 3.12 with access to GitHub.

```bash
git clone --depth 1 --branch access50095-reproducibility-v1 https://github.com/Haim44/sag-candidate-utilization.git
cd sag-candidate-utilization
python -m pip install -r reproducibility/requirements.txt
python reproducibility/replay.py
```

The command checks that the checkout matches the fixed tag, verifies the raw inputs and frozen files, downloads and verifies the candidate-pool attachments, and writes `reproducibility/clean_replay_verification.json`. A successful execution reports `PASS`. It checks all 246 displayed cells in original Tables III, V, VIII, IX, and XI against the original precision and formatting, 7 revision families with 546 tests, 738 revision aggregate values, and the registered risk, calibration, fallback, and Dense-only appendix outputs. Original Table S1 retains its 13-family, 87-test registry. The report verifies that registry as archived.

## Mapping replay output to the submission

Run the replay from the fixed Tag. The output uses the original table identifiers in `original_display_cells` and the stable machine keys in `revision_families`.

| Original table | Revised submission table | Verified display cells |
| --- | --- | ---: |
| III | III | 72 |
| V | VI | 18 |
| VIII | IX | 30 |
| IX | X | 96 |
| XI | XIII | 30 |

The family keys below also appear under `holm_families_registry.revision` in the [frozen metrics JSON](reference/master_ssot_metrics.json).

| Revised Table S1 Part B | JSON key | Tests |
| --- | --- | ---: |
| 13-feature CPU reranking (6 arms) | `cpu_retrieval_six_arms` | 162 |
| Supervised GPU & fusion reranking (6 arms) | `gpu_retrieval_six_arms` | 162 |
| Mistral-7B single-step Reader (6 arms) | `mistral_reader` | 54 |
| Mistral-7B answer-layer adoption | `mistral_answer_layer` | 30 |
| Mistral-7B two-stage cascade | `mistral_cascade` | 18 |
| Non-SAG local three-path retrieval | `exp_d_second_backbone` | 12 |
| Supplementary 14-feature CPU retrieval | `stage3_supplement_supervised_bge_retrieval` | 108 |

The fixed replay verifies the historical 13-family, 87-test registry. The original 12-test answer-layer risk-gate ablation in revised Table XII is outside the fixed Tag's replay and evidence inventory.

## Release attachments

Download from the [fixed GitHub Release](https://github.com/Haim44/sag-candidate-utilization/releases/tag/access50095-reproducibility-v1). The uncompressed candidate lists exceed 50 MB, so the Release carries their ZIPs. The main repository carries the other frozen inputs, including losslessly segmented files. [The manifest](release_assets.json) contains the attachment and extracted-member checksums.

| Asset | SHA-256 |
| --- | --- |
| [`2wikimultihopqa-candidates.zip`](https://github.com/Haim44/sag-candidate-utilization/releases/download/access50095-reproducibility-v1/2wikimultihopqa-candidates.zip) | `3fac2b6d9bf686ea19c822ca56f1931cdb7c1dd368763921d769a92435b8b302` |
| [`musique-candidates.zip`](https://github.com/Haim44/sag-candidate-utilization/releases/download/access50095-reproducibility-v1/musique-candidates.zip) | `b24e0a4e553a389b9eed10c398b9e0ed3c188ce87067ed53319f44e4ba0477df` |

For a local replay using copies of the same exact ZIPs, run:

```bash
gh release download access50095-reproducibility-v1 --repo Haim44/sag-candidate-utilization --pattern "*-candidates.zip" --dir reproducibility/release-assets
python reproducibility/replay.py --assets-dir reproducibility/release-assets
```

An explicit local asset replay reports `PASS_LOCAL`. Use the default online command to verify the public tag and downloads. To export the decoded evidence, add `--restore-data reproducibility/restored` to either replay command. This path must be new.

## Evidence inventory

| Reviewer request | Location and coverage |
| --- | --- |
| Question IDs, split seeds, and exclusions | [Clean split manifest](reference/clean_split_manifest.json) and [raw input manifest](reference/rebuild_input_manifest.json). The MuSiQue omissions are `musique:15` and `musique:67`. The HotpotQA omission is `5a7558425542992db9473647`. The two split seeds are recorded in the input manifest. |
| Document mapping and corpus versions | [Document identity and ranking records](reference/rankings/), [corpus differences](reference/corpus_version_differences.json), and [mapping and preprocessing scripts](rebuild_overlay/). MuSiQue has 11,656 public source records and 11,658 historical index records. Two HotpotQA chunks use their titles as body text. The six public raw inputs are shared with [the project data](../data/raw/) and verified during replay. |
| SAG revision and adaptations | [SAG revision manifest](reference/sag_revision_manifest.json), [reviewed overlay scripts](rebuild_overlay/), [upstream rebuild reference](upstream_rebuild_reference/), and [experiment drivers](reference/source_scripts/). The manifest identifies upstream `8bd4e7ea`, local `641fcd9f`, and HotpotQA's independent build lineage. Stage 2 second-backbone scripts are included. |
| Prompts, candidate pools, and trajectories | [Historical prompt templates](reference/historical_prompt_templates.json), [historical inventory](reference/terminal_instruction_inventory.json), repository records and segments, and the two Release candidate pools. The inventory lists logical filenames and row counts for the historical requests, saved outputs, and three trajectories. Reconstructed prompts use the retained inputs and templates. |
| Frozen Reader answers | The inventory includes the Qwen3.6-Flash answer records. [Reader metadata](reference/open_reader_meta_and_check.json) identifies Mistral-7B-Instruct-v0.3 at `c170c708c41dac9275d15a8fff4eca08d52bab71`, its tokenizer and decoding settings, and the 100-question consistency check. The frozen Mistral cache and the supplemental audit cover 657 hits among 1,800 requests and 950 distinct unrun prompts. |
| Models, settings, metrics, and tests | [Configurations](reference/configurations/), [question-level metrics](reference/per_question/), [tables](reference/master_tables_csv/), the [metrics and Holm registry](reference/master_ssot_metrics.json), and the replay scripts. These cover the six Stage 2 retrieval arms, nine Stage 3 retrieval arms, six original Mistral comparison arms, and the answer-layer evaluation. |

Dataset attribution is provided in [the source data notice](../data/ATTRIBUTION.md). The historical index differences and unavailable provider transport details limit exact regeneration from a fresh extraction. This replay uses the frozen records and keeps the research-scale extraction, inference, and training tasks separate.

The release includes frozen outputs and configuration. Hosted model weights and raw external index binaries are excluded. For HotpotQA, the exact historical working-tree commit is unavailable. The archived [execution scripts](rebuild_overlay/scripts/) and candidate snapshots document the historical run.

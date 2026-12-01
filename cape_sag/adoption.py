"""Fit risk-aware adoption on SAG answers and evaluate CAPE + Joint."""

import math
from unittest.mock import patch

from answer_method import develop_sag2_cta_ebc_v5_full2000 as calibration
from answer_method.run_sag2_cape_cta_ebc_joint_e2e_v1 import postprocess
from answer_method.sag2_cta_ebc_v5_calibrator import normalize_answer

from .data import DATASETS, ROOT, read, write
from .ranking import normalize_chunk
from .reader import answer_metrics


def observable_inputs(row, reader_row, events):
    views = [ranking[:5] for ranking in row["trajectory_rankings"]]
    contexts = [[{"title": events[e]["title"],
                  "text": normalize_chunk(events[e]["title"], events[e]["text"]).strip()}
                 for e in ranking] for ranking in views]
    answers = [reader_row["arms"][f"view_{i}"]["answer"] for i in (1, 2, 3)]
    return row["question"], answers, contexts, views


def summarize(rows, arm):
    deltas = [row[arm]["f1"] - row["sag"]["f1"] for row in rows]
    changes = [delta for row, delta in zip(rows, deltas) if row[arm]["action"]]
    wins = sum(delta > 1e-12 for delta in deltas)
    losses = sum(delta < -1e-12 for delta in deltas)
    return {
        "questions": len(rows),
        "em_pct": 100 * math.fsum(row[arm]["em"] for row in rows) / len(rows),
        "f1_pct": 100 * math.fsum(row[arm]["f1"] for row in rows) / len(rows),
        "delta_f1_pp_vs_sag": 100 * math.fsum(deltas) / len(rows),
        "actions": len(changes), "coverage": len(changes) / len(rows),
        "overall_harm_rate_vs_sag": losses / len(rows),
        "action_harm_rate_vs_sag": (sum(delta < -1e-12 for delta in changes) / len(changes) if changes else None),
        "wins": wins, "losses": losses, "ties": len(rows) - wins - losses,
    }


def run(work):
    split = read(ROOT / "configs/splits.json")["splits"]
    records, packets = {}, {}
    contracts = []
    for dataset in DATASETS:
        location = work / "runs" / dataset
        generated = read(location / "reader_all.json")
        contracts.append(generated["contract"])
        answers = {row["id"]: row for row in generated["records"]}
        ranks = {row["id"]: row for row in read(location / "rankings.json")}
        events = read(location / "index.json")["events"]
        samples = read(work / "raw" / f"{dataset}.json")
        if set(answers) != {qid for ids in split[dataset].values() for qid in ids}:
            raise ValueError(f"Incomplete Reader --split all coverage for {dataset}")
        records[dataset] = []
        packets[dataset] = {}
        for qid, answer_row in answers.items():
            row = ranks[qid]
            sample = samples[row["question_index"] - 1]
            gold = [sample["answer"], *sample.get("answer_aliases", [])]
            inputs = observable_inputs(row, answer_row, events)
            sag = answer_row["arms"]["sag"]["answer"]
            if row["split"] == "test":
                packets[dataset][qid] = (inputs, gold, sag, answer_row["arms"]["cape"]["answer"])
                continue
            anchor = answer_metrics(sag, gold, hotpot=dataset == "hotpotqa")
            # The zero-coefficient scorers are used only to reuse the observable
            # proposal builder. Calibration uses the proposals in ["record"].
            disabled = {"gain_model": {"coefficients": {}, "intercept": 0.0},
                        "harm_model": {"coefficients": {}, "intercept": 0.0},
                        "gain_threshold": 1.0, "harm_threshold": 0.0, "utility_threshold": 1.0}
            proposal = postprocess(sag, *inputs, disabled, disabled)
            records[dataset].append({**proposal["record"], "id": qid, "gold_answers": gold,
                                     "original_em": anchor["em"], "original_f1": anchor["f1"]})
    if any(contract != contracts[0] for contract in contracts):
        raise ValueError("Answer adoption requires the same Reader configuration for all datasets")

    cta, selection, _ = calibration.select_method(records, split, "cta_v5")
    with patch.object(calibration, "DATASETS", ("hotpotqa",)):
        hotpot_cta, hotpot_selection, _ = calibration.select_method(records, split, "cta_v5")
    with patch.object(calibration, "DATASETS", DATASETS):
        ebc, ebc_selection, _ = calibration.select_method_by_dataset(records, split, "ebc_v4c")
    write(work / "adoption_models.json", {
        "pooled_cta": cta, "hotpotqa_cta": hotpot_cta, "ebc": ebc,
        "selection": {"pooled_cta": selection, "hotpotqa_cta": hotpot_selection, "ebc": ebc_selection},
    })
    for dataset in DATASETS:
        dataset_cta = hotpot_cta if dataset == "hotpotqa" else cta
        dataset_ebc = ebc["models_by_dataset"][dataset]
        rows = []
        for qid, (inputs, gold, sag, cape) in packets[dataset].items():
            result = postprocess(sag, *inputs, dataset_cta, dataset_ebc)
            cascade = postprocess(cape, *inputs, dataset_cta, dataset_ebc)
            arms = {"sag": sag, "cape": cape, "cta": result["cta"]["answer"], "ebc": result["ebc"]["answer"],
                    "joint": result["answer"], "cape_joint": cascade["answer"]}
            rows.append({"id": qid, **{
                arm: {**answer_metrics(answer, gold, hotpot=dataset == "hotpotqa"), "answer": answer,
                      "action": normalize_answer(answer) != normalize_answer(cape if arm == "cape_joint" else sag)}
                for arm, answer in arms.items()
            }})
        output = work / "runs" / dataset
        write(output / "adoption_test.json", rows)
        write(output / "adoption_metrics.json", {arm: summarize(rows, arm)
                                                for arm in ("sag", "cape", "cta", "ebc", "joint", "cape_joint")})

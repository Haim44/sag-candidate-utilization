"""Build the new Reader answer layer from returned cloud caches and frozen SAG trajectories."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys
import unicodedata
import re
from unittest.mock import patch

from stage3_cloud_contract import lines, load, write_json
from stage3_transfer import verify


DATASETS = ("2wikimultihopqa", "musique", "hotpotqa")


def make_record(row, current, score, chain):
    question = row["question"]
    answers, contexts = row["trajectory_answers"], row["trajectory_contexts"]
    cset = chain.build_candidate_set(question=question, original_answer=current,
                                     trajectory_answers=answers, trajectory_contexts=contexts)
    selected = chain.select_unique_observable_candidate(cset)
    cta = {"answer": current, "reason": "no_unique_observable_candidate"}
    if selected is not None:
        cta = chain.conservative_observable_guard(question=question, schema=cset["schema"], original_answer=current,
            candidate_answer=selected["answer"], votes=int(selected["votes"]), support_views=int(selected["support_views"]),
            original_support_views=int(cset["original_support_views"]))
    ebc = chain.choose_ebcssr_v2(question, current, answers, contexts)
    ebc_v3 = chain.choose_ebcssr_v3b(current, answers, ebc)
    values = score(current, row["gold_answers"])
    return {k: row[k] for k in ("dataset", "id", "question", "trajectory_answers", "trajectory_event_ids", "gold_answers")} | dict(
        schema=cset["schema"], original_answer=current, cta_v4_answer=cta["answer"], cta_reason=cta["reason"],
        ebc_v2_decision=ebc, ebc_v3b_decision=ebc_v3, original_em=values["em"], original_f1=values["f1"])


def train(records, splits, selector, chain):
    models, selection = {}, {}
    for scope in (DATASETS[:2], ("hotpotqa",)):
        class HotpotEvaluator:
            def evaluate_single_query(self, prediction, gold):
                score = chain.answer_metrics(prediction, gold[0])
                return {"exact_match": score["em"], "f1": score["f1"]}

        evaluator = HotpotEvaluator if scope == ("hotpotqa",) else selector.QAEvaluator
        scoped = {d: {name: ids for name, ids in splits[d].items() if name in ("train", "validation")} for d in scope}
        with patch.object(selector, "DATASETS", scope), patch.object(selector, "QAEvaluator", evaluator):
            cta, cta_selected, cta_grid = selector.select_method(records, scoped, "cta_v5")
            ebc, ebc_selected, ebc_grid = selector.select_method_by_dataset(records, scoped, "ebc_v4c")
        for dataset in scope:
            models[dataset] = dict(cta=cta, ebc=ebc["models_by_dataset"][dataset])
        selection["+".join(scope)] = dict(fit_and_validation_membership=scoped, cta_selected=cta_selected,
            ebc_selected=ebc_selected, cta_grid=cta_grid, ebc_grid=ebc_grid)
    return models, selection


def summarize(rows):
    n = len(rows)
    actions = sum(r["action"] for r in rows)
    wins = sum(r["delta_f1"] > 1e-12 for r in rows)
    losses = sum(r["delta_f1"] < -1e-12 for r in rows)
    return dict(n=n, em=mean(r["em"] for r in rows), f1=mean(r["f1"] for r in rows), actions=actions,
                coverage=actions/n, overall_harm=losses/n, within_action_harm=losses/actions if actions else None,
                wins=wins, losses=losses, ties=n-wins-losses)


def main(args):
    root, cloud, out = args.migration, args.cloud_return, args.output
    verify(cloud, cloud / "CLOUD_RETURN_SHA256.json")
    sys.path.insert(0, str(root / "local_cpu" / "source"))
    from scripts import develop_sag2_cta_ebc_v5_full2000 as selector
    from scripts import run_sag2_cape_cta_ebc_joint_e2e_v1 as chain
    from scripts.run_sag2_rrf_majority_three_datasets import majority_vote

    splits = load(root / "inputs" / "clean_split_manifest.json")["splits"]
    evaluator = chain.QAEvaluator()

    def score(dataset, answer, gold):
        if dataset == "hotpotqa":
            return chain.answer_metrics(answer, gold[0])
        value = evaluator.evaluate_single_query(answer, gold)
        return dict(em=float(value["exact_match"]), f1=float(value["f1"]))

    cached = defaultdict(dict)
    for row in lines(cloud / "open_reader_caches.jsonl"):
        key = row["dataset"], row["question_id"]
        assert row["question_id"] in splits[row["dataset"]][row["split"]] and row["arm"] not in cached[key]
        cached[key][row["arm"]] = row["answer"]
    assert len(cached) == 2997
    records, dev = {}, defaultdict(list)
    for dataset in DATASETS:
        source = lines(root / "local_cpu" / "inputs" / f"{dataset}_local_reader_inputs.jsonl")
        records[dataset] = {r["id"]: r for r in source}
        for row in source:
            if row["split"] in ("train", "validation"):
                build_score = lambda answer, gold: score(dataset, answer, gold)
                dev[dataset].append(make_record(row, cached[dataset, row["id"]]["sag"], build_score, chain))
        assert len(dev[dataset]) == len(splits[dataset]["train"]) + len(splits[dataset]["validation"])
    model, selection = train(dev, splits, selector, chain)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "local_replay" / "mistral_answer_models.json", model)
    write_json(out / "local_replay" / "mistral_answer_selection_grid.json", selection)
    inference_reader, results, per_question = {}, {}, {}
    for dataset in DATASETS:
        reader_rows, answer_rows = {}, defaultdict(list)
        for qid in splits[dataset]["test"]:
            row = records[dataset][qid]
            rendered = cached[dataset, qid]
            assert len(rendered) == 8
            gold = row["gold_answers"]
            reader_rows[qid] = {arm: score(dataset, a, gold) for arm, a in rendered.items()}
            group = " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", row["question"]).casefold()))
            key = dict(question_id=qid, group=group)
            outputs = {"sag": (rendered["sag"], "sag"), "cape": (rendered["cape"], "cape")}
            sag, cap = (chain.postprocess(rendered[arm], row["question"], row["trajectory_answers"],
                row["trajectory_contexts"], row["trajectory_event_ids"], model[dataset]["cta"], model[dataset]["ebc"])
                for arm in ("sag", "cape"))
            outputs.update(majority=(majority_vote(rendered["sag"], row["trajectory_answers"])["answer"], "sag"),
                cta=(sag["cta"]["answer"], "sag"), ebc=(sag["ebc"]["answer"], "sag"), joint=(sag["answer"], "sag"),
                cape_joint=(cap["answer"], "cape"))
            for arm, (prediction, anchor) in outputs.items():
                value = score(dataset, prediction, gold)
                action = chain.normalize_answer(prediction) != chain.normalize_answer(rendered[anchor])
                answer_rows[arm].append(dict(**key, **value, action=action,
                    delta_f1=value["f1"]-reader_rows[qid][anchor]["f1"], anchor=anchor))
        inference_reader[dataset] = reader_rows
        per_question[dataset] = dict(answer_rows)
        results[dataset] = {arm: summarize(rows) for arm, rows in answer_rows.items()}
    raw = lines(cloud / "open_reader_check100.jsonl")
    checks = [dict(dataset=r["dataset"], question_id=r["question_id"], text_equal=r["text_equal"],
                   **{f"{key}_em": score(r["dataset"], r[key]["answer"],
                       records[r["dataset"]][r["question_id"]]["gold_answers"])["em"] for key in ("original", "repeat")})
              for r in raw]
    assert len(checks) == 100 and all(r["question_id"] in splits[r["dataset"]]["test"] for r in checks)
    write_json(out / "open_reader_meta_and_check.json", load(cloud / "open_reader_meta_and_check.json") | dict(
        em_consistency=mean(r["original_em"] == r["repeat_em"] for r in checks),
        em_consistency_status="complete", per_question_consistency=checks))
    write_json(out / "open_reader_answer_layer.json", dict(results=results, model_thresholds={d: {
        name: {k: v for k, v in m.items() if not k.endswith("model")} for name, m in values.items()}
        for d, values in model.items()}, model_fitting_scope="SAG Mistral answers only, clean train and validation",
        cascade="Same frozen SAG-trained CTA/EBC models; only current answer changes to CAPE Mistral."))
    write_json(out / "open_reader_test_metrics_per_question.json", inference_reader)
    write_json(out / "open_reader_answer_layer_per_question.json", per_question)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--migration", required=True, type=Path)
    parser.add_argument("--cloud-return", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())

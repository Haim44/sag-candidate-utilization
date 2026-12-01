"""Replay frozen paper tables and registered revision statistics from question-level evidence."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean, stdev

from stage3_ssot import (
    CPU_ARMS, GPU_ARMS, LORA_ARMS, RANK_METRICS, add_seed_mean, compare_to_anchors, family,
)


DATASETS = {"2Wiki": "2wikimultihopqa", "MuSiQue": "musique", "HotpotQA": "hotpotqa"}
DISPLAY_RANK = dict(zip(("R@1", "R@2", "R@5", "R@10", "Complete@5", "Complete@10"), RANK_METRICS, strict=True))
RETRIEVAL = {"SAG original ranking": "original", "RRF (k=60)": "rrf", "CAPE": "cape"}
READER = {"SAG original ranking": "original", "CAPE": "h0"}
ADOPTION = {"SAG current answer": "Original", "Majority vote": "Majority Vote", "Majority Vote": "Majority Vote",
            "CTA": "CTA", "EBC": "EBC", "Joint": "Joint"}
RISK_FIELDS = {"actions": "actions", "wins": "wins", "losses": "losses", "ties": "ties", "n": "n",
               "coverage_pct": "coverage", "overall_harm_pct": "overall_harm", "within_action_harm_pct": "within_action_harm"}
SUPP_ARMS = ("rank_svm_13_bge", "ranknet_13_bge", "random_forest_13_bge")
SUPP_FAMILY = "stage3_supplement_supervised_bge_retrieval"
TABLE_ORDER = ("sag", "frozen_bge", "lora_mean", "cape", "lambdamart", "fusion", *SUPP_ARMS)


def load(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label):
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if actual != expected:
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif isinstance(expected, (int, float)):
        if abs(actual - expected) > 1e-12:
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{label}: field mismatch")
        for key in expected:
            close(actual[key], expected[key], f"{label}.{key}")
    else:
        for i, (item, target) in enumerate(zip(actual, expected, strict=True)):
            close(item, target, f"{label}[{i}]")


def average(rows, metrics):
    return {metric: mean(r[metric] for r in rows) for metric in metrics}


def risk(rows, delta_field):
    n = len(rows)
    actions = sum(r["action"] for r in rows)
    wins = sum(r[delta_field] > 1e-12 for r in rows)
    losses = sum(r[delta_field] < -1e-12 for r in rows)
    return dict(n=n, actions=actions, wins=wins, losses=losses, ties=n-wins-losses, coverage=actions/n,
                overall_harm=losses/n, within_action_harm=losses/actions if actions else None)


def original_cell(rows, record):
    table, method, metric = (record[k] for k in ("table", "method", "metric"))
    if table in ("III", "V"):
        name, mapping, measure = ("retrieval", RETRIEVAL, DISPLAY_RANK[metric]) if table == "III" else ("reader", READER, metric)
        if method == "Δ (pp)":
            return 100 * mean(r[name][mapping["CAPE"]][measure] - r[name]["original"][measure] for r in rows)
        return 100 * mean(r[name][mapping[method]][measure] for r in rows)
    if table == "VIII":
        return 100 * mean(r["adoption"][ADOPTION[method]][metric] for r in rows)
    if table == "IX":
        value = risk([r["adoption"][ADOPTION[method]] for r in rows], "delta")[RISK_FIELDS[metric]]
        return 100 * value if metric.endswith("_pct") and value is not None else value
    if table == "XI":
        if metric == "delta_f1_pp":
            base = method.split(" - ")[1]
            return 100 * mean(r["chain"]["cape_joint"]["f1"] - r["chain"][base]["f1"] for r in rows)
        return 100 * mean(r["chain"][method][metric] for r in rows)
    raise ValueError(f"Unknown submitted table: {table}")


def replay_original(inputs, reference):
    grouped = defaultdict(list)
    for row in load(inputs / "original_tables_per_question.json"):
        grouped[row["dataset"]].append(row)
    result = Counter()
    for record in csv_rows(reference / "original_tables_recheck.csv"):
        rows = grouped[DATASETS[record["dataset"]]]
        actual = original_cell(rows, record)
        presented = record["submitted"]
        if actual is None:
            close(presented, "—", record)
        else:
            target = Decimal(presented.replace("−", "-").rstrip("%"))
            digits = max(0, -target.as_tuple().exponent)
            rendered = Decimal(f"{actual:.{digits}f}")
            if rendered != target:
                raise ValueError(f"Submitted cell mismatch: {record}, computed {actual}")
            close(actual, float(record["recomputed_full_precision"]), record)
        result[record["table"]] += 1
    if sum(result.values()) != 246:
        raise ValueError(f"Unexpected historical cell count: {result}")
    return dict(result)


def ranking_metrics(q, rank):
    gold = set(q["gold_document_keys"])
    return {**{f"r{k}": len(set(rank[:k]) & gold)/len(gold) for k in (1, 2, 5, 10)},
            **{f"c{k}": float(gold <= set(rank[:k])) for k in (5, 10)}}


def keyed(rows):
    result = {row["question_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate question")
    return result


def inputs_by_dataset(inputs, reference):
    groups, cpu, gpu, secondary, supplement = {}, {}, {}, {}, {}
    for dataset in DATASETS.values():
        base = inputs / dataset
        q = load(base / "test_source_document_rankings.json")
        groups[dataset] = {row["question_id"]: row["group"] for row in q}
        if len(q) != 200 or len(groups[dataset]) != 200 or len(set(groups[dataset].values())) != (199 if dataset == "musique" else 200):
            raise ValueError(f"Question cluster inventory differs for {dataset}")
        measures = reference / "per_question" / dataset
        a = keyed(load(measures / "stage2_exp_a.json"))
        extra = keyed(load(measures / "stage2_supervised.json"))
        cpu[dataset], gpu[dataset], supplement[dataset] = {}, {}, {}
        for row in q:
            qid = row["question_id"]
            cpu[dataset][qid] = {arm: (a if arm == "cape_without_trajectory" else extra)[qid]["metrics"][arm] for arm in CPU_ARMS}
            gpu[dataset][qid] = {arm: ranking_metrics(row, order) for arm, order in row["rankings"].items() if arm not in SUPP_ARMS}
            add_seed_mean(gpu[dataset][qid], RANK_METRICS)
            supplement[dataset][qid] = {arm: ranking_metrics(row, row["rankings"][arm]) for arm in SUPP_ARMS}
            supplement[dataset][qid].update({a: gpu[dataset][qid][a] for a in ("cape", "lambdamart")})
        if dataset != "hotpotqa":
            secondary[dataset] = {r["question_id"]: {m: r[m] for m in ("l0", "cape_lite")} for r in load(measures / "exp_d_multipath.json")}
    reader = load(reference / "open_reader_test_metrics_per_question.json")
    for rows in reader.values():
        for arms in rows.values():
            add_seed_mean(arms, ("em", "f1"))
    answer_rows = load(reference / "open_reader_answer_layer_per_question.json")
    answer = {d: {qid: {} for qid in ids} for d, ids in groups.items()}
    for dataset, arms in answer_rows.items():
        for arm, rows in arms.items():
            for row in rows:
                answer[dataset][row["question_id"]][arm] = row
    return groups, cpu, gpu, secondary, reader, answer, supplement


def check_aggregate(path, records, metrics, risk_metrics=False):
    count = 0
    for row in csv_rows(path):
        subject = records[row["dataset"]]
        arm = row["arm"]
        selected = [r[arm] for r in subject.values()]
        actual = average(selected, metrics)
        if risk_metrics:
            actual.update(risk(selected, "delta_f1"))
        if arm == "lora_mean" and f"{metrics[0]}_seed_sd" in row:
            actual.update({f"{m}_seed_sd": stdev(mean(v[s][m] for v in subject.values()) for s in LORA_ARMS) for m in metrics})
        for field, value in actual.items():
            expected = float(row[field]) if row[field] else None
            close(value, expected, f"{path.name}/{row['dataset']}/{arm}/{field}")
            count += 1
        close(len(selected), int(row["n"]), path.name)
    return count


def replay_revision(inputs, ref):
    groups, cpu, gpu, secondary, reader, answer, supplement = inputs_by_dataset(inputs, ref)
    registry = load(ref / "master_ssot_metrics.json")["holm_families_registry"]
    specs = {
        "cpu_retrieval_six_arms": (cpu, compare_to_anchors(CPU_ARMS, "sag_original", "cape"), RANK_METRICS),
        "gpu_retrieval_six_arms": (gpu, compare_to_anchors(GPU_ARMS, "sag", "cape"), RANK_METRICS),
        "mistral_reader": (reader, compare_to_anchors(GPU_ARMS, "sag", "cape"), ("em", "f1")),
        "mistral_answer_layer": (answer, [(a, "sag") for a in ("majority", "cta", "ebc", "joint")] + [("joint", "majority")], ("em", "f1")),
        "mistral_cascade": (answer, [("cape_joint", a) for a in ("sag", "cape", "joint")], ("em", "f1")),
        "exp_d_second_backbone": (secondary, [("cape_lite", "l0")], RANK_METRICS),
        SUPP_FAMILY: (supplement, [(a, b) for a in SUPP_ARMS for b in ("cape", "lambdamart")], RANK_METRICS),
    }
    family_results = {}
    for name, (records, contrasts, metrics) in specs.items():
        replayed = family(name, records, groups, contrasts, metrics)
        close(replayed, registry["revision"][name], name)
        family_results[name] = len(replayed)
        print(f"{name}: {len(replayed)} tests reproduced", flush=True)
    if sum(family_results.values()) != 546:
        raise ValueError("Revision test count differs")
    historical = registry["original_table_s1"]
    close((historical["family_count"], historical["test_count"]), (13, 87), "historical registry counts")
    table_root = ref / "master_tables_csv"
    original_registry = csv_rows(table_root / "original_table_s1.csv")
    close([list(r.values()) for r in original_registry], historical["rows"], "historical registry rows")
    combined = {d: {q: gpu[d][q] | supplement[d][q] for q in groups[d]} for d in groups}
    aggregate_files = (
        ("cpu_retrieval_arm_metrics.csv", cpu, RANK_METRICS, False), ("gpu_retrieval_arm_metrics.csv", gpu, RANK_METRICS, False),
        ("stage3_retrieval_nine_arms.csv", combined, RANK_METRICS, False), ("mistral_reader_arm_metrics.csv", reader, ("em", "f1"), False),
        ("mistral_answer_layer_arm_metrics.csv", answer, ("em", "f1"), True),
    )
    counts = {name: check_aggregate(table_root/name, rows, metrics, risks) for name, rows, metrics, risks in aggregate_files}
    return dict(revision_families=family_results, revision_aggregates=counts,
                historical_registry=dict(families=len(original_registry), tests=87, scope="registry verification"))


def run(inputs: Path, reference: Path):
    return dict(original_display_cells=replay_original(reference / "per_question", reference), **replay_revision(inputs, reference))

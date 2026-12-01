"""Build the 13 observable features and fit CAPE on the declared train split."""

import hashlib
import math
import re
from collections import defaultdict

from .cape import FEATURE_NAMES, materialize_tail_reranking
from .data import ROOT, read, sample_id, write

STOP = set("what which who whose when where how is was are were did does do the a an of in to and or that this these those by for with from on at".split())
WORD = re.compile(r"[a-z0-9]+")
METRICS = ("r1", "r2", "r5", "r10", "c5", "c10")


def tokens(text):
    return {token for token in WORD.findall(text.lower()) if len(token) > 2 and token not in STOP}


def normalize_chunk(title, text):
    first, separator, tail = text.replace("\r\n", "\n").partition("\n")
    if first.strip().lstrip("#").strip() == title.strip():
        return tail if separator else ""
    return text.replace("\r\n", "\n")


def document_key(dataset, title, text):
    if dataset == "hotpotqa":
        return title
    return hashlib.sha256(f"{title}\n{normalize_chunk(title, text)}".encode()).hexdigest()


def gold_documents(dataset, sample):
    if dataset == "musique":
        return {document_key(dataset, row["title"], row["paragraph_text"])
                for row in sample["paragraphs"] if row["is_supporting"]}
    titles = {fact[0] for fact in sample["supporting_facts"]}
    if dataset == "hotpotqa":
        return titles
    return {document_key(dataset, title, " ".join(sentences))
            for title, sentences in sample["context"] if title in titles}


def entity_links(relations):
    by_event, by_entity = defaultdict(set), defaultdict(set)
    for event, entity in relations:
        by_event[event].add(entity)
        by_entity[entity].add(event)
    return by_event, by_entity


def build_features(question, traces, events, by_event, by_entity):
    top10 = [[str(event) for event in trace["rank_event_ids"]] for trace in traces]
    prerank = [str(event) for event in traces[0]["score_top_event_ids"]]
    if len(top10) != 3 or any(len(ranking) != 10 or len(set(ranking)) != 10 for ranking in top10):
        raise ValueError("Expected three complete, unique SAG Top-10 traces")
    if not prerank:
        raise ValueError("Missing SAG pre-rerank candidate pool")
    pool = list(dict.fromkeys(prerank + [event for ranking in top10 for event in ranking]))
    ranks = [{event: i for i, event in enumerate(ranking, 1)} for ranking in top10]
    preranks = {event: i for i, event in enumerate(prerank, 1)}
    clues = [clue.get("metadata") or {} for clue in traces[0].get("clues", [])]
    query_entities = {str(meta["to_id"]) for meta in clues if
                      meta.get("from_type") == "query" and meta.get("to_type") == "entity" and meta.get("to_id")}
    frontier = set().union(*(by_event[event] for event in top10[0][:5]))
    query_tokens = tokens(question)
    candidates = []
    for event in pool:
        document = events[event]
        title, text = document["title"], document["text"]
        entities = by_event[event]
        degrees = [1.0 / len(by_entity[entity]) for entity in entities]
        features = [1.0 / rank[event] if event in rank else 0.0 for rank in ranks]
        features.extend([
            sum(rank.get(event, 11) <= 5 for rank in ranks),
            sum(event in rank for rank in ranks),
            1.0 / preranks.get(event, 101),
            len(query_tokens & tokens(title)),
            len(query_tokens & tokens(f"{title}\n{text}")),
            len(entities & query_entities),
            len(entities & frontier),
            len(entities),
            max(degrees, default=0.0),
            math.fsum(degrees) / max(1, len(degrees)),
        ])
        if len(features) != len(FEATURE_NAMES):
            raise ValueError("CAPE feature count mismatch")
        candidates.append({"document_id": event, "features": features})
    return top10, candidates


def score(keys, ranking, gold):
    if not gold:
        raise ValueError("Missing gold documents")
    documents = [keys[event] for event in ranking]
    result = {f"r{k}": len(set(documents[:k]) & gold) / len(gold) for k in (1, 2, 5, 10)}
    result.update({f"c{k}": float(gold <= set(documents[:k])) for k in (5, 10)})
    return result


def fit(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier

    features, labels = [], []
    for row in rows:
        for candidate in row["candidates"]:
            features.append(candidate["features"])
            labels.append(int(row["keys"][candidate["document_id"]] in row["gold"]))
    if set(labels) != {0, 1}:
        raise ValueError("CAPE train needs positive and negative candidate pairs")
    return HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=15, learning_rate=0.08,
        l2_regularization=1.0, class_weight="balanced", random_state=20260905,
    ).fit(features, labels)


def rank(work, dataset):
    location = work / "runs" / dataset
    split = read(ROOT / "configs/splits.json")["splits"][dataset]
    partitions = {qid: part for part, ids in split.items() for qid in ids}
    config = read(ROOT / "configs/cape.json")[dataset]
    snapshot = read(location / "index.json")
    events = snapshot["events"]
    for document in events.values():
        document["text"] = normalize_chunk(document["title"], document["text"]).strip()
    by_event, by_entity = entity_links(snapshot["event_entities"])
    traces = [
        {row["question_index"]: row for row in read(location / f"trajectory_{i}/search_results.json")}
        for i in (1, 2, 3)
    ]
    samples = read(work / "raw" / f"{dataset}.json")
    rows = {}
    for index, sample in enumerate(samples, 1):
        qid = sample_id(dataset, index, sample)
        if qid not in partitions:
            continue
        try:
            trace_rows = [trajectory[index] for trajectory in traces]
            if any(row["question"] != sample["question"] for row in trace_rows):
                raise ValueError("SAG trace and dataset question differ")
            rankings, candidates = build_features(sample["question"], [row["sag2_trace"] for row in trace_rows],
                                                 events, by_event, by_entity)
        except (KeyError, ValueError) as error:
            raise ValueError(f"{dataset}/{qid} has incomplete or invalid local retrieval traces") from error
        keys = {candidate["document_id"]: document_key(dataset, **events[candidate["document_id"]])
                for candidate in candidates}
        rows[qid] = {"question": sample["question"], "gold": gold_documents(dataset, sample),
                     "index": index, "keys": keys, "rankings": rankings, "candidates": candidates}

    model = fit(rows[qid] for qid in split["train"])
    output = []
    for part, ids in split.items():
        for qid in ids:
            row = rows[qid]
            original = row["rankings"][0]
            decision = materialize_tail_reranking(
                original_top10=original, runtime_candidates=row["candidates"], model=model, **config,
            )
            rankings = {"sag": original, "cape": decision["ranking"]}
            output.append({
                "id": qid, "split": part, "question": row["question"], "question_index": row["index"],
                "rankings": rankings, "action": decision["action"], "trajectory_rankings": row["rankings"],
                "metrics": {arm: score(row["keys"], ranking, row["gold"]) for arm, ranking in rankings.items()},
            })
    write(location / "rankings.json", output)
    write(location / "retrieval_metrics.json", {
        part: {
            arm: {metric: 100 * math.fsum(row["metrics"][arm][metric] for row in output
                                         if row["split"] == part) / len(ids) for metric in METRICS}
            for arm in ("sag", "cape")
        } for part, ids in split.items()
    })

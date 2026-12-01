"""Generate and evaluate answers from locally reconstructed evidence views."""

import hashlib
import json
import math
import os
import re
import string
from collections import Counter
from urllib.request import Request, urlopen

from .data import ROOT, read, write
from .ranking import normalize_chunk


def normalize_answer(answer):
    lowered = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", lowered).split())


def answer_metrics(answer, alternatives, *, hotpot=False):
    predicted = normalize_answer(answer)
    best_em, best_f1 = 0.0, 0.0
    for alternative in alternatives:
        gold = normalize_answer(alternative)
        em = float(gold == predicted)
        gold_words, predicted_words = gold.split(), predicted.split()
        overlap = sum((Counter(gold_words) & Counter(predicted_words)).values())
        size = len(gold_words) + len(predicted_words)
        best_em = max(best_em, em)
        if hotpot and gold != predicted and ({gold, predicted} & {"yes", "no", "noanswer"}):
            continue
        best_f1 = max(best_f1, 2 * overlap / size if size else (0.0 if hotpot else em))
    return {"em": best_em, "f1": best_f1}


def parse_answer(response):
    position = response.lower().rfind("answer:")
    return response[position + len("answer:"):].strip() if position >= 0 else response.strip()


def messages(question, passages, system_prompt):
    user = "".join(f"Wikipedia Title: {title}\n{text}\n\n" for title, text in passages)
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user + f"Question: {question}\nThought: "}]


def request_answer(url, key, model, prompt, protocol, no_thinking=False):
    payload = {"model": model, "messages": prompt,
               **{k: protocol[k] for k in ("temperature", "top_p", "max_tokens", "seed")}}
    if no_thinking:
        payload["enable_thinking"] = False
    header = {"Content-Type": "application/json"}
    if key:
        header["Authorization"] = f"Bearer {key}"
    request = Request(url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(), headers=header)
    with urlopen(request, timeout=300) as response:
        result = json.load(response)["choices"][0]
    content = result["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Reader response has no text content")
    return {"raw_output": content, "answer": parse_answer(content), "finish_reason": result.get("finish_reason")}


def run(work, dataset, split, max_tokens, no_thinking):
    url, model = os.environ.get("CAPE_READER_BASE_URL"), os.environ.get("CAPE_READER_MODEL")
    if not url or not model:
        raise SystemExit("Set CAPE_READER_BASE_URL and CAPE_READER_MODEL first.")
    protocol = read(ROOT / "configs/reader.json")
    if max_tokens is not None:
        if max_tokens < 1:
            raise ValueError("--max-tokens must be positive")
        protocol["max_tokens"] = max_tokens
    destination = work / "runs" / dataset
    rows = read(destination / "rankings.json")
    events = read(destination / "index.json")["events"]
    samples = read(work / "raw" / f"{dataset}.json")
    contract = {"base_url": url, "model": model, "protocol": protocol, "no_thinking": no_thinking}
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    output = []
    for row in rows:
        if split != "all" and row["split"] != split:
            continue
        sample = samples[row["question_index"] - 1]
        alternatives = [sample["answer"], *sample.get("answer_aliases", [])]
        reader_arms = dict(row["rankings"]) if row["split"] == "test" else {"sag": row["rankings"]["sag"]}
        views = reader_arms | {f"view_{i}": view for i, view in enumerate(row["trajectory_rankings"], 1)}
        record = {k: row[k] for k in ("id", "question", "question_index", "split")}
        record["arms"] = {}
        for arm, ranking in views.items():
            documents = [events[doc] for doc in ranking[:5]]
            passages = [(doc["title"], normalize_chunk(doc["title"], doc["text"]).strip()) for doc in documents]
            prompt = messages(row["question"], passages, protocol["system_prompt"])
            digest = hashlib.sha256(json.dumps([signature, prompt], ensure_ascii=False).encode()).hexdigest()
            path = destination / "reader_cache" / f"{digest}.json"
            if not path.is_file():
                write(path, request_answer(url, os.environ.get("CAPE_READER_API_KEY"),
                                           model, prompt, protocol, no_thinking))
            generated = read(path)
            record["arms"][arm] = {
                **generated, "metrics": answer_metrics(generated["answer"], alternatives, hotpot=dataset == "hotpotqa"),
            }
        output.append(record)
    write(destination / f"reader_{split}.json", {"contract": contract, "records": output})
    summaries = {}
    for part in ("train", "validation", "test"):
        subset = [row for row in output if row["split"] == part]
        if subset:
            summaries[part] = {
                arm: {metric: 100 * math.fsum(row["arms"][arm]["metrics"][metric] for row in subset) / len(subset)
                      for metric in ("em", "f1")}
                for arm in ("sag", "cape") if arm in subset[0]["arms"]
            }
    write(destination / f"reader_metrics_{split}.json", summaries)

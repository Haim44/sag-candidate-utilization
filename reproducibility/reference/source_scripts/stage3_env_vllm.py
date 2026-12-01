"""Run isolated, pinned vLLM on ordered Top-5 Reader prompt records."""
from argparse import ArgumentParser
from pathlib import Path
import random
import time

from stage3_cloud_contract import READER,READER_SHA,group_reader_inputs,lines,write_json,write_lines


def main(args):
    from vllm import LLM,SamplingParams,__version__
    records=lines(args.input)
    groups=group_reader_inputs(records)
    entries=[(key,items[0]) for key,items in groups.items()]
    baseline=[(key,items[0]) for key,items in groups.items() if any(r["arm"]=="sag" for r in items)]
    assert len(baseline)==3000
    llm=LLM(model=READER,revision=READER_SHA,tokenizer_revision=READER_SHA,
            dtype="bfloat16",tensor_parallel_size=1,gpu_memory_utilization=.9,max_model_len=8192)
    params=SamplingParams(temperature=0,top_p=1,max_tokens=128,seed=20260905)
    tokenizer=llm.get_tokenizer()
    started=time.monotonic()

    def generate(entries):
        prompts=[tokenizer.apply_chat_template([{"role":"user","content":r["prompt"]}],tokenize=False,
                 add_generation_prompt=True) for _,r in entries]
        results=llm.generate(prompts,params,use_tqdm=True)
        return {key:result.outputs[0].text for (key,_),result in zip(entries,results,strict=True)}

    cache=generate(entries)
    check=random.Random(20260905).sample(baseline,100)
    repeat=generate(check)
    write_lines(args.output/"open_reader_caches.jsonl",({**row,"answer":cache[k],"cache_key":k}
                for k,batch in groups.items() for row in batch))
    write_lines(args.output/"open_reader_check100.jsonl",(
        dict(dataset=r["dataset"],question_id=r["question_id"],original_answer=cache[k],
             repeat_answer=repeat[k],text_equal=cache[k]==repeat[k]) for k,r in check))
    write_json(args.output/"open_reader_meta_and_check.json",dict(
        repo_id=READER,commit_sha=READER_SHA,tokenizer_revision=READER_SHA,vllm_version=__version__,
        temperature=0,top_p=1,max_tokens=128,distinct_ordered_top5_generations=len(entries),
        requested_rows=len(records),consistency_n=len(check),
        exact_text_consistency=sum(cache[k]==repeat[k] for k,r in check)/100,
        elapsed_seconds=time.monotonic()-started,
        em_consistency_status="pending_local_gold_adapter"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args())

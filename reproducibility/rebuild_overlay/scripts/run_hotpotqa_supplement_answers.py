"""Materialize three frozen Reader answers and real CTA/EBC feature payloads."""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.hotpotqa_supplement_pipeline import OUT,members,graph,feature_row,answer_candidates,save,load,sha,freeze
from scripts.sag2_provider_request_cache import CachedLLMClient,read_jsonl,CredentialQuotaExhausted
from scripts.run_paired_end_to_end_qa import build_qa_messages,extract_answer
from pipeline.core.ai.factory import create_llm_client,close_all_clients
from pipeline.core.config import get_settings
from scripts.sag2_v2_execution_policy import classify_provider_attempt


async def bounded_chat(client, messages):
    for attempt in range(3):
        try:
            return await client.chat(messages=messages,temperature=0.0,max_tokens=30000,seed=20261007)
        except CredentialQuotaExhausted:
            raise
        except Exception as error:
            status=classify_provider_attempt(error=str(error),choices_count=None,response_content=None)
            if attempt==2 or status not in {'TRANSIENT_ERROR','EMPTY_CHOICES'}:
                raise
    raise AssertionError('unreachable')


async def run(args):
    selected=members(args.split)
    if args.end is not None:
        selected=selected[:args.end]
    stage=OUT/f'006_answers/{args.split}'
    stage.mkdir(parents=True,exist_ok=True)
    events,ee,be=graph()
    for member in selected:
        row=feature_row(member,args.split,events,ee,be)
        freeze(stage/f"features/{member['sample_id']}.json",row)
    if args.audit_only:
        print(json.dumps({'status':'FEATURE_MATERIALIZATION_PASS','questions':len(selected)}));return
    config=get_settings()
    assert config.llm_model=='qwen3.6-flash' and config.llm_temperature==0 and not config.llm_enable_think
    base=await create_llm_client(model_config={'model':'qwen3.6-flash','temperature':0.0,'top_p':1.0,'with_retry':False})
    # The legacy adapter interprets temperature=0 as false; its base temperature
    # must also be zero so the effective request remains deterministically zero.
    assert base.config.temperature==0
    model_config={'model':'qwen3.6-flash','temperature':0.0,'top_p':1.0,'max_tokens':30000,
                  'enable_thinking':False,'prompt_protocol':'sag-paper-e2e-qa-v1','seed':20261007}
    freeze(stage/'reader_contract.json',{'model_config':model_config,
        'reader_helper_sha256':sha(ROOT/'scripts/run_paired_end_to_end_qa.py'),
        'runner_sha256':sha(__file__),'pipeline_sha256':sha(ROOT/'scripts/hotpotqa_supplement_pipeline.py')})
    attempts=OUT/'006_answers/shared_provider_attempts.jsonl'
    client=CachedLLMClient(base,attempt_log=attempts,credential_slot=os.environ['HOTPOTQA_CREDENTIAL_SLOT'],
        namespace='hotpotqa-supplement-reader-20260907',model_config=model_config,max_attempts=3,
        accepted_finish_reasons=('stop',),response_validator=lambda r: r.content or (_ for _ in ()).throw(ValueError('Empty response')))
    import msvcrt
    lock=(OUT/'006_answers/writer.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    started=time.monotonic()
    try:
        for member in selected:
            target=stage/f"records/{member['sample_id']}.json"
            if target.exists():
                prior=load(target)
                if prior['reader_contract_sha256']!=sha(stage/'reader_contract.json'):
                    raise ValueError('Reader contract drift')
                continue
            row=load(stage/f"features/{member['sample_id']}.json")
            answers=[];failures=[]
            for t,view in enumerate(row['trajectory_contexts'],1):
                checkpoint=stage/f"views/{member['sample_id']}_t{t}.json"
                if checkpoint.exists():
                    result=load(checkpoint)
                else:
                    passages=[d['title']+'\n'+d['text'] for d in view]
                    try:
                        response=await bounded_chat(client,build_qa_messages(row['question'],passages))
                        if response.model!='qwen3.6-flash':
                            raise RuntimeError('Unexpected response model')
                        result={'answer':extract_answer(response.content),'failure':None,'model':response.model}
                    except CredentialQuotaExhausted:
                        raise
                    except Exception as error:
                        message=str(error)
                        if any(s in message for s in ('401','403','AccessDenied','invalid_api_key')):
                            raise
                        result={'answer':answers[0] if answers else '',
                                'failure':type(error).__name__+': '+message[:1000]}
                    save(checkpoint,result)
                answers.append(result['answer']);failures.append(result['failure'])
            result=answer_candidates(row,answers,failures)
            result['reader_contract_sha256']=sha(stage/'reader_contract.json')
            result['feature_sha256']=sha(stage/f"features/{member['sample_id']}.json")
            save(target,result)
            done=len(list((stage/'records').glob('*.json')))
            save(stage/'progress.json',{'completed':done,'total':len(selected),
                'elapsed_seconds':time.monotonic()-started,'shared_attempts':len(read_jsonl(attempts))})
            print(f"READER {args.split} {done}/{len(selected)}",flush=True)
    finally:
        await client.close();await close_all_clients();lock.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['train20','train','validation','test'],default='train20')
    p.add_argument('--end',type=int);p.add_argument('--audit-only',action='store_true');args=p.parse_args()
    if args.split=='test' and not (OUT/'method_freeze.json').exists():raise RuntimeError('Test locked')
    asyncio.run(run(args))


if __name__=='__main__':main()

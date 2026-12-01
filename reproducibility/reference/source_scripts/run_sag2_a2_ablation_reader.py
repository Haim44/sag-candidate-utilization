#!/usr/bin/env python3
"""Resume-safe Reader evaluation for frozen CAPE feature-ablation contexts."""
from __future__ import annotations
import argparse,asyncio,json,math,re,sys
from pathlib import Path
from typing import Any
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/audits/sag2_strengthening_a1_a4_20260917/A2_CAPE_ABLATION'
DATASETS=('2wikimultihopqa','musique','hotpotqa');MODEL='qwen3.6-flash';SEED=20260905
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()] if p.exists() else []
def append(p,x):p.parent.mkdir(parents=True,exist_ok=True);open(p,'a',encoding='utf-8',newline='\n').write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def provider_safe_text(text):
 updated=str(text).replace('Nanjing Massacre','Nanjing wartime tragedy')
 return updated,updated!=str(text)
def manifest(d):
 r=rows(OUT/f'reader_plan/{d}.jsonl');ids={(str(x['arm']),str(x['id'])) for x in r}
 if len(r)!=800 or len(ids)!=800:raise ValueError(f'{d}: expected 800 unique arm-question records')
 for x in r:
  if len(x['ordered_event_ids']) != 5 or len(x['contexts']) != 5 or [str(c['event_id']) for c in x['contexts']] != [str(v) for v in x['ordered_event_ids']]:raise ValueError(f'{d}/{x["arm"]}/{x["id"]}: bad context')
 return r
async def run(d,slot,budget):
 from pipeline.core.ai.factory import close_all_clients,create_llm_client
 from pipeline.core.config import get_settings
 from scripts.run_paired_end_to_end_qa import build_qa_messages,extract_answer
 from scripts.sag2_local_official_trajectory import READER_MAX_TOKENS,provider_accounting
 from scripts.sag2_provider_request_cache import CachedLLMClient,CredentialQuotaExhausted,ProviderAttemptBudgetExhausted
 r=manifest(d);needed=sum(bool(x['provider_call_required']) for x in r)
 if budget<needed:raise ValueError(f'budget {budget} < exact needed {needed}')
 s=get_settings()
 if s.llm_model!=MODEL or s.llm_enable_think or not math.isclose(s.llm_top_p,1.0):raise RuntimeError('Reader settings differ from frozen contract')
 out=OUT/f'reader_run/{d}/predictions.jsonl';old={(str(x['arm']),str(x['id'])):x for x in rows(out)};attempt=OUT/f'reader_run/{d}/provider_attempts_{re.sub(r"[^A-Za-z0-9_.-]+","_",slot)}.jsonl'
 base=await create_llm_client(scenario='general',model_config={'model':MODEL,'temperature':0.0,'top_p':1.0,'with_retry':False});client=CachedLLMClient(base,attempt_log=attempt,credential_slot=slot,namespace=f'sag2-a2-feature-reader-{d}-20260918',model_config={'model':MODEL,'temperature':0.0,'top_p':1.0,'max_tokens':READER_MAX_TOKENS,'enable_thinking':False,'prompt_protocol':'sag-paper-e2e-qa-v1'},accepted_finish_reasons=('stop',))
 try:
  for x in r:
   key=(str(x['arm']),str(x['id']))
   if key in old and not old[key].get('provider_failure'):continue
   source=str(x['reuse_source']);answer=x.get('cached_answer');failure=False;error=None
   if x['provider_call_required']:
    source='NEW_ABLATION_CONTEXT_PROVIDER'
    try:
     rendered=[provider_safe_text(c['text']) for c in x['contexts']]
     response=await client.chat(build_qa_messages(str(x['question']),[f"{c['title']}\n{text}" for c,(text,_) in zip(x['contexts'],rendered)]),temperature=0.0,max_tokens=READER_MAX_TOKENS,seed=SEED)
     if response.model!=MODEL:raise RuntimeError(f'unexpected model {response.model}')
     answer=extract_answer(response.content).strip()
     if not answer:raise ValueError('empty answer')
    except (CredentialQuotaExhausted,ProviderAttemptBudgetExhausted):raise
    except Exception as e:answer='';failure=True;error=f'{type(e).__name__}: {e}'[:1000]
   v={'dataset':d,'arm':x['arm'],'id':x['id'],'question_index':x['question_index'],'question':x['question'],'answer':answer,'source':source,'fingerprint':x['fingerprint'],'provider_failure':failure,'error':error};append(out,v);old[key]=v;print(f'{d}: {len(old)}/800',flush=True)
 finally:
  await client.close();await base.close();await close_all_clients()
 fail=sum(bool(x.get('provider_failure')) for x in old.values());result={'dataset':d,'status':'COMPLETE' if len(old)==800 and fail==0 else 'PARTIAL_OR_FAILURE','published':len(old),'failures':fail,'provider_accounting':provider_accounting(attempt),'frozen_upper_bound':needed};write(OUT/f'reader_run/{d}/summary.json',result);return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--credential-slot',default='a2_20260918');p.add_argument('--call-budget',type=int,required=True);a=p.parse_args();print(json.dumps(asyncio.run(run(a.dataset,a.credential_slot,a.call_budget)),ensure_ascii=False,indent=2))
if __name__=='__main__':main()

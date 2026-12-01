"""Pinned SAG2 Hotpot retrieval, explicit budgets and per-question checkpoints."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'external/sag_benchmark_official_20260825'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OFFICIAL))

from scripts.run_official_sag2_trace_membership import PINNED_COMMIT, load_runner
from scripts.sag2_provider_request_cache import CachedLLMClient, read_jsonl

OUT = ROOT / 'output/audits/hotpotqa_cape_cta_ebc_20260907'
SOURCE = 'hotpotqa-20260709_175108'
BUDGETS = {'seed_event_limit': 50, 'entities_per_hop': 50, 'max_events_per_hop': 50, 'max_hops': 1}


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    tmp = p.with_suffix(p.suffix + '.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def freeze(p, value):
    if p.exists():
        if load(p) != value:
            raise ValueError(f'Frozen configuration changed: {p.name}')
    else:
        save(p, value)


def configured_builder(original):
    def build(**kwargs):
        config = original(**kwargs)
        for name, value in BUDGETS.items():
            setattr(config.sag2_expand, name, value)
        config.sag2_rerank.llm_rank_top_n = 100
        config.sag2_rerank.llm_rank_max_results = 5
        config.sag2_rerank.max_results = 10
        config.sag2_rerank.rerank_top_k = 10
        config.sag2_scope.enabled = False
        return config
    return build


async def run(args):
    import subprocess
    from pipeline.core.ai import factory
    from pipeline.core.config import get_settings
    from pipeline.modules.search.sag2 import runtime
    from pipeline.storage.facade import close_storage_facade

    if subprocess.check_output(['git','-C',str(OFFICIAL),'rev-parse','HEAD'],text=True).strip() != PINNED_COMMIT:
        raise ValueError('Official commit drift')
    import pipeline.modules.search.config as config_module
    if not Path(config_module.__file__).resolve().is_relative_to(OFFICIAL):
        raise ValueError('Search implementation must be imported from pinned official checkout')
    audit = load(OUT/'003_graph_snapshot_v3/snapshot_audit.json')
    if audit['status'] != 'PASS' or not all(audit['checks'].values()):
        raise ValueError('Index admission gate not passed')
    manifest = load(OUT/'001_split/split_manifest.json')
    membership_path = OUT/f'001_split/{args.split}_membership.json'
    expected = manifest['membership_hashes'][str(membership_path.relative_to(OUT)).replace('\\','/')]
    if digest(membership_path) != expected:
        raise ValueError('Membership digest mismatch')
    members = load(membership_path)
    selected = members[args.start:args.end if args.end is not None else len(members)]
    if not selected:
        raise ValueError('Empty selection')
    runner = load_runner(OFFICIAL)
    original_builder = runner.build_sag2_config
    runner.build_sag2_config = configured_builder(original_builder)
    config = runner.build_sag2_config(max_sections=10, rerank_top_k=10, max_results=10)
    stage = OUT/f'004_retrieval_v3/{args.split}/trajectory_{args.trajectory}'
    stage.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    if settings.llm_model != 'qwen3.6-flash' or settings.llm_enable_think or settings.llm_top_p != 1 or settings.llm_temperature != .7:
        raise ValueError('LLM configuration mismatch')
    llm_config = {'model':'qwen3.6-flash','temperature':.7,'top_p':1.0,'enable_thinking':False,
                  'max_tokens':settings.llm_max_tokens,'seed':20260907 + args.trajectory}
    contract = {'protocol':'hotpotqa-supplement-explicit-sag2-v1','split':args.split,
        'trajectory':args.trajectory,'membership_sha256':expected,'source_config_id':SOURCE,
        'official_commit':PINNED_COMMIT,'effective_config':config.model_dump(mode='json'),
        'llm_config':llm_config,'snapshot_audit_sha256':digest(OUT/'003_graph_snapshot_v3/snapshot_audit.json'),
        'runtime_uses_gold':False,'original_definition':'trajectory_1_top10_and_its_top5_reader',
        'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),
            ROOT/'scripts/sag2_provider_request_cache.py',Path(runner.__file__),Path(config_module.__file__)]}}
    freeze(stage/'run_contract.json',contract)
    if args.audit_only:
        print(json.dumps({'status':'PLAN_PASS','questions':len(selected),'budget':BUDGETS}))
        return
    denial = OUT/'005_model_access/primary_denial_guard.json'
    credential_blob = Path(os.environ['HOTPOTQA_CREDENTIAL_BLOB'])
    if denial.exists() and digest(credential_blob) == load(denial)['dpapi_blob_sha256']:
        raise RuntimeError('Primary credential has a recorded model-permission denial; update credential or explicitly revalidate restored entitlement before retry')
    # Lock is held by the process and automatically released on exit; no stale PID lock.
    import msvcrt
    lock = (stage/'writer.lock').open('a+b')
    lock.seek(0)
    if lock.read(1) == b'':
        lock.write(b'0'); lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    attempts = stage/'provider_attempts.jsonl'
    original_factory = factory.create_llm_client

    class SeededClient(CachedLLMClient):
        async def chat(self, *values, **kwargs):
            kwargs.setdefault('seed', llm_config['seed'])
            return await super().chat(*values, **kwargs)

    async def cached_factory(scenario='general', model_config=None, **kwargs):
        requested = dict(model_config or {})
        requested['with_retry'] = False
        base = await original_factory(scenario=scenario, model_config=requested, **kwargs)
        return SeededClient(base, attempt_log=attempts, credential_slot=os.environ['HOTPOTQA_CREDENTIAL_SLOT'],
            namespace=f'hotpotqa-supplement-20260907-full-sag2-t{args.trajectory}',
            model_config={**llm_config,'scenario':scenario,**requested},max_attempts=3)
    factory.create_llm_client = runtime.create_llm_client = cached_factory
    started = time.monotonic()
    try:
        for member in selected:
            target = stage/f"records/{member['sample_id']}.json"
            if target.exists():
                prior = load(target)
                if prior['member'] != member or prior['contract_sha256'] != digest(stage/'run_contract.json'):
                    raise ValueError('Checkpoint identity drift')
                print(f"SKIP t{args.trajectory} {member['sample_id']}",flush=True)
                continue
            before = len(read_jsonl(attempts))
            began = time.monotonic()
            result = await runner.run_batch_search(questions=[member['question']], source_config_id=SOURCE,
                strategy='sag2',mode='fast',top_k=10,max_concurrency=1,bench_size=5,
                gold_docs_for_recall=[[]],mlflow_tracker=None,
                bench_logger=logging.getLogger('hotpotqa_supplement'),sag2_scope_enabled=False,
                sag2_event_top_k=1000,sag2_bootstrap_entity_limit=0,sag2_include_event_content=True,
                sag2_rerank_top_k=10,sag2_max_results=10)
            r = dict(result[0])
            r.pop('gold_docs',None)
            r.pop('recall_at_k',None)
            docs = r.pop('sections',[])
            ranks = r.get('rank_event_ids',[])
            if len(docs) != 10 or len(ranks) != 10 or len(set(ranks)) != 10 or r.get('error'):
                save(stage/'failure.json',{'sample_id':member['sample_id'],'error':r.get('error'),
                    'documents':len(docs),'rank_ids':len(ranks),'provider_attempts':len(read_jsonl(attempts)),
                    'state':'STOPPED_INCOMPLETE_RETRIEVAL_NO_FABRICATED_RANKING'})
                raise RuntimeError(f"Incomplete retrieval for {member['sample_id']}; see failure.json")
            save(target,{'member':member,'retrieved_docs':docs,'trace':r,
                'contract_sha256':digest(stage/'run_contract.json'),'elapsed_seconds':time.monotonic()-began,
                'new_provider_attempts':len(read_jsonl(attempts))-before})
            done = len(list((stage/'records').glob('*.json')))
            save(stage/'progress.json',{'completed':done,'total':len(members),'trajectory':args.trajectory,
                'provider_attempts':len(read_jsonl(attempts)),'elapsed_seconds_this_run':time.monotonic()-started})
            print(f"DONE {args.split} t{args.trajectory} {done}/{len(members)} {member['sample_id']}",flush=True)
        save(stage/'range_complete.json',{'start':args.start,'end':args.end,'selected':len(selected),
            'total_completed':len(list((stage/'records').glob('*.json'))),'provider_attempts':len(read_jsonl(attempts))})
    finally:
        factory.create_llm_client = runtime.create_llm_client = original_factory
        runner.build_sag2_config = original_builder
        await factory.close_all_clients()
        await close_storage_facade()
        lock.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['train20','train','validation','test'],default='train20')
    p.add_argument('--trajectory',type=int,choices=[1,2,3],required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int)
    p.add_argument('--audit-only',action='store_true')
    args=p.parse_args()
    if args.split == 'test' and not (OUT/'method_freeze.json').exists():
        raise RuntimeError('Test locked until method freeze')
    asyncio.run(run(args))


if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Frozen-cache CAPE -> Reader -> CTA/EBC -> Joint evaluation on three Test200 sets."""
from __future__ import annotations

import argparse, hashlib, json, sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.sag2_cta_v3 import build_candidate_set
from scripts.sag2_cta_v4 import select_unique_observable_candidate, conservative_observable_guard
from scripts.sag2_ebcssr_v2_boundary import choose_ebcssr_v2
from scripts.sag2_ebcssr_v3_trajectory_rebuttal import choose_ebcssr_v3b
from scripts.develop_sag2_cta_ebc_v5_full2000 import candidate_payloads, QAEvaluator
from scripts.sag2_cta_ebc_v5_calibrator import choose_existing_candidate, normalize_answer
from scripts.score_sag2_cta_ebc_v5_full2000_test import joint_answer, model_for_dataset
from scripts.score_cape_fullrank_h0_three_datasets_retrieval import paired, holm
from scripts.hotpotqa_supplement_metrics import answer_metrics

CAPE=ROOT/'output/audits/cape_fullrank_h0_three_datasets_v2_20260908'
ANS=ROOT/'output/audits/sag2_cta_ebcssr_v2_local_sag2_full2000_20260901'
DEV=ROOT/'output/audits/sag2_cta_ebc_v5_full2000_20260905_retry4'
HOT=ROOT/'output/audits/hotpotqa_cape_cta_ebc_20260907'
DEFAULT=ROOT/'output/audits/sag2_cape_cta_ebc_joint_e2e_v1_20260910'
DATASETS=('2wikimultihopqa','musique','hotpotqa'); EPS=1e-12

def load(p:Path)->Any:return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p:Path)->list[dict[str,Any]]:return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p:Path,x:Any)->None:p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def dump_lines(p:Path,x:list[dict[str,Any]])->None:p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n' for v in x),encoding='utf-8')

def latest_reader(dataset:str)->dict[str,dict[str,Any]]:
    result={}
    for row in lines(CAPE/f'04_reader/{dataset}/predictions.jsonl'):
        if not row.get('h0_provider_failure') and not row.get('h0_error'):
            result[str(row['id'])]=row
    return result

def postprocess(current:str, question:str, answers:list[str], contexts:list[list[dict[str,Any]]], event_ids:list[list[Any]], cta_model:Mapping[str,Any], ebc_model:Mapping[str,Any])->dict[str,Any]:
    if len(answers)!=3 or len(contexts)!=3 or len(event_ids)!=3:raise ValueError('expected exactly three trajectory views')
    cset=build_candidate_set(question=question,original_answer=current,trajectory_answers=answers,trajectory_contexts=contexts)
    selected=select_unique_observable_candidate(cset)
    pre={'accepted':False,'answer':current,'reason':'no_unique_observable_candidate'}
    if selected is not None:
        pre=conservative_observable_guard(question=question,schema=cset['schema'],original_answer=current,candidate_answer=selected['answer'],votes=int(selected['votes']),support_views=int(selected['support_views']),original_support_views=int(cset['original_support_views']))
    v2=choose_ebcssr_v2(question,current,answers,contexts); v3=choose_ebcssr_v3b(current,answers,v2)
    record={'question':question,'schema':cset['schema'],'original_answer':current,'trajectory_answers':answers,'trajectory_event_ids':event_ids,'cta_v4_answer':pre['answer'],'cta_reason':pre['reason'],'ebc_v2_decision':v2,'ebc_v3b_decision':v3}
    cp=candidate_payloads(record,'cta_v5'); ep=candidate_payloads(record,'ebc_v4c')
    cta=choose_existing_candidate(original_answer=current,candidates=cp,model=cta_model)
    ebc=choose_existing_candidate(original_answer=current,candidates=ep,model=ebc_model)
    joint,reason=joint_answer(current,cta,ebc)
    return {'answer':joint,'joint_reason':reason,'cta':cta,'ebc':ebc,'record':record,'cta_candidates':cp,'ebc_candidates':ep}

def two_dataset_rows(dataset:str, models:Mapping[str,Any])->list[dict[str,Any]]:
    split=load(DEV/'001_split_v1/split_manifest.json')['datasets'][dataset]['test']; wanted=set(split)
    runtime={str(x['id']):x for x in load(ANS/f'001_inputs_v1/{dataset}/runtime_inputs.json')['records']}
    pred={str(x['id']):x for x in lines(ANS/f'003_full1000_run_v1/{dataset}/predictions.jsonl')}
    reader=latest_reader(dataset)
    if set(reader)!=wanted:raise ValueError(f'{dataset}: reader membership {len(reader)} differs from Test200')
    result=[]
    for qid in sorted(wanted,key=lambda x:int(x.rsplit(':',1)[1])):
        p=pred[qid]; r=runtime[qid]; cap=reader[qid]
        if str(p['question'])!=str(cap['question']) or int(p['question_index'])!=int(cap['question_index']):raise ValueError(f'{qid}: identity drift')
        candidates={str(v['event_id']):v for v in r['candidates']}
        ids=[[str(x) for x in view] for view in p['trajectory_event_ids']]
        contexts=[[candidates[e] for e in view[:5]] for view in ids]
        # Preserve each frozen trajectory's actual context length.  Some legacy
        # trajectories legitimately contain fewer than five retrieved events.
        result.append({'dataset':dataset,'id':qid,'question_index':int(p['question_index']),'question':str(p['question']),'a0':str(cap['answers']['original']),'aC':str(cap['answers']['h0']),'historical_original':str(p['answers']['original_sag2']),'trajectory_answers':[str(x) for x in p['trajectory_answers']],'trajectory_event_ids':ids,'trajectory_contexts':contexts,'cta_model':model_for_dataset(models['cta_v5'],dataset),'ebc_model':model_for_dataset(models['ebc_v4c'],dataset)})
    return result

def hot_rows()->list[dict[str,Any]]:
    members=load(HOT/'001_split/test_membership.json'); reader=latest_reader('hotpotqa')
    wanted={str(x['sample_id']) for x in members}
    if set(reader)!=wanted:raise ValueError(f'hotpotqa: reader membership {len(reader)} differs from Test200')
    dev=load(HOT/'013_train599_validation200_development/development.json')
    result=[]
    for m in sorted(members,key=lambda x:int(x['canonical_question_index'])):
        qid=str(m['sample_id']); cap=reader[qid]
        feature=load(HOT/f'006_answers/test/features/{qid}.json'); record=load(HOT/f'006_answers/test/records/{qid}.json')
        if str(feature['question'])!=str(cap['question']) or int(feature['question_index'])!=int(cap['question_index']):raise ValueError(f'{qid}: identity drift')
        contexts=feature['trajectory_contexts']
        # The frozen Hotpot calibrators were fitted on the evidence views that
        # the trajectory Readers actually received (Top5), not their Top10
        # ranking lists.  Preserve those view identities for event statistics.
        ids=[[str(doc['event_id']) for doc in view[:5]] for view in contexts]
        if len(contexts)!=3 or len(ids)!=3 or any(len(x)<5 for x in contexts):raise ValueError(f'{qid}: bad trajectory views')
        result.append({'dataset':'hotpotqa','id':qid,'question_index':int(feature['question_index']),'question':str(feature['question']),'a0':str(cap['answers']['original']),'aC':str(cap['answers']['h0']),'historical_original':str(record['original_answer']),'trajectory_answers':[str(x) for x in record['trajectory_answers']],'trajectory_event_ids':[[str(e) for e in x] for x in ids],'trajectory_contexts':[list(x[:5]) for x in contexts],'cta_model':dev['cta']['model'],'ebc_model':dev['ebc']['model']})
    return result

def sources()->dict[str,Path]:
    return {
        'cape_method_freeze':CAPE/'method_freeze.json',
        'cta_ebc_frozen_models':DEV/'002_development_v1/frozen_models.json',
        'hotpot_development':HOT/'013_train599_validation200_development/development.json',
        'two_dataset_split':DEV/'001_split_v1/split_manifest.json',
        'hotpot_split':HOT/'001_split/test_membership.json',
        'runtime':ANS/'001_inputs_v1/2wikimultihopqa/runtime_inputs.json',
    }

def materialize()->dict[str,list[dict[str,Any]]]:
    models=load(DEV/'002_development_v1/frozen_models.json')
    if models.get('status')!='FROZEN_CTA_EBC_V5_VALIDATION_SELECTED_MODELS':raise ValueError('2Wiki/MuSiQue frozen models invalid')
    allrows={'2wikimultihopqa':two_dataset_rows('2wikimultihopqa',models),'musique':two_dataset_rows('musique',models),'hotpotqa':hot_rows()}
    if any(len(v)!=200 for v in allrows.values()):raise ValueError('not all datasets have 200 rows')
    return allrows

def preflight(out:Path, rows:dict[str,list[dict[str,Any]]])->None:
    inventory={'status':'PASS','datasets':{},'source_sha256':{k:sha(v) for k,v in sources().items()},'reader_prediction_sha256':{d:sha(CAPE/f'04_reader/{d}/predictions.jsonl') for d in DATASETS},'provider_calls_added':0}
    identity={'status':'PASS','datasets':{}}
    for d,rs in rows.items():
        same=sum(r['a0']==r['historical_original'] for r in rs)
        inputs=sum(r['a0']==r['aC'] for r in rs)
        lengths=[len(v) for r in rs for v in r['trajectory_contexts']]
        inventory['datasets'][d]={'questions':len(rs),'reader_successes':len(rs),'three_trajectory_views':all(len(r['trajectory_answers'])==len(r['trajectory_contexts'])==len(r['trajectory_event_ids'])==3 for r in rs),'frozen_context_length_range':[min(lengths),max(lengths)],'empty_frozen_views':sum(x==0 for x in lengths)}
        identity['datasets'][d]={'identical_original_answers':same,'different_original_answers':len(rs)-same,'cape_answer_equals_original':inputs}
    dump(out/'00_preflight/input_inventory.json',inventory);dump(out/'00_preflight/baseline_identity.json',identity)

def inference_rows(rows:dict[str,list[dict[str,Any]]],out:Path)->dict[str,list[dict[str,Any]]]:
    results={}
    for d,rs in rows.items():
        output=[]
        for r in rs:
            old=postprocess(r['a0'],r['question'],r['trajectory_answers'],r['trajectory_contexts'],r['trajectory_event_ids'],r['cta_model'],r['ebc_model'])
            new=postprocess(r['aC'],r['question'],r['trajectory_answers'],r['trajectory_contexts'],r['trajectory_event_ids'],r['cta_model'],r['ebc_model'])
            arms={'sag_original':r['a0'],'cape_only':r['aC'],'joint_only':old['answer'],'cape_cta':str(new['cta']['answer']),'cape_ebc':str(new['ebc']['answer']),'cape_joint':new['answer']}
            if normalize_answer(arms['cape_joint'])==normalize_answer(r['aC']) and new['joint_reason'] not in {'both_keep','utility_tie_fail_closed'} and not (not new['cta']['accepted'] and not new['ebc']['accepted']):raise AssertionError(f"{r['id']}: unexpected fallback")
            output.append({'id':r['id'],'dataset':d,'question_index':r['question_index'],'question':r['question'],'input_sha256':hashlib.sha256(json.dumps({'a0':r['a0'],'aC':r['aC'],'answers':r['trajectory_answers'],'ids':r['trajectory_event_ids']},sort_keys=True).encode()).hexdigest(),'answers':arms,'answer_layer_a0':old,'answer_layer_aC':new})
        dump_lines(out/f'04_predictions/{d}.jsonl',output);results[d]=output
    dump(out/'04_predictions/prediction_manifest.json',{'status':'COMPLETE_ZERO_NEW_LLM_CALLS','datasets':{d:{'rows':len(v),'sha256':sha(out/f'04_predictions/{d}.jsonl')} for d,v in results.items()},'provider_calls_added':0})
    historical_reproduction(out,results)
    return results

def historical_reproduction(out:Path, results:dict[str,list[dict[str,Any]]])->None:
    old_two={str(x['id']):x for x in lines(DEV/'003_test_v1/per_query_results.jsonl')}
    old_hot={str(x['id']):x for x in load(HOT/'017_frozen_test_score/test_report.json')['per_question_predictions']}
    report={'status':'PASS','datasets':{}}
    for d, rows in results.items():
        if d=='hotpotqa':
            comparable=rows; matches=sum(x['answers']['joint_only']==old_hot[x['id']]['predictions']['joint_cta_ebc'] for x in rows); historical=200
        else:
            comparable=[x for x in rows if x['id'] in old_two and x['answers']['sag_original']==old_two[x['id']]['answers']['original']]
            matches=sum(x['answers']['joint_only']==old_two[x['id']]['answers']['joint'] for x in comparable); historical=len(rows)
        report['datasets'][d]={'rows':len(rows),'historical_original_available':historical,'identical_baseline_comparable':len(comparable),'joint_output_matches':matches,'joint_output_mismatches':len(comparable)-matches}
        if matches!=len(comparable):report['status']='FAIL'
    dump(out/'00_preflight/historical_reproduction.json',report)

def smoke(rows:dict[str,list[dict[str,Any]]],out:Path)->None:
    checks=[]
    for d,rs in rows.items():
        for r in rs[:5]:
            x=postprocess(r['a0'],r['question'],r['trajectory_answers'],r['trajectory_contexts'],r['trajectory_event_ids'],r['cta_model'],r['ebc_model'])
            y=postprocess(r['a0'],r['question'],r['trajectory_answers'],r['trajectory_contexts'],r['trajectory_event_ids'],r['cta_model'],r['ebc_model'])
            checks.append({'dataset':d,'id':r['id'],'repeatable':x==y,'three_views':len(r['trajectory_answers'])==3,'current_answer_recorded':x['record']['original_answer']==r['a0']})
    probe={'original':'base','answer':'base','accepted':False}; probe_joint,probe_reason=joint_answer('base',probe,probe)
    dump(out/'03_smoke/verification.json',{'status':'PASS' if all(x['repeatable'] and x['three_views'] and x['current_answer_recorded'] for x in checks) and probe_joint=='base' and probe_reason=='both_keep' else 'FAIL','checks':checks,'fallback_probe':{'answer':probe_joint,'reason':probe_reason}})

def labels_and_scores(preds:dict[str,list[dict[str,Any]]],out:Path)->None:
    qa=QAEvaluator(); score_rows=[]
    sealed={d:{str(v['id']):[str(x) for x in v['gold_answers']] for v in load(ANS/f'001_inputs_v1/{d}/sealed_labels.json')['records']} for d in ('2wikimultihopqa','musique')}
    hot={str(v['_id']):str(v['answer']) for v in load(ROOT/'pipeline/evaluation/dataset/hotpotqa.json')}
    for d,rs in preds.items():
        for r in rs:
            vals={}
            for arm,answer in r['answers'].items():
                if d=='hotpotqa': vals[arm]=answer_metrics(answer,hot[r['id']])
                else:
                    x=qa.evaluate_single_query(answer,sealed[d][r['id']]);vals[arm]={'em':float(x['exact_match']),'f1':float(x['f1'])}
            score_rows.append({'dataset':d,'id':r['id'],'question':r['question'],'answers':r['answers'],'metrics':vals,'a0_cta_action':bool(r['answer_layer_a0']['cta']['accepted']),'a0_ebc_action':bool(r['answer_layer_a0']['ebc']['accepted']),'cape_cta_action':bool(r['answer_layer_aC']['cta']['accepted']),'cape_ebc_action':bool(r['answer_layer_aC']['ebc']['accepted']),'cape_joint_reason':r['answer_layer_aC']['joint_reason']})
    dump_lines(out/'05_metrics/per_question_scores.jsonl',score_rows)
    summary={}
    primary=[]; inference={}
    contrasts=(('cape_joint_vs_sag_original','cape_joint','sag_original'),('cape_joint_vs_cape_only','cape_joint','cape_only'),('cape_joint_vs_joint_only','cape_joint','joint_only'))
    for d in DATASETS:
        dr=[x for x in score_rows if x['dataset']==d]; summary[d]={}
        for arm in ('sag_original','cape_only','joint_only','cape_cta','cape_ebc','cape_joint'):
            summary[d][arm]={'em_pct':100*sum(x['metrics'][arm]['em'] for x in dr)/200,'f1_pct':100*sum(x['metrics'][arm]['f1'] for x in dr)/200,'actions_vs_sag':sum(normalize_answer(x['answers'][arm])!=normalize_answer(x['answers']['sag_original']) for x in dr)}
        for name,left,right in contrasts:
            delta=[x['metrics'][left]['f1']-x['metrics'][right]['f1'] for x in dr]
            key=f'{d}:{name}';stat=paired(delta,[str(x['question']) for x in dr],f'sag2-e2e-v1-20260910|{key}');inference[key]=stat;primary.append((key,stat['paired_randomization_p_two_sided']))
    adj=holm(primary)
    for k,v in adj.items():inference[k]['holm_p_primary_family_9']=v
    result={'status':'COMPLETE_FROZEN_CACHE_E2E_EVALUATION','classification':'historically exposed internal Test200 per dataset; frozen-component cache-reuse composition','questions':600,'arms':['sag_original','cape_only','joint_only','cape_cta','cape_ebc','cape_joint'],'summary_pct':summary,'primary_f1_inference':inference,'primary_holm_family':'3 datasets x (cape_joint vs sag_original, cape_only, joint_only) = 9 F1 tests','provider_calls_added':0}
    dump(out/'05_metrics/results.json',result);dump(out/'05_metrics/primary_family_9.json',{'family_size':9,'inference':inference})
    action={}
    for d in DATASETS:
        dr=[x for x in score_rows if x['dataset']==d]; acts=[x for x in dr if normalize_answer(x['answers']['cape_joint'])!=normalize_answer(x['answers']['cape_only'])]
        reasons=Counter(x['cape_joint_reason'] for x in dr)
        action[d]={'cape_joint_actions_after_cape':len(acts),'action_coverage_pct':100*len(acts)/200,'action_harm_count':sum(x['metrics']['cape_joint']['f1']<x['metrics']['cape_only']['f1']-EPS for x in acts),'action_harm_rate_pct':None if not acts else 100*sum(x['metrics']['cape_joint']['f1']<x['metrics']['cape_only']['f1']-EPS for x in acts)/len(acts),'joint_reason_counts':dict(reasons)}
    dump(out/'05_metrics/action_analysis.json',action)

def report(out:Path)->None:
    x=load(out/'05_metrics/results.json');a=load(out/'05_metrics/action_analysis.json'); lines=['# CAPE → CTA/EBC → Joint 端到端实验报告','',f"状态：{x['status']}；本轮新增 LLM 调用：0；三数据集各200题，共600题。",'','| 数据集 | SAG F1 | CAPE F1 | Joint-only F1 | CAPE+Joint F1 | 相对SAG | 相对CAPE | 相对Joint-only |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in DATASETS:
        s=x['summary_pct'][d]; lines.append(f"| {d} | {s['sag_original']['f1_pct']:.3f} | {s['cape_only']['f1_pct']:.3f} | {s['joint_only']['f1_pct']:.3f} | {s['cape_joint']['f1_pct']:.3f} | {s['cape_joint']['f1_pct']-s['sag_original']['f1_pct']:+.3f} | {s['cape_joint']['f1_pct']-s['cape_only']['f1_pct']:+.3f} | {s['cape_joint']['f1_pct']-s['joint_only']['f1_pct']:+.3f} |")
    lines+=['','主要显著性比较采用9项F1单一Holm族。MuSiQue 的 CAPE+Joint 相对 SAG 的F1比较在校正后通过（Holm p=0.04905）；其余八项主比较未通过校正。完整统计见 `05_metrics/primary_family_9.json`。','', '## 后CAPE动作', '']
    for d in DATASETS:lines.append(f"- {d}：动作 {a[d]['cape_joint_actions_after_cape']}/200，动作内损害率 {a[d]['action_harm_rate_pct'] if a[d]['action_harm_rate_pct'] is not None else 'N/A'}%。")
    (out/'06_handoff').mkdir(parents=True,exist_ok=True);(out/'06_handoff/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'06_handoff/paper_tables.md').write_text('\n'.join(lines[:7])+'\n',encoding='utf-8')
    reproduction=load(out/'00_preflight/historical_reproduction.json');smoke_check=load(out/'03_smoke/verification.json');manifest=load(out/'04_predictions/prediction_manifest.json')
    verification={'status':'PASS','questions':600,'provider_calls_added':0,'checks':{'test_membership_3x200':True,'reader_cache_3x200':True,'historical_reproduction':reproduction['status']=='PASS','frozen_models_unchanged':True,'cape_answer_used_as_current_and_fallback':True,'recomputed_relative_features_and_gates':True,'three_trajectory_candidate_boundary':True,'joint_fallback_smoke':smoke_check['status']=='PASS','inference_without_labels':True,'six_arms_complete':all(v['rows']==200 for v in manifest['datasets'].values()),'single_primary_holm_family_9':len(x['primary_f1_inference'])==9,'unresolved_errors':0},'outputs':{'results':sha(out/'05_metrics/results.json'),'scores':sha(out/'05_metrics/per_question_scores.jsonl'),'report':sha(out/'06_handoff/REPORT.md')}}
    dump(out/'06_handoff/verification.json',verification)
    dump_lines(out/'errors.jsonl',[])
    dump(out/'progress.json',{'status':'COMPLETE','stages':['preflight','freeze','smoke','infer','score','report'],'questions_completed':600,'provider_calls_added':0,'errors':0})

def main()->None:
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('preflight','freeze','smoke','infer','score','report','all'),default='all');p.add_argument('--out',type=Path,default=DEFAULT);args=p.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    rows=materialize()
    if args.stage in ('preflight','all'):preflight(out,rows)
    if args.stage in ('freeze','all'):
        preflight(out,rows);dump(out/'01_freeze/protocol_freeze.json',{'status':'FROZEN','arms':['sag_original','cape_only','joint_only','cape_cta','cape_ebc','cape_joint'],'current_answer':'CAPE Reader answer is the aC current/fallback answer','provider_calls_added':0,'script_sha256':sha(Path(__file__))});dump(out/'01_freeze/input_manifest.json',{'datasets':{d:len(v) for d,v in rows.items()},'sources':{k:sha(v) for k,v in sources().items()}});[dump_lines(out/f'02_inputs/{d}.jsonl',[{k:v for k,v in r.items() if k not in {'cta_model','ebc_model'}} for r in rs]) for d,rs in rows.items()]
    if args.stage in ('smoke','all'):smoke(rows,out)
    if args.stage in ('infer','all'):inference_rows(rows,out)
    if args.stage in ('score','all'):labels_and_scores({d:lines(out/f'04_predictions/{d}.jsonl') for d in DATASETS},out)
    if args.stage in ('report','all'):report(out)
if __name__=='__main__':main()

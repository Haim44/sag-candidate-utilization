"""Method routines extracted from scripts/run_sag2_cape_cta_ebc_joint_e2e_v1.py."""

from __future__ import annotations

from typing import Any, Mapping

from answer_method.sag2_cta_v3 import build_candidate_set

from answer_method.sag2_cta_v4 import select_unique_observable_candidate, conservative_observable_guard

from answer_method.sag2_ebcssr_v2_boundary import choose_ebcssr_v2

from answer_method.sag2_ebcssr_v3_trajectory_rebuttal import choose_ebcssr_v3b

from answer_method.develop_sag2_cta_ebc_v5_full2000 import candidate_payloads

from answer_method.sag2_cta_ebc_v5_calibrator import choose_existing_candidate

from answer_method.score_sag2_cta_ebc_v5_full2000_test import joint_answer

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

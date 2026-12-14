#!/usr/bin/env python3
"""Verify legacy fixed HN supervision against ALL frozen-teacher negatives."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from utils.entrypoints import load_resources
from utils import runtime
from utils.checkpoints import sha256
from datasets.semantic_cache import HardNegativeCache,semantic_provenance
from utils.observation_cache import ObservationCache,frontend_contract,unroll_observations
from models.frontend.sac.sac import SAC
from models.factory import initialize_model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resources',default='resources.local.json');p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(1)
    r=load_resources(a.resources)
    args=SimpleNamespace(config=r.get('config',str(ROOT/'configs/frontend.yml')),dataset=r['dataset'],
        drive_checkpoint=r['drive_checkpoint'],visual_checkpoint=r['visual_checkpoint'],micro_batch_size=4)
    cfg=runtime.load_runtime_config(args,torch.device('cpu'));cfg.ENV.output_shape=[60,80]
    train,_=runtime.setup_raw_video_loaders(cfg,batch_size=4,num_workers=0,seed=2026);ds=train.dataset
    contract=semantic_provenance(stage1_checkpoint=r['stage1_checkpoint'],drive_checkpoint=r['drive_checkpoint'],
        config=args.config,dataset=r['dataset'],visual_checkpoint=r['visual_checkpoint'])
    hn=HardNegativeCache(r['hn_cache'],ds,expected_provenance=contract,_attesting_legacy=True)
    agent=SAC(cfg.SAC,device=torch.device('cpu'));agent.load_models_from_file(r['drive_checkpoint'])
    runtime.configure_stage1_drive_encoder(agent)
    stage=torch.load(r['stage1_checkpoint'],map_location='cpu',weights_only=False)
    agent.policy_accident.load_state_dict(stage['policy_accident_state_dict'],strict=True)
    agent.policy_accident.eval();agent.policy_fixation.eval()
    teacher=initialize_model(stage,'cpu');teacher.eval()
    cache=ObservationCache(Path(r['observation_cache'])/'train',ds,frontend_contract(cfg,args,agent))
    rows=[i for i,y in enumerate(ds.labels) if y==0];expected=[];actual=[]
    with torch.no_grad():
        for start in range(0,len(rows),64):
            ids=rows[start:start+64];info=torch.tensor(np.stack([ds.gather_info(i) for i in ids]))
            h=unroll_observations(agent,cache.lookup(info),require_grad=False)
            _,logits=teacher.future3(h);actual.append(logits.sigmoid().numpy())
            expected.append(np.stack([hn.data['teacher_score'][hn.index[(ds.data_list[i],ds.clips[i][0])]] for i in ids]))
    actual=np.concatenate(actual);expected=np.concatenate(expected)
    close=bool(np.allclose(actual,expected,atol=2e-5,rtol=2e-4));difference=int(((actual>=.4)!=(expected>=.4)).sum())
    if not close or difference:raise ValueError('Legacy HN teacher does not match these resources')
    result=dict(schema='paper_semantic_attestation_v1',cache_sha256=sha256(r['hn_cache']),provenance=contract,
        verification=dict(all_negative_scores_recomputed=True,allclose=close,
            candidate_mask_differences=difference,negative_positions=int(actual.size),
            max_abs_error=float(np.abs(actual-expected).max()),atol=2e-5,rtol=2e-4),
        qwen_all_candidates_retained=hn.all_pass,semantic_screening_efficacy_verified=False,
        initialization_semantics=stage.get('training_semantics','legacy_stage1_micro_mean_fp32'))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

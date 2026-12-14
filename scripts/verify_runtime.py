#!/usr/bin/env python3
"""Read-only real-video audit; writes only to a fresh --output_dir.
Uses the trainer CLI; --checkpoint optionally verifies a trained MVP.
"""
from __future__ import annotations
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from scripts.joint_training import arguments, stage1_helpers
from models.factory import initialize_model
from datasets.semantic_cache import HardNegativeCache
from utils.checkpoints import FORMAT, sha256

def main():
    args=arguments();args.micro_batch_size=1
    out=Path(args.output_dir)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    helper=stage1_helpers();device=torch.device(args.device);cfg=helper.load_runtime_config(args,device)
    from models.frontend.environment import DashCamEnv
    from models.frontend.sac.sac import SAC
    env=DashCamEnv(cfg.ENV,device=device);env.set_model(pretrained=True,weight_file=cfg.ENV.env_model)
    env.observe_model.requires_grad_(False);env.observe_model.eval();cfg.ENV.output_shape=env.output_shape
    train,val=helper.setup_raw_video_loaders(cfg,batch_size=1,num_workers=0,seed=args.seed)
    stage=torch.load(args.stage1_checkpoint,map_location='cpu',weights_only=False)
    agent=SAC(cfg.SAC,device=device);agent.load_models_from_file(args.drive_checkpoint)
    original_fix={n:p.clone() for n,p in agent.policy_fixation.state_dict().items()}
    helper.configure_stage1_drive_encoder(agent)
    agent.policy_accident.load_state_dict(stage['policy_accident_state_dict'],strict=True)
    assert all(torch.equal(p,original_fix[n]) for n,p in agent.policy_fixation.state_dict().items())
    model=initialize_model(stage,device)
    assert all(torch.equal(p.cpu(),stage['policy_accident_state_dict'][n]) for n,p in agent.policy_accident.state_dict().items())
    audit={'stage1_encoder_exact_restore':True,'fixation_not_overwritten_by_stage1':True}
    for n,p in model.state_dict().items():
        if n.startswith(('future3.','risk_tcn.','interval.')):
            assert torch.equal(p.cpu(),stage['time_risk_state_dict'][n])
    audit['stage1_temporal_exact_restore']=True
    audit['stage1_sha256']=sha256(args.stage1_checkpoint)
    if args.checkpoint:
        ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False);assert ck['format']==FORMAT
        audit['checkpoint_sha256']=sha256(args.checkpoint);audit['checkpoint_epoch']=ck['epoch']
        model.load_state_dict(ck['model_state_dict'],strict=True);agent.policy_accident.load_state_dict(ck['policy_accident_state_dict'],strict=True)
    # Check every manifest label and cached raw-frame position without decoding videos.
    from datasets.semantic_cache import semantic_provenance
    binding=semantic_provenance(stage1_checkpoint=args.stage1_checkpoint,drive_checkpoint=args.drive_checkpoint,
        config=args.config,dataset=args.dataset,visual_checkpoint=cfg.ENV.env_model)
    cache=HardNegativeCache(args.hn_cache,train.dataset,expected_provenance=binding,attestation=args.hn_attestation)
    errors=0
    for ds in [train.dataset,val.dataset]:
        for i,y in enumerate(ds.labels):
            info=ds.gather_info(i);frames=int(round(float(info[6])*30))
            if y:errors+=frames!=int(ds.toas[i]-ds.clips[i][0])
    assert errors==0
    audit.update(train_clips=len(train.dataset),validation_clips=len(val.dataset),all_manifest_toa_roundtrip_errors=errors,hn_clips=len(cache.index),hn_steps=cache.steps,hn_all_candidates_retained=cache.all_pass)
    agent.policy_accident.eval();agent.policy_fixation.eval();model.eval()
    video,_,coords,info=next(iter(val))
    with torch.no_grad():
        h,*_=helper.unroll_shared_states(env,agent,video,coords,info,require_grad=False)
        baseline=model(h,include_base=False)
        corrupted=video.clone();corrupted[:,15:]=0
        h2,*_=helper.unroll_shared_states(env,agent,corrupted,coords,info,require_grad=False)
        changed=model(h2,include_base=False)
        audit['future_frame_prefix_max_error']={k:float((baseline[k][:,:15]-changed[k][:,:15]).abs().max()) for k in ['warning_prob','final_future3_prob','interval_prob']}
        for v in audit['future_frame_prefix_max_error'].values():assert v<1e-6
        audit['future_frame_suffix_change']=float((h[:,15:]-h2[:,15:]).abs().max());assert audit['future_frame_suffix_change']>1e-6
        fake=info.clone();fake[:,4]=1-fake[:,4];fake[:,5:]=-123
        # GT fixation, class and TOA are excluded from the actual forward path.
        h3,*_=helper.unroll_shared_states(env,agent,video,torch.zeros_like(coords),fake,require_grad=False)
        audit['gt_metadata_hidden_max_error']=float((h-h3).abs().max());assert audit['gt_metadata_hidden_max_error']<1e-6
        agent.policy_accident.mean_linear.weight.zero_();agent.policy_accident.mean_linear.bias.fill_(100)
        h4,*_=helper.unroll_shared_states(env,agent,video,coords,info,require_grad=False)
        audit['unused_legacy_readout_hidden_max_error']=float((h-h4).abs().max());assert audit['unused_legacy_readout_hidden_max_error']<1e-6
    audit['passed']=True
    (out/'runtime_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2));env.close()
if __name__=='__main__':main()

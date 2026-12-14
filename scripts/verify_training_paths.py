#!/usr/bin/env python3
"""Stage3 real-video equivalence audit. Never publishes a full training cache."""
from __future__ import annotations
import sys,argparse,json,copy,hashlib,traceback,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from scripts.joint_training import stage1_helpers, encode_shared_states
from models.factory import initialize_model
from datasets.semantic_cache import HardNegativeCache
from datasets.targets import make_batch, precise_targets
from losses.joint import denominators, joint_loss
from utils.checkpoints import rng_state, restore_rng, atomic_save, sha256
from utils.observation_cache import frontend_contract, capture_observations, finish_cache, ObservationCache, ObservationDataset, atomic_json

# Tolerances are fixed before running. Float32 CNN outputs can vary with batch
# shape; report actual maxima, not just pass/fail. RNG/frozen tensors are exact.
TOLERANCES={'observations':(2e-6,2e-5),'features':(2e-5,2e-4),
    'losses':(2e-6,2e-5),'gradients':(1e-5,5e-4),'parameters':(2e-6,2e-5),
    'optimizer':(1e-6,1e-4)}

def compare_tensors(a,b,kind,path=''):
    if a is None or b is None:
        assert a is None and b is None,path;return 0.
    if isinstance(a,dict):
        assert set(a)==set(b),path
        return max([compare_tensors(a[k],b[k],kind,path+'/'+str(k)) for k in a]+[0.])
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        return max([compare_tensors(x,y,kind,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b))]+[0.])
    if torch.is_tensor(a):
        assert a.shape==b.shape,path
        if not a.dtype.is_floating_point:
            assert torch.equal(a,b),path;return 0.
        atol,rtol=TOLERANCES[kind]
        torch.testing.assert_close(a,b,atol=atol,rtol=rtol,msg=path)
        return float((a-b).abs().max()) if a.numel() else 0.
    assert a==b,(path,a,b);return 0.

def state_hash(module):
    h=hashlib.sha256()
    for n,p in module.state_dict().items():h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(cpu_tree(v) for v in value)
    return copy.deepcopy(value)

def main(args,out,report):
    helper=stage1_helpers();device=torch.device(args.device);torch.manual_seed(2026)
    cfg=helper.load_runtime_config(args,device)
    from models.frontend.environment import DashCamEnv
    from models.frontend.sac.sac import SAC
    env=DashCamEnv(cfg.ENV,device=device);env.set_model(pretrained=True,weight_file=cfg.ENV.env_model)
    env.observe_model.requires_grad_(False);env.observe_model.eval();cfg.ENV.output_shape=env.output_shape
    train,_=helper.setup_raw_video_loaders(cfg,batch_size=4,num_workers=0,seed=2026)
    ds=train.dataset
    agent=SAC(cfg.SAC,device=device);agent.load_models_from_file(args.drive_checkpoint)
    encoder=helper.configure_stage1_drive_encoder(agent)
    stage=torch.load(args.stage1_checkpoint,map_location='cpu',weights_only=False)
    model=initialize_model(stage,device)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert ck.get('format')=='paper_joint_mvp_v1' and ck['epoch']>=1
    from datasets.semantic_cache import semantic_provenance
    binding=semantic_provenance(stage1_checkpoint=args.stage1_checkpoint,drive_checkpoint=args.drive_checkpoint,config=args.config,dataset=args.dataset,visual_checkpoint=cfg.ENV.env_model)
    hn=HardNegativeCache(args.hn_cache,ds,expected_provenance=binding,attestation=args.hn_attestation)
    # Four distinct positive sources and four distinct effective HN sources.
    positives=[];negatives=[];seen_p=set();seen_n=set()
    for i,(v,y) in enumerate(zip(ds.data_list,ds.labels)):
        if y and v not in seen_p and len(positives)<4:positives.append(i);seen_p.add(v)
        row=hn.index[(v,int(ds.clips[i][0]))]
        if not y and v not in seen_n and hn.data['hard_negative_weight'][row].sum()>0 and len(negatives)<4:
            negatives.append(i);seen_n.add(v)
    assert len(positives)==len(negatives)==4
    selected=[j for pair in zip(positives,negatives) for j in pair]
    params=[p for p in model.parameters() if p.requires_grad]+encoder
    named=[('student.'+n,p) for n,p in model.named_parameters() if p.requires_grad]+[('encoder.'+n,p) for n,p in agent.policy_accident.named_parameters() if p.requires_grad]
    assert [id(p) for _,p in named]==[id(p) for p in params] and len(params)==71
    optimizer=torch.optim.AdamW(params,lr=ck['args']['lr'],weight_decay=ck['args']['weight_decay'])
    gen=torch.Generator()
    def reset(saved=ck):
        model.load_state_dict(saved['model_state_dict'],strict=True)
        agent.policy_accident.load_state_dict(saved['policy_accident_state_dict'],strict=True)
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer_state_dict']))
        restore_rng(saved['rng'],gen)
        model.train();agent.policy_accident.train();agent.policy_fixation.eval();optimizer.zero_grad(set_to_none=True)
    reset();front=frontend_contract(cfg,args,agent)
    # Extract 8 clips in batches of 4; train audit uses 7 shuffled clips, hence
    # its tail batch of 3 reads observations extracted with batch size 4.
    build_loader=DataLoader(Subset(ds,selected),batch_size=4,shuffle=False)
    chunks=[];infos=[]
    for video,_,coords,info in build_loader:
        chunks.append(capture_observations(env,agent,video,coords,info,helper));infos.append(info.numpy())
    cache_dir=out/'partial_train';cache_dir.mkdir()
    np.save(cache_dir/'observations.npy',torch.cat(chunks).numpy())
    finish_cache(cache_dir,ds,front,np.concatenate(infos),np.asarray(selected),0.)
    cache=ObservationCache(cache_dir,ds,front,allow_partial=True)
    assert not cache.manifest['complete']
    subset=Subset(ds,selected[:7])
    frozen_before={'visual':state_hash(env.observe_model),'fixation':state_hash(agent.policy_fixation),
        'reference':state_hash(model.risk_tcn.reference_linear),'base':state_hash(model.base_accident)}
    groups={'encoder':encoder,'future3':list(model.future3.parameters()),'tcn':list(model.risk_tcn.parameters()),
        'interval':list(model.interval.parameters()),'fusion':list(model.fusion.parameters()),'final':list(model.shn_predictor.parameters())}
    def loader(cached):
        raw=DataLoader(subset,batch_size=4,shuffle=True,generator=gen,num_workers=0)
        if not cached:return raw
        # Explicit partial audit only; formal cached_loader still refuses partial caches.
        return DataLoader(ObservationDataset(subset,cache),batch_size=4,sampler=raw.sampler,generator=gen,num_workers=0)
    def update(cached,probe=False):
        batches=list(loader(cached));assert [len(b[3]) for b in batches]==[4,3]
        assert all(b[0].ndim==(3 if cached else 5) for b in batches),'Cache loader bypassed observation data'
        labels=[make_batch(info,30,5,1,hn.lookup(info),'cpu') for _,_,_,info in batches]
        den={k:sum(denominators(b)[k] for b in labels) for k in denominators(labels[0])}
        assert den['interval']>0 and den['hard_negative']>0
        optimizer.zero_grad(set_to_none=True)
        result={'observations':[],'features':[],'losses':[],'final_only_gradients':[],
            'final_only_norms':[],'info':[b[3].clone() for b in batches],'denominators':den}
        original=env.observe
        for (video,_,coords,info),b in zip(batches,labels):
            recorded=[]
            def observe(*a,**kw):
                value=original(*a,**kw);recorded.append(value.detach().cpu().clone());return value
            if not cached:env.observe=observe
            try:h=encode_shared_states(env,agent,video,coords,info,helper,require_grad=True)
            finally:env.observe=original
            obs=video.clone() if cached else torch.stack(recorded,dim=1)
            b={k:v.to(device) for k,v in b.items()}
            prediction=model(h,include_base=False)
            result['observations'].append(obs)
            result['features'].append({k:cpu_tree(prediction[k]) for k in ['shared_states','future3_feature','future3_logit','tcn_feature','tcn_logit','interval_logits','interval_prob','interval_risk','risk_enhanced_state','shn_feature','warning_logit','final_future3_logit','warning_prob','final_future3_prob']})
            if probe:
                t=precise_targets(b);micro_grads={};micro_norms={}
                for output,target in [('warning_logit','warning'),('final_future3_logit','future3')]:
                    element=torch.nn.functional.binary_cross_entropy_with_logits(prediction[output],t[target],reduction='none')
                    loss=(element*t['mask']).sum()/t['mask'].sum()
                    grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                    micro_grads[output]={n:cpu_tree(g) for (n,_),g in zip(named,grads)}
                    by_id={id(p):g for p,g in zip(params,grads)}
                    norms={name:sum(float(by_id[id(p)].detach().abs().sum()) for p in ps if p.requires_grad and by_id[id(p)] is not None) for name,ps in groups.items()}
                    assert all(np.isfinite(v) and v>0 for v in norms.values()),(output,norms)
                    for n,p in named:
                        if n.startswith('encoder.'):
                            assert by_id[id(p)] is not None and torch.isfinite(by_id[id(p)]).all() and by_id[id(p)].abs().sum()>0,(output,n)
                    micro_norms[output]=norms
                result['final_only_gradients'].append(micro_grads);result['final_only_norms'].append(micro_norms)
            losses=joint_loss(prediction,b,den);assert all(torch.isfinite(v) for v in losses.values())
            result['losses'].append(cpu_tree(losses));losses['total'].backward()
        result['gradients']={n:cpu_tree(p.grad) for n,p in named}
        assert all(g is not None and torch.isfinite(g).all() for g in result['gradients'].values())
        result['gradient_norm']=float(torch.nn.utils.clip_grad_norm_(params,ck['args']['grad_clip'],error_if_nonfinite=True))
        optimizer.step()
        result['parameters']={n:cpu_tree(p) for n,p in named}
        result['optimizer']=cpu_tree(optimizer.state_dict())
        result['rng']=cpu_tree(rng_state(gen))
        result['frozen']={'visual':state_hash(env.observe_model),'fixation':state_hash(agent.policy_fixation),
            'reference':state_hash(model.risk_tcn.reference_linear),'base':state_hash(model.base_accident)}
        assert result['frozen']==frozen_before
        return result
    reset();raw=update(False,probe=True);atomic_save(out/'raw_diagnostics.pt',raw)
    reset();cached=update(True,probe=True);atomic_save(out/'cached_diagnostics.pt',cached)
    errors={}
    compare_tensors(raw['info'],cached['info'],'observations','sample_order')
    assert raw['denominators']==cached['denominators']
    for key,kind in [('observations','observations'),('features','features'),('losses','losses'),
        ('final_only_gradients','gradients'),('gradients','gradients'),('parameters','parameters'),('optimizer','optimizer')]:
        errors[key]=compare_tensors(raw[key],cached[key],kind,key)
    assert raw['frozen']==cached['frozen']
    assert torch.equal(raw['rng']['torch'],cached['rng']['torch'])
    assert torch.equal(raw['rng']['sampler'],cached['rng']['sampler'])
    assert all(torch.equal(a,b) for a,b in zip(raw['rng']['cuda'],cached['rng']['cuda']))
    assert raw['rng']['python']==cached['rng']['python']
    assert raw['rng']['numpy'][0]==cached['rng']['numpy'][0] and np.array_equal(raw['rng']['numpy'][1],cached['rng']['numpy'][1]) and raw['rng']['numpy'][2:]==cached['rng']['numpy'][2:]
    # Actual parameter changes, not just non-None gradients.
    initial=dict(ck['model_state_dict']);initial.update({'encoder.'+k:v for k,v in ck['policy_accident_state_dict'].items()})
    update_norms={}
    for group,ps in groups.items():
        names=[n for n,p in named if any(p is q for q in ps)]
        change=sum(float((cached['parameters'][n]-initial[n if n.startswith('encoder.') else n[len('student.'):]]).abs().sum()) for n in names)
        assert np.isfinite(change) and change>0;update_norms[group]=change
    saved=dict(model_state_dict=cpu_tree(model.state_dict()),policy_accident_state_dict=cpu_tree(agent.policy_accident.state_dict()),
        optimizer_state_dict=cpu_tree(optimizer.state_dict()),rng=rng_state(gen),audit_only_not_epoch_boundary=True)
    atomic_save(out/'audit_step_checkpoint.pt',saved)
    uninterrupted=update(True)
    reloaded=torch.load(out/'audit_step_checkpoint.pt',map_location='cpu',weights_only=False)
    reset(reloaded);resumed=update(True)
    resume_error=compare_tensors(uninterrupted['parameters'],resumed['parameters'],'parameters','resumed_parameters')
    resume_optim_error=compare_tensors(uninterrupted['optimizer'],resumed['optimizer'],'optimizer','resumed_optimizer')
    assert torch.equal(uninterrupted['rng']['torch'],resumed['rng']['torch'])
    assert torch.equal(uninterrupted['rng']['sampler'],resumed['rng']['sampler'])
    assert all(torch.equal(a,b) for a,b in zip(uninterrupted['rng']['cuda'],resumed['rng']['cuda']))
    report.update(status='PASS',passed=True,stage=3,checkpoint_sha256=sha256(args.checkpoint),
        checkpoint_epoch=ck['epoch'],checkpoint_global_step=ck['global_step'],
        selected_manifest_rows=selected,training_samples=7,microbatch_sizes=[4,3],
        cache_extraction_batch_size=4,cache_rows=8,partial_cache=True,
        denominators=raw['denominators'],max_errors=errors,parameter_update_l1=update_norms,
        independent_final_loss_gradients=cached['final_only_norms'],encoder_parameter_tensors=16,
        cpu_cuda_sampler_rng_exact=True,frozen_parameters_exact=True,
        resume_parameter_max_error=resume_error,resume_optimizer_max_error=resume_optim_error,
        model_and_optimizer_next_step_restore_passed=True,tolerances=TOLERANCES,
        code_sha256={f:sha256(ROOT/f) for f in ['utils/observation_cache.py','scripts/joint_training.py','scripts/verify_training_paths.py']})
    env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/frontend.yml');p.add_argument('--dataset',default='data/DADA-2000')
    p.add_argument('--drive_checkpoint',default='resources/pretrained/sac_epoch_50.pt')
    p.add_argument('--stage1_checkpoint',default='runs/temporal/best_time_risk_init.pt')
    p.add_argument('--hn_cache',default='runs/semantic/semantic_hard_negative_cache_train.npz')
    p.add_argument('--checkpoint',default='runs/joint/best.pt')
    p.add_argument('--device',default='cuda:0');p.add_argument('--micro_batch_size',type=int,default=4)
    p.add_argument('--output_dir',required=True)
    p.add_argument('--visual_checkpoint',default='')
    p.add_argument('--hn_attestation',default='')
    args=p.parse_args()
    out=Path(args.output_dir)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);report={'passed':False,'status':'RUNNING','tolerances':TOLERANCES}
    start=time.perf_counter()
    try:main(args,out,report)
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        report['audit_seconds']=time.perf_counter()-start
        atomic_json(out/'equivalence_report.json',report)
        print(json.dumps(report,indent=2),flush=True)

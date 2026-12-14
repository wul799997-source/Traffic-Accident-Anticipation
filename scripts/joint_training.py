#!/usr/bin/env python3
"""Single paper Stage-3 raw-video training / inference entry."""
from __future__ import annotations
import argparse, importlib.util, sys, json, random, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from utils.checkpoints import FORMAT, atomic_save, restore_rng, rng_state, sha256
from losses.objectives import LossConfig
from datasets.semantic_cache import HardNegativeCache
from losses.joint import denominators, joint_loss
from models.factory import initialize_model
from datasets.targets import make_batch, precise_targets
from utils.metrics import evaluate_predictions
from utils.io import write_csv
from utils.observation_cache import frontend_contract, cached_loader, unroll_observations

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/frontend.yml');p.add_argument('--dataset',default='data/DADA-2000')
    p.add_argument('--drive_checkpoint',default='resources/pretrained/sac_epoch_50.pt')
    p.add_argument('--stage1_checkpoint',default='runs/temporal/best_time_risk_init.pt')
    p.add_argument('--hn_cache',default='runs/semantic/semantic_hard_negative_cache_train.npz')
    p.add_argument('--output_dir',required=True);p.add_argument('--resume',default='')
    p.add_argument('--mode',choices=['train','infer'],default='train');p.add_argument('--checkpoint',default='')
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--micro_batch_size',type=int,default=4)
    p.add_argument('--grad_accum_steps',type=int,default=8);p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--weight_decay',type=float,default=1e-5)
    p.add_argument('--grad_clip',type=float,default=5);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--device',default='cuda:0');p.add_argument('--max_train_batches',type=int,default=0)
    p.add_argument('--max_val_batches',type=int,default=0)
    p.add_argument('--validation_smoke',action='store_true',help='Debug only: first positive and first negative validation clips')
    p.add_argument('--observation_cache_dir',default='',help='Directory containing complete train/ and val/ fixed 128d caches')
    p.add_argument('--validation_loss_history',default='',help='Optional separately recomputed validation losses for inherited epochs; logging only')
    p.add_argument('--visual_checkpoint',default='')
    p.add_argument('--hn_attestation',default='',help='Explicit full-teacher verification for legacy HN format')
    return p.parse_args()

def stage1_helpers():
    from utils import runtime
    return runtime

def serial_metrics(metrics):return {k:float(v) for k,v in metrics.items()}

def encode_shared_states(env,agent,video,coords,info,helper,*,require_grad):
    if video.ndim==3:
        return unroll_observations(agent,video,require_grad=require_grad)
    h,*_=helper.unroll_shared_states(env,agent,video,coords,info,require_grad=require_grad)
    return h

def evaluate(loader,env,agent,model,args,helper,out):
    model.eval();agent.policy_accident.eval();agent.policy_fixation.eval()
    arrays={k:[] for k in ['warning','future','aux','tcn','interval','labels','toa','times','valid','vids']}
    loss_den={'warn':'binary','final_future3':'binary','future3_aux':'binary','tcn_aux':'binary',
              'interval':'interval','hard_negative':'hard_negative','positive_margin':'positive_margin'}
    numerators={k:0. for k in loss_den};den_total={k:0. for k in set(loss_den.values())}
    with torch.no_grad():
        for i,(video,_,coords,info) in enumerate(loader):
            if args.max_val_batches and i>=args.max_val_batches:break
            if args.observation_cache_dir and video.ndim!=3:raise ValueError('Cached evaluation unexpectedly received raw video')
            h=encode_shared_states(env,agent,video,coords,info,helper,require_grad=False)
            z=torch.zeros(len(info),h.shape[1]);b=make_batch(info,h.shape[1],env_cfg_interval(args),env.step_size,(z,z),env.device)
            pred=model(h,include_base=False)
            # Recover numerators from the existing loss implementation, then
            # normalize across the full validation set (not means of means).
            local_den=denominators(b);local_loss=joint_loss(pred,b)
            for k,den_name in loss_den.items():
                numerators[k]+=float(local_loss[k])*(local_den[den_name]+1e-6)
            for k,v in local_den.items():den_total[k]+=v
            values=[pred['warning_prob'],pred['final_future3_prob'],pred['future3_prob'],pred['tcn_prob'],pred['interval_prob'],b['label'],b['toa'],b['cur_times'],b['valid_mask'],info[:,:4]]
            for key,value in zip(arrays,values):arrays[key].append(value.detach().cpu().numpy())
    if not arrays['warning']:raise RuntimeError('Empty evaluation')
    a={k:np.concatenate(v) for k,v in arrays.items()}
    delta=np.rint(a['toa'][:,None]*30).astype(np.int64)-np.rint(a['times']*30).astype(np.int64)
    data=dict(gt_labels=a['labels'],toas=a['toa'],cur_times=a['times'],valid_mask=a['valid'],delta_frames=delta)
    metrics=evaluate_predictions(a['warning'],a['future'],data,interval_scores=a['interval'],future3_aux_scores=a['aux'],tcn_scores=a['tcn'])
    losses={k:numerators[k]/(den_total[den]+1e-6) for k,den in loss_den.items()}
    weights=LossConfig()
    losses['sem_warn']=losses['warn']+weights.beta_hn*losses['hard_negative']+weights.beta_pm*losses['positive_margin']
    losses['total']=weights.lambda_warn*losses['sem_warn']+weights.lambda_fut*losses['final_future3']+weights.lambda_3s*losses['future3_aux']+weights.lambda_tcn*losses['tcn_aux']+weights.lambda_int*losses['interval']
    if any(not np.isfinite(v) for v in losses.values()):raise FloatingPointError('Nonfinite validation loss')
    metrics.update({'loss_'+k:v for k,v in losses.items()})
    # Offline semantic labels are training-only; validation HN=0 is N/A.
    metrics['hn_supervision_available']=0.
    np.savez_compressed(out,warning_prob=a['warning'],final_future3_prob=a['future'],future3_prob=a['aux'],tcn_prob=a['tcn'],interval_prob=a['interval'],vids=a['vids'],**data)
    return serial_metrics(metrics)

def env_cfg_interval(args):return args.frame_interval

def main():
    args=arguments()
    if min(args.micro_batch_size,args.grad_accum_steps,args.epochs)<=0:raise ValueError('Batch/epochs must be positive')
    if args.lr<=0 or args.grad_clip<=0 or args.weight_decay<0:raise ValueError('Invalid optimizer settings')
    if min(args.num_workers,args.max_train_batches,args.max_val_batches)<0:raise ValueError('Negative loader/smoke limit')
    if args.mode=='train' and args.checkpoint:raise ValueError('Use --resume for Stage3 continuation; Stage1 uses --stage1_checkpoint')
    if args.mode=='infer' and args.split=='test' and args.validation_smoke:
        raise ValueError('--validation_smoke is validation-only; use --max_val_batches for limited test inference')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    helper=stage1_helpers();device=torch.device(args.device)
    cfg=helper.load_runtime_config(args,device)
    if cfg.ENV.fusion!='static' or cfg.ENV.len_clip!=1:raise ValueError('MVP requires fixed static observation, len_clip=1')
    from models.frontend.environment import DashCamEnv
    from models.frontend.sac.sac import SAC
    from torch.utils.data import DataLoader,Subset
    env=DashCamEnv(cfg.ENV,device=device);env.set_model(pretrained=True,weight_file=cfg.ENV.env_model)
    env.observe_model.requires_grad_(False);env.observe_model.eval();cfg.ENV.output_shape=env.output_shape
    loader_args=dict(batch_size=args.micro_batch_size,num_workers=args.num_workers,seed=args.seed)
    if args.mode=='train':
        train_loader,val_loader=helper.setup_raw_video_loaders(cfg,**loader_args)
        generator=train_loader.generator
    else:
        phase='testing' if args.split=='test' else 'validation'
        val_loader,=helper.setup_raw_video_loaders(cfg,phases=(phase,),**loader_args)
        train_loader=None;generator=None
    if args.validation_smoke:
        labels=val_loader.dataset.labels
        chosen=[next(i for i,y in enumerate(labels) if int(y)==k) for k in [1,0]]
        val_loader=DataLoader(Subset(val_loader.dataset,chosen),batch_size=args.micro_batch_size,shuffle=False,num_workers=args.num_workers)
    args.frame_interval=int(cfg.ENV.frame_interval)
    if args.frame_interval!=5 or cfg.ENV.step_size!=1:raise ValueError('MVP protocol requires 30 steps at 6 fps')
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.resume:raise FileExistsError('Use a fresh output directory or explicit --resume')
    out.mkdir(parents=True,exist_ok=True)
    stage=torch.load(args.stage1_checkpoint,map_location='cpu',weights_only=False)
    if stage.get('debug_run') and not (args.max_train_batches or args.validation_smoke):
        raise ValueError('Debug Stage1 weights require an explicit smoke run')
    agent=SAC(cfg.SAC,device=device);agent.load_models_from_file(args.drive_checkpoint)
    encoder=helper.configure_stage1_drive_encoder(agent)
    agent.policy_accident.load_state_dict(stage['policy_accident_state_dict'],strict=True)
    model=initialize_model(stage,device)
    params=[p for p in model.parameters() if p.requires_grad]+encoder
    if len({id(p) for p in params})!=len(params):raise RuntimeError('Duplicate optimizer parameter')
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=args.weight_decay)
    provenance={k:sha256(getattr(args,k)) for k in ['config','drive_checkpoint','stage1_checkpoint']}
    provenance['visual_checkpoint']=sha256(cfg.ENV.env_model)
    for phase in (['training','validation'] if args.mode=='train' else ['testing' if args.split=='test' else 'validation']):
        provenance[phase]=sha256(Path(args.dataset)/phase/(phase+'.txt'))
    from datasets.semantic_cache import semantic_provenance
    semantic_binding=semantic_provenance(stage1_checkpoint=args.stage1_checkpoint,
        drive_checkpoint=args.drive_checkpoint,config=args.config,dataset=args.dataset,
        visual_checkpoint=cfg.ENV.env_model) if args.mode=='train' else None
    cache=HardNegativeCache(args.hn_cache,train_loader.dataset,
        expected_provenance=semantic_binding,attestation=args.hn_attestation) if args.mode=='train' else None
    if cache and cache.steps!=30:raise ValueError('Formal HN cache must have 30 steps per clip')
    if cache:provenance['hn_cache']=sha256(args.hn_cache)
    observation_state=None
    if args.observation_cache_dir:
        if args.mode=='infer' and args.split=='test':raise ValueError('Test inference uses the preserved raw-video path; train/val caches cannot substitute test data')
        front=frontend_contract(cfg,args,agent)
        train_obs=None
        if train_loader is not None:
            train_loader,train_obs=cached_loader(train_loader,Path(args.observation_cache_dir)/'train',front)
        val_loader,val_obs=cached_loader(val_loader,Path(args.observation_cache_dir)/'val',front)
        observation_state=dict(val=val_obs.fingerprint)
        if train_obs is not None:observation_state['train']=train_obs.fingerprint
    config=dict(args=vars(args),loss=LossConfig().to_dict(),provenance=provenance,
        trainable_encoder=[n for n,p in agent.policy_accident.named_parameters() if p.requires_grad],
        trainable_student=[n for n,p in model.named_parameters() if p.requires_grad],
        limitations=['Split membership is user supplied; no experimental split is bundled','Semantic filtering efficacy requires separate evaluation','Stage1 initialization semantics are recorded explicitly; legacy weights are not relabelled as v2'],
        hn_all_candidates_retained=cache.all_pass if cache else None)
    config['observation_cache']=observation_state
    config['initialization_semantics']=stage.get('training_semantics','legacy_stage1_micro_mean_fp32')
    config['semantic_provenance']=semantic_binding
    if args.validation_loss_history:config['validation_loss_history_sha256']=sha256(args.validation_loss_history)
    best=-float('inf');start=1;global_step=0;rows=[]
    from utils.provenance import source_snapshot,write_manifest
    snapshot=source_snapshot()
    restore=args.resume or (args.checkpoint if args.mode=='infer' else '')
    if restore:
        ck=torch.load(restore,map_location='cpu',weights_only=False)
        if ck.get('format')!=FORMAT:raise ValueError('Not a Stage3 MVP checkpoint')
        if args.mode=='train' and args.resume:
            if ck['epoch']>=args.epochs:raise ValueError('--epochs is the total target and must exceed the resumed epoch')
            if (out/'train_log.csv').exists():
                import csv
                existing=list(csv.DictReader((out/'train_log.csv').open()))
                if not existing or int(existing[-1]['global_step'])!=ck['global_step']:
                    raise ValueError('Output history is not at the resumed checkpoint; use a fresh output directory')
        if args.mode=='train' and ck['provenance']!=provenance:raise ValueError('Resume provenance differs')
        if observation_state and ck.get('observation_cache') and args.mode=='train' and ck['observation_cache']!=observation_state:
            raise ValueError('Resumed observation cache contents differ')
        if args.mode=='train':
            for key in ['micro_batch_size','grad_accum_steps','lr','weight_decay','grad_clip','seed','max_train_batches','max_val_batches','validation_smoke']:
                if ck['args'][key]!=getattr(args,key):raise ValueError('Resume setting differs: '+key)
        elif any(ck['provenance'][k]!=provenance[k] for k in ['config','drive_checkpoint','stage1_checkpoint','visual_checkpoint']):raise ValueError('Inference frontend provenance differs')
        model.load_state_dict(ck['model_state_dict'],strict=True);agent.policy_accident.load_state_dict(ck['policy_accident_state_dict'],strict=True)
        if args.mode=='train':
            optimizer.load_state_dict(ck['optimizer_state_dict']);restore_rng(ck['rng'],generator)
            start=ck['epoch']+1;best=ck['best_ap'];global_step=ck['global_step'];rows=ck['rows']
            if args.validation_loss_history:
                history=json.loads(Path(args.validation_loss_history).read_text(encoding='utf-8'))
                if history['observation_cache']!=observation_state:raise ValueError('Validation loss history uses different observations')
                inherited={int(r['epoch']):r for r in history['records']}
                if set(inherited)!=set(range(1,start)):raise ValueError('Validation loss history does not cover inherited epochs')
                if inherited[ck['epoch']]['checkpoint_sha256']!=sha256(restore):raise ValueError('Validation loss history checkpoint differs')
                for row in rows:
                    for k,v in inherited[row['epoch']]['loss_metrics'].items():
                        if not np.isfinite(v):raise ValueError('Nonfinite historical validation loss')
                        row['val_'+k]=v
            # A fresh continuation directory must retain the historical best,
            # rather than silently selecting only among later epochs.
            if not (out/'best.pt').exists():
                import shutil
                candidate=Path(restore).parent/'best.pt'
                if candidate.exists():
                    prior=torch.load(candidate,map_location='cpu',weights_only=False)
                    if prior['provenance']!=provenance or prior['best_ap']!=best or prior['epoch']>ck['epoch']:
                        raise ValueError('Historical best checkpoint does not match continuation')
                elif rows[-1]['val_AP']==best:candidate=Path(restore)
                else:raise FileNotFoundError('Historical best checkpoint required beside --resume')
                shutil.copy2(candidate,out/'best.pt')
            else:
                prior=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
                if prior['provenance']!=provenance or prior['best_ap']!=best or prior['epoch']>ck['epoch']:
                    raise ValueError('Existing output best checkpoint belongs to another training history')
    if args.mode=='infer':
        if not restore:raise ValueError('--checkpoint required for inference')
        write_manifest(out/'inference_manifest.json',args,'inference',checkpoint=ck)
        if args.split=='test':
            from datasets.split_lists import first_source_label_indices
            ds=val_loader.dataset
            indices=first_source_label_indices(ds)
            val_loader=DataLoader(Subset(ds,indices),batch_size=args.micro_batch_size,shuffle=False,num_workers=args.num_workers)
        metrics=evaluate(val_loader,env,agent,model,args,helper,out/f'{args.split}_predictions.npz')
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        write_manifest(out/'inference_manifest.json',args,'inference',checkpoint=ck,complete=True,
            outputs=[out/'metrics.json',out/f'{args.split}_predictions.npz'])
        print(metrics);env.close();return
    write_manifest(out/'training_manifest.json',args,'student_joint',checkpoint=stage)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps(config,indent=2),flush=True)
    fixed={n:p.detach().clone() for n,p in agent.policy_fixation.named_parameters()}
    ref={n:p.detach().clone() for n,p in model.risk_tcn.reference_linear.named_parameters()}
    audit_step=global_step  # Audit the first actual update of fresh or resumed runs.
    for epoch in range(start,args.epochs+1):
        model.train();agent.policy_accident.train();agent.policy_fixation.eval()
        if device.type=='cuda':torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        total={};norms={};count=0;group=[];t0=time.time()
        def update(group):
            nonlocal global_step,count
            batches=[]
            for video,_,coords,info in group:
                b=make_batch(info,cache.steps,5,env.step_size,cache.lookup(info),'cpu');batches.append(b)
            den={k:sum(denominators(b)[k] for b in batches) for k in denominators(batches[0])}
            optimizer.zero_grad(set_to_none=True)
            logical_loss=0.
            step_losses={}
            for (video,_,coords,info),b in zip(group,batches):
                b={k:v.to(device) for k,v in b.items()}
                if args.observation_cache_dir and video.ndim!=3:raise ValueError('Cached training unexpectedly received raw video')
                h=encode_shared_states(env,agent,video,coords,info,helper,require_grad=True)
                outputs=model(h,include_base=False)
                if global_step==audit_step:
                    diagnostic=out/'gradient_update_audit.json'
                    audit=json.loads(diagnostic.read_text()) if diagnostic.exists() else {}
                    for key in ['warning_logit','final_future3_logit']:
                        target=precise_targets(b)
                        element=torch.nn.functional.binary_cross_entropy_with_logits(outputs[key],target['warning' if key=='warning_logit' else 'future3'],reduction='none')
                        l=(element*target['mask']).sum()/target['mask'].sum().clamp_min(1)
                        groups={'encoder':encoder,'future3':list(model.future3.parameters()),'tcn':list(model.risk_tcn.parameters()),'interval':list(model.interval.parameters()),'fusion':list(model.fusion.parameters()),'final':list(model.shn_predictor.parameters())}
                        selected=[p for ps in groups.values() for p in ps if p.requires_grad]
                        gs=torch.autograd.grad(l,selected,retain_graph=True,allow_unused=True)
                        by_id={id(p):g for p,g in zip(selected,gs)}
                        result={name:sum(float(by_id[id(p)].detach().abs().sum()) for p in ps if p.requires_grad and by_id[id(p)] is not None) for name,ps in groups.items()}
                        if any(not np.isfinite(v) or v<=0 for v in result.values()):raise RuntimeError('Final loss disconnected: '+str(result))
                        audit.setdefault('final_loss_only_gradients',{}).setdefault(key,[]).append(result)
                        encoder_detail={n:float(by_id[id(p)].detach().abs().sum()) if by_id[id(p)] is not None else 0. for n,p in agent.policy_accident.named_parameters() if p.requires_grad}
                        if any(not np.isfinite(v) or v<=0 for v in encoder_detail.values()):raise RuntimeError('Encoder parameter disconnected: '+str(encoder_detail))
                        audit.setdefault('encoder_parameter_gradients',{}).setdefault(key,[]).append(encoder_detail)
                        print('FINAL_LOSS_ONLY_GRAD',key,result,flush=True)
                    diagnostic.write_text(json.dumps(audit,indent=2),encoding='utf-8')
                losses=joint_loss(outputs,b,den)
                if not torch.isfinite(losses['total']):raise FloatingPointError('Nonfinite loss')
                losses['total'].backward()
                logical_loss+=float(losses['total'].detach())
                for k,v in losses.items():total[k]=total.get(k,0.)+float(v.detach())
                for k,v in losses.items():step_losses[k]=step_losses.get(k,0.)+float(v.detach())
                count+=len(info)
            for prefix,ps in [('encoder',encoder),('future3',list(model.future3.parameters())),('tcn',list(model.risk_tcn.parameters())),('interval',list(model.interval.parameters())),('fusion',list(model.fusion.parameters())),('final',list(model.shn_predictor.parameters()))]:
                grads=[p.grad for p in ps if p.grad is not None]
                if any(not torch.isfinite(g).all() for g in grads):raise FloatingPointError('Nonfinite gradient '+prefix)
                norms[prefix]=sum(float(g.detach().square().sum()) for g in grads)**.5
            before=[p.detach().clone() for p in params] if global_step==audit_step else None
            unclipped_norm=float(torch.nn.utils.clip_grad_norm_(params,args.grad_clip,error_if_nonfinite=True));optimizer.step();global_step+=1
            if before is not None:
                changed={id(p):float((p.detach()-old).abs().sum()) for p,old in zip(params,before)}
                updates={name:sum(changed.get(id(p),0.) for p in ps) for name,ps in groups.items()}
                if any(v<=0 or not np.isfinite(v) for v in updates.values()):raise RuntimeError('Missing parameter update: '+str(updates))
                audit['parameter_update_l1']=updates
                audit['frozen_fixation_unchanged']=all(torch.equal(p,fixed[n]) for n,p in agent.policy_fixation.named_parameters())
                audit['frozen_reference_unchanged']=all(torch.equal(p,ref[n]) for n,p in model.risk_tcn.reference_linear.named_parameters())
                audit['visual_parameters_frozen']=all(not p.requires_grad for p in env.observe_model.parameters())
                diagnostic.write_text(json.dumps(audit,indent=2),encoding='utf-8')
            with (out/'train_steps.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(epoch=epoch,global_step=global_step,videos=sum(len(g[3]) for g in group),loss=step_losses,denominators=den,gradient_norms=norms,unclipped_gradient_norm=unclipped_norm,tcn_alpha=float(model.risk_tcn.alpha.detach()),lr=optimizer.param_groups[0]['lr']))+'\n')
            if any(not torch.equal(p,fixed[n]) for n,p in agent.policy_fixation.named_parameters()):raise RuntimeError('Frozen fixation changed')
            if any(not torch.equal(p,ref[n]) for n,p in model.risk_tcn.reference_linear.named_parameters()):raise RuntimeError('Reference changed')
            print(f'epoch={epoch} step={global_step} videos={count} loss={logical_loss:.6f} grad={norms}',flush=True)
        for i,b in enumerate(train_loader):
            if args.max_train_batches and i>=args.max_train_batches:break
            group.append(b)
            if len(group)==args.grad_accum_steps:update(group);group=[]
        if group:update(group)
        if not count:raise RuntimeError('No training batches')
        if device.type=='cuda':torch.cuda.synchronize(device)
        training_seconds=time.time()-t0
        validation_started=time.time()
        metrics=evaluate(val_loader,env,agent,model,args,helper,out/'val_predictions.npz')
        if device.type=='cuda':torch.cuda.synchronize(device)
        validation_seconds=time.time()-validation_started
        score=metrics['AP'];improved=score>best;best=max(best,score)
        if not np.isfinite(score) and not (args.validation_smoke or args.max_val_batches):
            raise RuntimeError('Full validation AP is undefined; refusing model selection')
        steps=global_step-(rows[-1]['global_step'] if rows else 0)
        row=dict(epoch=epoch,global_step=global_step,lr=optimizer.param_groups[0]['lr'],tcn_alpha=float(model.risk_tcn.alpha.detach()),seconds=time.time()-t0,training_seconds=training_seconds,validation_seconds=validation_seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,videos=count,**{'train_'+k:v/max(steps,1) for k,v in total.items()},**{'grad_'+k:v for k,v in norms.items()},**{'val_'+k:v for k,v in metrics.items()})
        rows.append(row);write_csv(str(out/'train_log.csv'),rows)
        ck=dict(format=FORMAT,epoch=epoch,global_step=global_step,best_ap=best,rows=rows,args=vars(args),provenance=provenance,observation_cache=observation_state,model_config=model.config.to_dict(),model_state_dict=model.state_dict(),policy_accident_state_dict=agent.policy_accident.state_dict(),optimizer_state_dict=optimizer.state_dict(),rng=rng_state(generator))
        ck['source_snapshot']=snapshot
        ck['initialization_semantics']=config['initialization_semantics']
        atomic_save(out/'last.pt',ck)
        if improved:atomic_save(out/'best.pt',ck)
        print('VALIDATION',metrics,flush=True)
    write_manifest(out/'training_manifest.json',args,'student_joint',complete=True,
        outputs=[out/'train_log.csv',out/'last.pt',out/'best.pt'])
    env.close()
if __name__=='__main__':main()

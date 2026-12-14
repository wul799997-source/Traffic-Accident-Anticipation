#!/usr/bin/env python3
"""Build an immutable fixed-observation cache; no student training."""
from __future__ import annotations
import sys,argparse,json,time
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from scripts.joint_training import stage1_helpers
from utils.observation_cache import frontend_contract, capture_observations, finish_cache, atomic_json, ObservationCache, dataset_contract

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/frontend.yml')
    p.add_argument('--dataset',default='data/DADA-2000')
    p.add_argument('--drive_checkpoint',default='resources/pretrained/sac_epoch_50.pt')
    p.add_argument('--stage1_checkpoint',default='runs/temporal/best_time_risk_init.pt')
    p.add_argument('--split',choices=['train','val'],required=True)
    p.add_argument('--output_dir',required=True)
    p.add_argument('--micro_batch_size',type=int,default=4)
    p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--limit_clips',type=int,default=0,help='Debug only; partial caches are refused by formal training')
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--device',default='cuda:0')
    p.add_argument('--deadline',default='',help='Optional ISO timestamp with timezone; checked each batch')
    p.add_argument('--visual_checkpoint',default='')
    p.add_argument('--hn_attestation',default='')
    args=p.parse_args()
    if args.micro_batch_size<=0 or min(args.num_workers,args.limit_clips)<0:raise ValueError('Invalid batch/limit')
    deadline=datetime.fromisoformat(args.deadline).timestamp() if args.deadline else float('inf')
    if time.time()>=deadline:raise TimeoutError('Build window already ended')
    out=Path(args.output_dir)
    if out.exists():raise FileExistsError('Cache output must be a new directory: '+str(out))
    out.mkdir(parents=True)
    helper=stage1_helpers();device=torch.device(args.device);torch.manual_seed(args.seed)
    cfg=helper.load_runtime_config(args,device)
    from models.frontend.environment import DashCamEnv
    from models.frontend.sac.sac import SAC
    env=DashCamEnv(cfg.ENV,device=device);env.set_model(pretrained=True,weight_file=cfg.ENV.env_model)
    env.observe_model.requires_grad_(False);env.observe_model.eval();cfg.ENV.output_shape=env.output_shape
    agent=SAC(cfg.SAC,device=device);agent.load_models_from_file(args.drive_checkpoint)
    helper.configure_stage1_drive_encoder(agent)
    stage=torch.load(args.stage1_checkpoint,map_location='cpu',weights_only=False)
    agent.policy_accident.load_state_dict(stage['policy_accident_state_dict'],strict=True)
    agent.policy_accident.eval();agent.policy_fixation.eval()
    front=frontend_contract(cfg,args,agent)
    train,val=helper.setup_raw_video_loaders(cfg,batch_size=args.micro_batch_size,num_workers=args.num_workers,seed=args.seed)
    dataset=train.dataset if args.split=='train' else val.dataset
    original_sources=dataset_contract(dataset)
    rows=np.arange(min(args.limit_clips,len(dataset)) if args.limit_clips else len(dataset),dtype=np.int64)
    selected=Subset(dataset,rows.tolist())
    loader=DataLoader(selected,batch_size=args.micro_batch_size,shuffle=False,num_workers=args.num_workers)
    array=np.lib.format.open_memmap(out/'observations.partial.npy',mode='w+',dtype=np.float32,shape=(len(rows),30,128))
    infos=[];done=0;start=time.perf_counter()
    try:
        for video,_,coords,info in loader:
            if time.time()>=deadline:raise TimeoutError('Cache build reached authorized deadline')
            obs=capture_observations(env,agent,video,coords,info,helper)
            n=len(info);array[done:done+n]=obs.numpy();infos.append(info.numpy());done+=n
            array.flush()
            progress=dict(split=args.split,completed=done,target=len(rows),full_split=len(dataset),seconds=time.perf_counter()-start,status='RUNNING')
            atomic_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        array.flush();array._mmap.close();del array
        if dataset_contract(dataset)!=original_sources:raise RuntimeError('Dataset changed during cache generation')
        (out/'observations.partial.npy').replace(out/'observations.npy')
        manifest=finish_cache(out,dataset,front,np.concatenate(infos),rows,time.perf_counter()-start)
        ObservationCache(out,dataset,front,allow_partial=bool(args.limit_clips))
        atomic_json(out/'progress.json',dict(status='COMPLETE' if manifest['complete'] else 'PARTIAL_DEBUG',completed=done,target=len(rows),seconds=manifest['seconds']))
        print('CACHE_COMPLETE',json.dumps({k:manifest[k] for k in ['complete','rows','seconds','observations_sha256']}),flush=True)
    except BaseException as exc:
        atomic_json(out/'progress.json',dict(status='FAILED_OR_INTERRUPTED',completed=done,target=len(rows),error=repr(exc),seconds=time.perf_counter()-start))
        raise
    finally:env.close()
if __name__=='__main__':main()

#!/usr/bin/env python3
"""CPU-only complete-cache and HN alignment acceptance; no video decoding."""
import sys,argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.joint_training import stage1_helpers
from utils.observation_cache import frontend_contract, ObservationCache, atomic_json
from datasets.semantic_cache import HardNegativeCache
from utils.checkpoints import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache_root',required=True);p.add_argument('--report',required=True)
    p.add_argument('--config',default='configs/frontend.yml');p.add_argument('--dataset',default='data/DADA-2000')
    p.add_argument('--drive_checkpoint',default='resources/pretrained/sac_epoch_50.pt')
    p.add_argument('--hn_cache',default='runs/semantic/semantic_hard_negative_cache_train.npz')
    p.add_argument('--visual_checkpoint',default='')
    p.add_argument('--hn_attestation',default='')
    p.add_argument('--stage1_checkpoint',required=True)
    args=p.parse_args();args.micro_batch_size=4
    helper=stage1_helpers();cfg=helper.load_runtime_config(args,torch.device('cpu'))
    if cfg.ENV.saliency!='MLNet':raise ValueError('Validator supports the formal MLNet protocol')
    # MLNet.__init__ defines this deterministically. No visual forward or GPU.
    cfg.ENV.output_shape=[int(v/8) for v in cfg.ENV.input_shape]
    from models.frontend.sac.sac import SAC
    agent=SAC(cfg.SAC,device=torch.device('cpu'));agent.load_models_from_file(args.drive_checkpoint)
    helper.configure_stage1_drive_encoder(agent)
    front=frontend_contract(cfg,args,agent)
    train,val=helper.setup_raw_video_loaders(cfg,batch_size=4,num_workers=0,seed=2026)
    caches={split:ObservationCache(Path(args.cache_root)/split,loader.dataset,front) for split,loader in [('train',train),('val',val)]}
    from datasets.semantic_cache import semantic_provenance
    binding=semantic_provenance(stage1_checkpoint=args.stage1_checkpoint,drive_checkpoint=args.drive_checkpoint,
        config=args.config,dataset=args.dataset,visual_checkpoint=cfg.ENV.env_model)
    hn=HardNegativeCache(args.hn_cache,train.dataset,expected_provenance=binding,attestation=args.hn_attestation)
    for info in caches['train'].info:
        key=(f'{int(info[0])}/{int(info[1]):03d}',int(info[2]));row=hn.index[key]
        assert int(hn.data['gt_labels'][row])==int(info[4])
        np.testing.assert_array_equal(hn.data['raw_frame_indices'][row],int(info[2])+np.arange(30)*5)
    report=dict(passed=True,training_clips=len(train.dataset),validation_clips=len(val.dataset),
        training_frames=len(train.dataset)*30,validation_frames=len(val.dataset)*30,observation_shape=[30,128],dtype='float32',
        cache_fingerprints={k:v.fingerprint for k,v in caches.items()},
        raw_observation_bytes=sum(v.observations.nbytes for v in caches.values()),
        hn_occurrences=int(hn.data['hard_negative_mask'].sum()),hn_all_candidates_retained=hn.all_pass,
        hn_sha256=sha256(args.hn_cache),frontend=front,
        all_clip_identity_frame_toa_valid_hn_alignment=True)
    path=Path(args.report)
    if path.exists():raise FileExistsError(path)
    atomic_json(path,report);print(json.dumps({k:v for k,v in report.items() if k!='frontend'},indent=2))
if __name__=='__main__':main()

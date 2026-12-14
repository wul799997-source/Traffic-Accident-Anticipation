"""Fixed 128d observations before the trainable accident encoder.

Preserve the original frozen fixation.sample calls during cached training:
the discarded Gaussian actions still consume RNG used by student dropout.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from utils.checkpoints import sha256

SCHEMA = 'paper_fixed_observations_v1'
ROOT = Path(__file__).resolve().parents[1]

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)

def frontend_contract(cfg, args, agent):
    if cfg.ENV.fusion != 'static' or cfg.ENV.len_clip != 1 or cfg.ENV.step_size != 1 or cfg.ENV.frame_interval != 5:
        raise ValueError('Observation cache requires the unchanged static/30-step protocol')
    if agent.arch_type != 'rae' or cfg.SAC.dim_state != 128:
        raise ValueError('Cache cut requires the 128d RAE input')
    if agent.policy_fixation.training or any(p.requires_grad for p in agent.policy_fixation.parameters()):
        raise ValueError('Fixation must be frozen and in eval mode')
    h = hashlib.sha256()
    for name, value in sorted(agent.policy_fixation.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    files = ['models/frontend/environment.py','models/frontend/fovea.py','models/frontend/mlnet.py',
             'datasets/transforms.py','datasets/dada_base.py','datasets/dada2000.py','datasets/split_lists.py',
             'models/frontend/sac/agents.py','models/frontend/sac/sac.py','utils/runtime.py']
    return dict(schema=SCHEMA, config_sha256=sha256(args.config),
        drive_sha256=sha256(args.drive_checkpoint), visual_sha256=sha256(cfg.ENV.env_model),
        fixation_state_sha256=h.hexdigest(), environment=dict(cfg.ENV, data_path='MANIFEST_BOUND', batch_size='BATCH_INDEPENDENT'),
        image_mean=[.218,.220,.209], image_std=[.277,.280,.277],
        source_sha256={f:sha256(ROOT/f) for f in files},
        torch_version=str(torch.__version__), cuda_version=str(torch.version.cuda),
        observation_dtype='float32', observation_shape=[30,128],
        rng_contract='original frozen fixation.sample once per step including final step')

def base_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset

def dataset_info(dataset):
    return np.stack([np.asarray(dataset.gather_info(i), dtype=np.float32) for i in range(len(dataset))])

def dataset_contract(dataset):
    info = dataset_info(dataset)
    sources = []
    for vid in sorted(set(dataset.data_list)):
        path = Path(dataset.root_path)/dataset.phase/'rgb_videos'/(vid+'.avi')
        st = path.stat()
        sources.append([vid, st.st_size, st.st_mtime_ns])
    return dict(phase=dataset.phase, total_rows=len(dataset),
        info_sha256=hashlib.sha256(info.tobytes()).hexdigest(),
        source_file_stats=sources, source_file_stats_sha256=canonical_hash(sources))

def info_at(dataset, index):
    if isinstance(dataset, Subset):
        return info_at(dataset.dataset, int(dataset.indices[index]))
    return np.asarray(dataset.gather_info(index), dtype=np.float32)

def identity(info):
    return tuple(int(v) for v in info[:4])

def finish_cache(directory, dataset, frontend, info, rows, seconds):
    """Publish only fully written arrays. Partial debug caches stay explicit."""
    directory = Path(directory)
    frames = info[:,2:3].astype(np.int64) + np.arange(30,dtype=np.int64)[None,:]*5
    with (directory/'metadata.npz').open('xb') as f:
        np.savez_compressed(f, info=info, raw_frame_indices=frames,
            valid_mask=np.ones((len(info),30),dtype=np.float32), manifest_rows=np.asarray(rows,dtype=np.int64))
    manifest = dict(schema=SCHEMA, frontend=frontend, dataset=dataset_contract(dataset),
        complete=len(info)==len(dataset), rows=len(info), shape=[len(info),30,128],
        observations_sha256=sha256(directory/'observations.npy'),
        metadata_sha256=sha256(directory/'metadata.npz'), seconds=seconds)
    atomic_json(directory/'manifest.json',manifest)
    return manifest

class ObservationCache:
    def __init__(self, directory, dataset, frontend, *, allow_partial=False):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        m = self.manifest
        if m['schema']!=SCHEMA or m['frontend']!=frontend:
            raise ValueError('Observation frontend fingerprint differs')
        if m['dataset']!=dataset_contract(dataset):
            raise ValueError('Observation manifest/source identity differs')
        if not m['complete'] and not allow_partial:
            raise ValueError('Partial observation cache cannot train a full split')
        for f,k in [('observations.npy','observations_sha256'),('metadata.npz','metadata_sha256')]:
            if sha256(self.directory/f)!=m[k]: raise ValueError('Observation cache file checksum mismatch: '+f)
        with np.load(self.directory/'metadata.npz',allow_pickle=False) as data:
            self.info = data['info']; rows=data['manifest_rows']; frames=data['raw_frame_indices'];valid=data['valid_mask']
        if self.info.shape!=(m['rows'],7) or rows.shape!=(m['rows'],):raise ValueError('Observation metadata shape')
        if len(np.unique(rows))!=len(rows) or np.any(rows<0) or np.any(rows>=len(dataset)):
            raise ValueError('Duplicate/invalid observation row')
        if not np.array_equal(self.info,dataset_info(dataset)[rows]):raise ValueError('Observation labels/TOA/clip mismatch')
        if m['complete'] and set(rows.tolist())!=set(range(len(dataset))):raise ValueError('Incomplete observation identity set')
        if valid.shape!=(len(rows),30) or not np.array_equal(valid,np.ones_like(valid)):
            raise ValueError('Observation valid positions differ from raw protocol')
        expected=self.info[:,2:3].astype(np.int64)+np.arange(30)[None,:]*5
        if not np.array_equal(frames,expected):raise ValueError('Observation raw-frame alignment mismatch')
        self.observations=np.load(self.directory/'observations.npy',mmap_mode='r',allow_pickle=False)
        if self.observations.dtype!=np.float32 or list(self.observations.shape)!=m['shape'] or m['shape']!=[m['rows'],30,128]:
            raise ValueError('Observation shape/dtype mismatch')
        if not np.isfinite(self.observations).all():raise ValueError('Nonfinite observations')
        self.index={identity(i):r for r,i in enumerate(self.info)}
        if len(self.index)!=len(rows):raise ValueError('Duplicate clip identity')
        self.valid=valid
    def lookup(self,info):
        array=np.asarray(info.cpu() if torch.is_tensor(info) else info)
        keys=[identity(i) for i in array]
        try:rows=[self.index[k] for k in keys]
        except KeyError as exc:raise ValueError('Missing observation clip '+str(exc)) from exc
        if not np.array_equal(self.info[rows],array):raise ValueError('Observation lookup label/TOA mismatch')
        return torch.from_numpy(np.array(self.observations[rows],copy=True))
    @property
    def fingerprint(self):
        return {k:self.manifest[k] for k in ['schema','observations_sha256','metadata_sha256']}

class ObservationDataset(Dataset):
    def __init__(self,raw,cache):self.raw=raw;self.cache=cache
    def __len__(self):return len(self.raw)
    def __getattr__(self,name):
        if name.startswith('_') or name=='raw':raise AttributeError(name)
        return getattr(self.raw,name)
    def __getitem__(self,index):
        info=info_at(self.raw,index)
        obs=self.cache.lookup(info[None,:])[0]
        return obs,torch.empty(0),torch.empty(0),torch.from_numpy(info.copy())
    def __getitems__(self,indices):
        # Subset implements batched fetching. Never delegate that method to
        # the raw dataset, or DataLoader would silently decode raw videos.
        return [self[int(index)] for index in indices]

def cached_loader(loader,directory,frontend):
    cache=ObservationCache(directory,base_dataset(loader.dataset),frontend)
    data=ObservationDataset(loader.dataset,cache)
    # Reuse the exact sampler and Generator; constructing a loader draws no RNG.
    wrapped=DataLoader(data,batch_size=loader.batch_size,sampler=loader.sampler,
        num_workers=loader.num_workers,drop_last=loader.drop_last,pin_memory=loader.pin_memory,
        generator=loader.generator,worker_init_fn=loader.worker_init_fn)
    return wrapped,cache

def capture_observations(env,agent,video,coords,info,helper):
    original=env.observe;states=[]
    def capture(*args,**kwargs):
        value=original(*args,**kwargs);states.append(value.detach().cpu().clone());return value
    env.observe=capture
    try:
        with torch.no_grad():helper.unroll_shared_states(env,agent,video,coords,info,require_grad=False)
    finally:env.observe=original
    observations=torch.stack(states,dim=1)
    if observations.shape!=(len(info),30,128):raise ValueError('Unexpected captured observation shape')
    return observations

def unroll_observations(agent,observations,*,require_grad):
    if observations.ndim!=3 or observations.shape[1:]!=(30,128) or agent.arch_type!='rae':
        raise ValueError('Cached unroll expects [B,30,128] RAE observations')
    device=next(agent.policy_accident.parameters()).device
    observations=observations.to(device=device,dtype=torch.float32)
    batch=len(observations);size=agent.policy_accident.lstm_cell.hidden_size
    rnn=(torch.zeros(batch,size,device=device),torch.zeros(batch,size,device=device));hidden=[]
    for t in range(30):
        # Raw env.observe returns a contiguous [B,128] tensor. Match its
        # layout as well as values, including tail batches.
        state=observations[:,t].contiguous()
        if require_grad:
            _,_,rnn,_,aux=agent.policy_accident(state,rnn,detach=False,return_feature=True)
        else:
            with torch.no_grad():_,_,rnn,_,aux=agent.policy_accident(state,rnn,detach=False,return_feature=True)
        hidden.append(aux['acc_hidden'])
        with torch.no_grad():agent.policy_fixation.sample(state)
    return torch.stack(hidden,dim=1)

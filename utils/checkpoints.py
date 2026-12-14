from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
import hashlib,random
from pathlib import Path
FORMAT="paper_joint_mvp_v1"
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def rng_state(generator):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],sampler=generator.get_state())


def restore_rng(state,generator):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu());generator.set_state(state['sampler'].cpu())
    if state['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def atomic_save(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp')
    torch.save(data,tmp);tmp.replace(path)


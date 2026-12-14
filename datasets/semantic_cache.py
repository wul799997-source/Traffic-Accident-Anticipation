from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
import json
from pathlib import Path
from utils.checkpoints import sha256

def semantic_provenance(*, stage1_checkpoint, drive_checkpoint, config, dataset, visual_checkpoint):
    """Bind offline supervision to the teacher initialization and raw data list."""
    return {key: sha256(path) for key, path in {
        'stage1_checkpoint': stage1_checkpoint, 'drive_checkpoint': drive_checkpoint,
        'config': config, 'training': Path(dataset)/'training/training.txt',
        'visual_checkpoint': visual_checkpoint}.items()}

class HardNegativeCache:
    def __init__(self, path, dataset, interval=5, step_size=1, *,
                 expected_provenance=None, attestation=None, _attesting_legacy=False):
        with np.load(path, allow_pickle=False) as f:
            self.data = {k:f[k] for k in f.files}
        d=self.data
        if 'metadata' not in d: raise ValueError('HN formal metadata is required')
        self.metadata=json.loads(str(d['metadata'].item()))
        m=self.metadata
        if (m.get('formal_semantic_cache') is not True or
            m.get('dry_run_keep_all') is not False or
            m.get('complete_candidate_coverage') is not True or
            m.get('teacher_formal_complete',True) is not True):
            raise ValueError('Smoke/incomplete semantic cache cannot be used for formal training')
        if m.get('teacher_score_definition') != 'future3_prob (p_3s^tea)':
            raise ValueError('HN teacher score definition differs from the paper')
        if float(m.get('candidate_threshold',-1)) != .4:
            raise ValueError('HN candidate threshold must be 0.4')
        required={'vids','clip_start_frames','gt_labels','raw_frame_indices',
                  'hard_negative_mask','hard_negative_weight','teacher_candidate_mask',
                  'teacher_score','semantic_mask'}
        if required-set(d): raise ValueError('HN fields missing: '+str(required-set(d)))
        self.index={}
        for i,(v,s) in enumerate(zip(d['vids'],d['clip_start_frames'])):
            k=(str(v),int(s))
            if k in self.index: raise ValueError('Duplicate HN clip '+str(k))
            self.index[k]=i
        expected={(str(v),int(c[0])) for v,c in zip(dataset.data_list,dataset.clips)}
        if expected!=set(self.index): raise ValueError('HN/dataset clip identity mismatch')
        shape=d['hard_negative_mask'].shape
        if len(shape)!=2: raise ValueError('HN must be N,T')
        if shape[0]!=len(dataset.data_list): raise ValueError('HN row count must match all training clips')
        for key in ['hard_negative_weight','teacher_candidate_mask','teacher_score','semantic_mask','raw_frame_indices']:
            if d[key].shape!=shape: raise ValueError('HN shape mismatch: '+key)
        for v,c,y in zip(dataset.data_list,dataset.clips,dataset.labels):
            r=self.index[(str(v),int(c[0]))]
            if int(d['gt_labels'][r])!=int(y): raise ValueError('HN label mismatch')
            expected_frames=int(c[0])+np.arange(shape[1])*interval*step_size
            if not np.array_equal(d['raw_frame_indices'][r],expected_frames): raise ValueError('HN raw-frame mismatch')
        mask=d['hard_negative_mask'];w=d['hard_negative_weight'];cand=d['teacher_candidate_mask'];sem=d['semantic_mask']
        if not all(np.isfinite(x).all() for x in [mask,w,cand,sem]): raise ValueError('HN NaN/Inf')
        if not all(np.isin(x,[0,1]).all() for x in [mask,cand,sem]): raise ValueError('HN masks not binary')
        if not np.array_equal(mask,cand*sem): raise ValueError('HN mask definition mismatch')
        if np.any(mask[d['gt_labels']!=0]) or np.any(w<0) or np.any(w>1): raise ValueError('Invalid HN supervision')
        score=d['teacher_score']
        negative=score[d['gt_labels']==0]
        if not np.isfinite(negative).all() or np.any(negative<0) or np.any(negative>1):
            raise ValueError('Every negative teacher position must have a finite probability')
        if np.any(sem[cand==0]): raise ValueError('Semantic mask cannot retain non-candidates')
        if 'teacher_future3_prob' in d and not np.allclose(score,d['teacher_future3_prob'],equal_nan=True):
            raise ValueError('Teacher score alias differs')
        expected_cand=(d['gt_labels'][:,None]==0)&np.isfinite(score)&(score>=.4)
        if not np.array_equal(cand,expected_cand): raise ValueError('Teacher candidate threshold mismatch')
        expected_w=np.where(expected_cand,np.clip((score-.4)/(.6+1e-6),0,1),0)*sem
        if not np.allclose(w,expected_w,atol=1e-6,rtol=0): raise ValueError('HN difficulty mismatch')
        self.steps=shape[1]
        self.all_pass=bool(np.array_equal(mask,cand))
        for key,value in [('candidate_occurrences',int(cand.sum())),('hard_negative_occurrences',int(mask.sum()))]:
            if key in m and int(m[key])!=value: raise ValueError('HN coverage metadata differs: '+key)
        provenance=m.get('provenance')
        if provenance is None:
            if _attesting_legacy:
                if expected_provenance is None: raise ValueError('Legacy attestation needs explicit resources')
                return
            if not attestation: raise ValueError('Legacy HN cache needs an explicit verified attestation')
            a=json.loads(Path(attestation).read_text(encoding='utf-8'))
            v=a.get('verification',{})
            if (a.get('schema')!='paper_semantic_attestation_v1' or
                a.get('cache_sha256')!=sha256(path) or
                v.get('all_negative_scores_recomputed') is not True or
                v.get('allclose') is not True or v.get('candidate_mask_differences')!=0 or
                v.get('negative_positions')!=negative.size or
                v.get('atol')!=2e-5 or v.get('rtol')!=2e-4):
                raise ValueError('HN attestation is incomplete or belongs to another cache')
            provenance=a.get('provenance')
        if not isinstance(provenance,dict) or not provenance:
            raise ValueError('HN initialization provenance missing')
        if expected_provenance is not None and provenance!=expected_provenance:
            raise ValueError('HN teacher initialization/config/data provenance differs')
        self.provenance=provenance
    def lookup(self, info):
        rows=[self.index[(f'{int(x[0])}/{int(x[1]):03d}',int(x[2]))] for x in info]
        return tuple(torch.from_numpy(self.data[k][rows].copy()).float() for k in ['hard_negative_mask','hard_negative_weight'])


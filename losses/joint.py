from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
from datasets.targets import precise_targets
from losses.objectives import LossConfig,compute_paper_losses
def denominators(batch):
    t=precise_targets(batch)
    return dict(binary=float(t['mask'].sum()), interval=float(t['interval_mask'].sum()),
                hard_negative=float((batch['hard_negative_weight']*batch['hard_negative_mask']*t['mask']).sum()),
                positive_margin=float((t['pm_mask']*t['mask']).sum()))


def joint_loss(outputs,batch,global_den=None):
    cfg=LossConfig(); t=precise_targets(batch)
    loss=compute_paper_losses(outputs,batch,t,cfg)
    local=denominators(batch); target=local if global_den is None else global_den
    components={}
    for key,den in [('warn','binary'),('final_future3','binary'),('future3_aux','binary'),('tcn_aux','binary'),('interval','interval'),('hard_negative','hard_negative'),('positive_margin','positive_margin')]:
        # Existing CE is a mean without eps; BCE/hinges have eps in denominator.
        n=local[den]+(0 if key=='interval' else 1e-6)
        components[key]=loss[key]*n/(target[den]+1e-6)
    c=components
    c['total']=1.25*(c['warn']+.9*c['hard_negative']+.45*c['positive_margin'])+c['final_future3']+.5*(c['future3_aux']+c['tcn_aux']+c['interval'])
    return c


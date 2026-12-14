from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
from models.paper_aligned_risk import PaperAlignedAccidentModel,PaperModelConfig
def initialize_model(checkpoint,device):
    if checkpoint.get('stage')!='paper_stage1_time_risk_initialization_raw_video': raise ValueError('Require raw-video Stage1 checkpoint')
    model=PaperAlignedAccidentModel(PaperModelConfig(**checkpoint['model_config'])).to(device)
    if any(not k.startswith(('base_accident.','future3.','risk_tcn.','interval.')) for k in checkpoint['time_risk_state_dict']):
        raise ValueError('Stage1 time-risk dictionary includes non-initialization modules')
    state={k:v for k,v in checkpoint['time_risk_state_dict'].items() if not k.startswith('base_accident.')}
    mismatch=model.load_state_dict(state,strict=False)
    if mismatch.unexpected_keys or any(not k.startswith(('base_accident.','fusion.','shn_predictor.')) for k in mismatch.missing_keys): raise ValueError(str(mismatch))
    model.base_accident.requires_grad_(False);model.freeze_reference_mapping()
    return model


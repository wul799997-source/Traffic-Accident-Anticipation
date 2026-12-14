#!/usr/bin/env python3
"""Unified fixed-model validation/test evaluation; final Warning and Final3 heads."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils.entrypoints import public_arguments,launch

if __name__=='__main__':
    args,extra=public_arguments(__doc__)
    if '--resume' in extra or '--mode' in extra or any(a.startswith(('--mode=','--resume=')) for a in extra):
        raise ValueError('Use --checkpoint for evaluation; training belongs in train.py')
    if not any(a=='--split' or a.startswith('--split=') for a in extra):
        if '--validation_smoke' in extra:raise ValueError('Smoke evaluation requires explicit --split val')
        extra.extend(['--split','test'])
    launch('scripts/joint_training.py',extra,kind='infer',resources_path=args.resources,dry_run=args.dry_run)

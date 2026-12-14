#!/usr/bin/env python3
"""Paper training: --stage temporal, semantic (offline), or joint (default)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils.entrypoints import public_arguments,launch

if __name__=='__main__':
    args,extra=public_arguments(__doc__,stage=True)
    if '--mode' in extra or any(a.startswith('--mode=') for a in extra):
        raise ValueError('train.py is training-only; use test.py for inference')
    scripts={'temporal':'scripts/time_risk_initialization.py',
             'semantic':'scripts/build_semantic_supervision.py','joint':'scripts/joint_training.py'}
    if '--help' in extra or '-h' in extra:print(__doc__)
    launch(scripts[args.stage],extra,kind=args.stage,resources_path=args.resources,dry_run=args.dry_run)

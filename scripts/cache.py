#!/usr/bin/env python3
"""Explicit optional fixed-observation cache workflows."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.entrypoints import launch

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,add_help=False)
    p.add_argument('action',choices=['build','import','validate'])
    p.add_argument('--resources',default='resources.local.json');p.add_argument('--dry-run',action='store_true')
    a,rest=p.parse_known_args()
    scripts={'build':'scripts/build_observation_cache.py','import':'scripts/import_observation_cache.py',
             'validate':'scripts/validate_observation_cache.py'}
    kind={'build':'build-cache','import':'import-cache','validate':'validate-cache'}
    launch(scripts[a.action],rest,kind=kind[a.action],resources_path=a.resources,dry_run=a.dry_run)

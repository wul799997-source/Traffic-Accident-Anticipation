#!/usr/bin/env python3
"""Read-only resource paths and dataset protocol preflight; no model execution."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.entrypoints import load_resources
from datasets.split_lists import read_clip_list, first_source_label_indices
from types import SimpleNamespace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resources',default='resources.local.json')
    p.add_argument('--stage',choices=['temporal','semantic','joint','infer','cache'],default='temporal')
    p.add_argument('--check-files',action='store_true',help='Also check every listed RGB video and coordinate file')
    p.add_argument('--split',choices=['val','test'],default='test',help='Evaluation manifest for --stage infer')
    a=p.parse_args();r=load_resources(a.resources)
    required=['dataset','visual_checkpoint','drive_checkpoint']
    if r.get('config'):required.append('config')
    required+=dict(temporal=[],semantic=['stage1_checkpoint','qwen_model'],joint=['stage1_checkpoint','hn_cache'],infer=['stage1_checkpoint','stage3_checkpoint'],cache=['stage1_checkpoint'])[a.stage]
    for key in required:
        if key not in r or not Path(r[key]).exists():raise FileNotFoundError('Missing resource: '+key)
        if key not in ['dataset','qwen_model'] and not Path(r[key]).is_file():raise ValueError('Expected file: '+key)
    if r.get('hn_attestation') and a.stage=='joint' and not Path(r['hn_attestation']).is_file():raise FileNotFoundError('Missing HN attestation')
    if a.stage=='semantic' and not (Path(r['qwen_model'])/'config.json').is_file():raise FileNotFoundError('Qwen must be a local model directory with config.json')
    phases={'temporal':['training','validation'],'semantic':['training'],
            'joint':['training','validation'],'cache':['training','validation'],
            'infer':['testing' if a.split=='test' else 'validation']}[a.stage]
    records={}
    for phase in phases:
        path=Path(r['dataset'])/phase/(phase+'.txt');data=path.read_bytes()
        rows=read_clip_list(path)
        digest=hashlib.sha256(data).hexdigest()
        if a.check_files:
            for row in rows:
                for part in ['rgb_videos/'+row[0]+'.avi','coordinate/'+row[0]+'_coordinate.txt']:
                    if not (Path(r['dataset'])/phase/part).is_file():raise FileNotFoundError('Missing listed dataset file in '+phase)
        records[phase]=dict(rows=len(rows),sha256=digest)
        if phase=='testing':
            view=SimpleNamespace(data_list=[x[0] for x in rows],labels=[x[1] for x in rows])
            records[phase]['evaluated_rows']=len(first_source_label_indices(view))
    print(json.dumps(dict(passed=True,stage=a.stage,lists=records,files_checked=a.check_files,
        limitation='Path/list preflight only; checkpoint architecture, supervision alignment and provider terms require their separate checks'),indent=2))
if __name__=='__main__':main()

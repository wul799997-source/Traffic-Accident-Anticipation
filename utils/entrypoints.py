"""Thin, explicit resource routing for the public training/evaluation entries."""
from __future__ import annotations
import argparse,json,os,runpy,shlex,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def load_resources(path='resources.local.json'):
    p=Path(path).expanduser()
    if not p.is_absolute():p=ROOT/p
    if not p.is_file():
        raise FileNotFoundError('Resource configuration not found. Copy resources.example.json '
                                'to resources.local.json, edit the paths, or pass --resources.')
    values=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(values,dict) or any(not isinstance(v,(str,type(None))) for v in values.values()):
        raise ValueError('Resource configuration must be an object containing string paths or null')
    return {k:str((Path(v).expanduser() if Path(v).expanduser().is_absolute() else p.parent/v).resolve())
            for k,v in values.items() if v}

def launch(script,argv,*,kind,resources_path='resources.local.json',dry_run=False):
    if '--help' in argv or '-h' in argv:
        command=[str(ROOT/script),'--help']
    else:
        r=load_resources(resources_path)
        defaults={'config':r.get('config',str(ROOT/'configs/frontend.yml')),'dataset':r.get('dataset'),
                  'drive_checkpoint':r.get('drive_checkpoint'),'visual_checkpoint':r.get('visual_checkpoint')}
        if kind not in ['temporal','import-cache']:
            defaults['stage1_checkpoint']=r.get('stage1_checkpoint')
        if kind in ['joint','validate-cache','runtime']:
            defaults.update(hn_cache=r.get('hn_cache'),hn_attestation=r.get('hn_attestation'))
        if kind=='semantic':defaults['qwen_model_path']=r.get('qwen_model')
        if kind=='infer':defaults.update(mode='infer',checkpoint=r.get('stage3_checkpoint'))
        if kind=='validate-cache':defaults['cache_root']=r.get('observation_cache')
        if kind=='import-cache':defaults['cache_root']=r.get('original_observation_cache')
        command=[str(ROOT/script)]
        for key,value in defaults.items():
            flag='--'+key
            if any(a==flag or a.startswith(flag+'=') for a in argv):continue
            if value is None:
                if key=='hn_attestation':continue # v2 caches carry their own provenance
                raise ValueError('Supply resource '+key+' or explicit '+flag)
            command.extend([flag,value])
        command.extend(argv)
    print('cwd:',ROOT,flush=True);print(shlex.join([sys.executable,'-B']+command),flush=True)
    if dry_run:return
    os.chdir(ROOT)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['PAPER_PUBLIC_COMMAND']=json.dumps([sys.executable]+sys.argv)
    sys.path.insert(0,str(ROOT))
    sys.argv=command
    runpy.run_path(command[0],run_name='__main__')

def public_arguments(description,stage=False):
    p=argparse.ArgumentParser(description=description,add_help=False)
    p.add_argument('--resources',default='resources.local.json')
    p.add_argument('--dry-run',action='store_true')
    if stage:p.add_argument('--stage',choices=['joint','temporal','semantic'],default='joint')
    return p.parse_known_args()

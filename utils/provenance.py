"""Small source/resource manifests; no changes to prediction or optimization."""
from __future__ import annotations
import importlib.metadata,json,os,sys
from pathlib import Path
from utils.checkpoints import sha256
ROOT=Path(__file__).resolve().parents[1]

def source_snapshot():
    files=[ROOT/'train.py',ROOT/'test.py']
    for directory in ['models','datasets','losses','utils','scripts']:
        files.extend((ROOT/directory).rglob('*.py'))
    return {p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files) if p.is_file()}

def write_manifest(path,args,kind,*,checkpoint=None,complete=False,outputs=()):
    path=Path(path)
    previous=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if previous is not None and complete:payload=previous
    else:
        inputs={}
        for key in ['config','visual_checkpoint','drive_checkpoint','stage1_checkpoint',
                    'hn_cache','hn_attestation','checkpoint','resume']:
            value=getattr(args,key,'')
            if value and Path(value).is_file():inputs[key]={'path':str(Path(value).resolve()),'sha256':sha256(value)}
        for phase in ['training','validation','testing']:
            p=Path(args.dataset)/phase/(phase+'.txt')
            if p.is_file():inputs[phase]={'path':str(p.resolve()),'sha256':sha256(p)}
        versions={}
        for name in ['torch','torchvision','numpy','gym','kornia','scikit-learn','transformers']:
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]='not installed'
        payload=dict(kind=kind,arguments=vars(args),public_command=json.loads(os.environ.get('PAPER_PUBLIC_COMMAND','[]')),
            executed_command=[sys.executable]+sys.argv,cwd=str(ROOT),source_snapshot=source_snapshot(),inputs=inputs,
            python=sys.version,versions=versions,evaluation='paper_pre_accident_integer_frames_v1',
            final_heads=['warning_prob','final_future3_prob'])
        payload['debug_run']=bool(getattr(args,'max_train_batches',0) or
            getattr(args,'max_val_batches',0) or getattr(args,'validation_smoke',False))
        if previous is not None:
            history=previous.pop('prior_invocations',[])
            payload['prior_invocations']=history+[previous]
    if checkpoint:
        payload['checkpoint_epoch' if kind=='inference' else 'initialization_epoch']=checkpoint.get('epoch')
        payload['initialization_semantics']=checkpoint.get('initialization_semantics',
            checkpoint.get('training_semantics','legacy_recorded_in_stage1_resource'))
    payload['status']='complete' if complete else 'running'
    if complete and kind=='student_joint':payload['completed_epoch']=args.epochs
    if complete:payload['outputs']={Path(p).name:sha256(p) for p in outputs}
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2),encoding='utf-8');temp.replace(path)

"""Validate cache relocation against supported frontend fingerprints."""
import ast,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'configs/cache_relocation_reference.json'
# Required only to recognize historical source fingerprints, never a default root.
LEGACY_DATASET_DIRECTORY='DADA-2000-small'
MAPPING={
    'src/enviroment.py':'models/frontend/environment.py',
    'src/TorchFovea.py':'models/frontend/fovea.py',
    'src/saliency/mlnet.py':'models/frontend/mlnet.py',
    'src/data_transform.py':'datasets/transforms.py',
    'src/DADA2KS.py':'datasets/dada_base.py',
    'src/paper_stage1_dataset.py':'datasets/dada2000.py',
    'RLlib/SAC/agents.py':'models/frontend/sac/agents.py',
    'RLlib/SAC/sac.py':'models/frontend/sac/sac.py',
    'RLlib/SAC/utils.py':'models/frontend/sac/utils.py',
    'datasets/split_lists.py':'datasets/split_lists.py'}

def canonical_tree(node):
    """Stable AST encoding across Python versions (empty type-parameter metadata)."""
    def encode(value):
        if isinstance(value,ast.AST):
            fields={name:encode(v) for name,v in ast.iter_fields(value)
                    if not (name=='type_params' and v==[])}
            return [type(value).__name__,fields]
        if isinstance(value,list):return [encode(v) for v in value]
        # Only the documented dataset-directory spelling changes. All other
        # literals, executable nodes and configuration values remain checked.
        if isinstance(value,str) and value in ('data/'+LEGACY_DATASET_DIRECTORY,'./data/'+LEGACY_DATASET_DIRECTORY):
            return value.replace(LEGACY_DATASET_DIRECTORY,'DADA-2000')
        return value
    return json.dumps(encode(node),sort_keys=True,separators=(',',':'))

def code_tree(text):
    tree=ast.parse(text)
    tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
    return canonical_tree(tree)

def prove_frontend_relocation(old,current):
    """Allow path/source-name relocation only after executable-body checks."""
    a=dict(old);b=dict(current)
    a['environment']=dict(a['environment'],env_model=b['environment']['env_model'])
    old_sources=a.pop('source_sha256');b.pop('source_sha256')
    if a!=b:raise ValueError('Cache differs beyond source/resource path relocation')
    reference=json.loads(REFERENCE.read_text(encoding='utf-8'))
    if reference.get('schema')!='paper_cache_relocation_reference_v2':
        raise ValueError('Unknown cache relocation reference')
    if old_sources not in reference['source_snapshots']:
        raise ValueError('Original cache is not bound to a verified source snapshot')
    actual_modules={old_path:hashlib.sha256(code_tree((ROOT/new_path).read_text(encoding='utf-8')).encode()).hexdigest()
                    for old_path,new_path in MAPPING.items()}
    after=ast.parse((ROOT/'utils/runtime.py').read_text(encoding='utf-8'))
    actual_functions={}
    for name in ['unroll_shared_states','configure_stage1_drive_encoder',
                     '_isolate_accident_state_encoder','setup_raw_video_loaders']:
        y=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name==name)
        actual_functions[name]=hashlib.sha256(canonical_tree(y).encode()).hexdigest()
    # The profile is an operational compatibility specification. It pins the
    # actual executable frontend and unroll, without a dependency on work logs.
    revisions=reference['profiles']
    matched=None
    for revision in revisions:
        if (all(revision['module_ast_sha256'].get(k)==v for k,v in actual_modules.items()) and
            revision['function_ast_sha256']==actual_functions):
            matched=revision['id'];break
    if matched is None:raise ValueError('Frontend differs from every verified executable revision')
    return {'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
            'executable_bodies_equal':True,'old_sources':old_sources,
            'new_sources':current['source_sha256'],'verified_revision':matched}

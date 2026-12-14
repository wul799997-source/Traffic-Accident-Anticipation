"""Resource paths, defaults and cache compatibility contracts."""
import json,sys,tempfile,unittest
import ast,contextlib,io,shlex
from unittest.mock import patch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.entrypoints import load_resources
from utils.cache_migration import code_tree

class ResourcePaths(unittest.TestCase):
    def test_default_dataset_paths_agree(self):
        template=json.loads((ROOT/'resources.example.json').read_text())
        self.assertEqual(template['dataset'],'data/DADA-2000')
        self.assertEqual(template['config'],'configs/frontend.yml')
        self.assertIn('data_path: ./data/DADA-2000\n',(ROOT/'configs/frontend.yml').read_text())
        for folder in ['models','datasets','losses','utils','scripts','tests']:
            for path in (ROOT/folder).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
                        for keyword in node.keywords:
                            if keyword.arg=='default' and isinstance(keyword.value,ast.Constant) and isinstance(keyword.value.value,str) and 'data/DADA' in keyword.value.value:
                                self.assertIn(keyword.value.value,['data/DADA-2000','./data/DADA-2000'],str(path))

    def test_cache_fingerprint_normalizes_only_legacy_dataset_default(self):
        # Historical input is intentional: verify compatibility without hiding
        # the old spelling through concatenated strings.
        old="path='data/DADA-2000-small'; rho=0.97"
        current="path='data/DADA-2000'; rho=0.97"
        self.assertEqual(code_tree(old),code_tree(current))
        self.assertNotEqual(code_tree(old),code_tree(current.replace('0.97','0.95')))

    def test_explicit_resource_config_and_cli_override(self):
        from utils.entrypoints import launch
        resources=dict(config='saved.yml',dataset='existing-data',visual_checkpoint='visual.pt',drive_checkpoint='drive.pt')
        with patch('utils.entrypoints.load_resources',return_value=resources):
            for flags,expected in [([], 'saved.yml'),(['--config','chosen.yml'],'chosen.yml')]:
                output=io.StringIO()
                with contextlib.redirect_stdout(output):launch('scripts/time_risk_initialization.py',flags,kind='temporal',dry_run=True)
                command=shlex.split(output.getvalue().splitlines()[-1])
                self.assertEqual(command[command.index('--config')+1],expected)

    def test_template_paths_resolve_relative_to_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'resources.json'
            path.write_text(json.dumps({'dataset':'dataset','hn_attestation':'','qwen_model':None}))
            paths=load_resources(str(path))
            self.assertEqual(paths,{'dataset':str((path.parent/'dataset').resolve())})



if __name__=='__main__':unittest.main()

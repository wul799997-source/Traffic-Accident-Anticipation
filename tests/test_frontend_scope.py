"""The retained pretrained container has no retired training or prediction route."""
import copy,json,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,yaml
from easydict import EasyDict
from models.frontend.sac.sac import SAC
from models.frontend import environment
from utils.runtime import configure_stage1_drive_encoder
from utils.cache_migration import prove_frontend_relocation

class FrontendScope(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_retired_training_routes_and_models_absent(self):
        for name in ['update_parameters','update_critic','update_actor','update_future3_head',
                     'load_finetune_checkpoint','select_action','_load_internal_tcn_future3']:
            self.assertFalse(hasattr(SAC,name),name)
        for path in ['models/frontend/sac/tcn.py','models/frontend/tasednet.py','losses/frontend_losses.py']:
            self.assertFalse((ROOT/path).exists(),path)

    def test_minimal_config_and_pretrained_parameter_slots(self):
        cfg=EasyDict(yaml.safe_load((ROOT/'configs/frontend.yml').read_text()))
        self.assertEqual(set(cfg.SAC),{'hidden_size','dim_state','dim_action_acc','dim_action_fix','type_acc','type_fix','arch_type','dim_latent'})
        agent=SAC(cfg.SAC,device=torch.device('cpu'));selected=configure_stage1_drive_encoder(agent)
        self.assertEqual(len(selected),16);self.assertEqual(sum(p.numel() for p in selected),58304)
        for name in ['mean_linear','log_std_linear','future3_linear']:
            self.assertIn(name+'.weight',agent.policy_accident.state_dict())
            self.assertFalse(getattr(agent.policy_accident,name).weight.requires_grad)
        for module in [agent.policy_fixation,agent.critic,agent.critic_target,agent.decoder]:
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))

    def test_observation_frontend_cannot_enable_rl_or_dynamic_feedback(self):
        cfg=EasyDict(yaml.safe_load((ROOT/'configs/frontend.yml').read_text()))
        stub=lambda *a,**k:SimpleNamespace(output_shape=[60,80])
        with patch.object(environment,'MLNet',stub),patch.object(environment,'TorchFovea',stub):
            env=environment.DashCamEnv(cfg.ENV,device=torch.device('cpu'))
            with self.assertRaises(ValueError):env.step(torch.zeros(1,3),isTraining=True)
            bad=copy.deepcopy(cfg.ENV);bad.fusion='dynamic'
            with self.assertRaises(ValueError):environment.DashCamEnv(bad,device=torch.device('cpu'))
            self.assertFalse(hasattr(env,'get_reward'))

    def test_cache_profile_pins_frontend_and_configuration(self):
        reference=json.loads((ROOT/'configs/cache_relocation_reference.json').read_text())
        revision=reference['profiles'][-1]
        before=dict(environment={'env_model':'old','rho':.97},source_sha256=reference['source_snapshots'][0])
        after=dict(environment={'env_model':'new','rho':.97},source_sha256={})
        self.assertEqual(prove_frontend_relocation(before,after)['verified_revision'],revision['id'])
        after['environment']['rho']=.95
        with self.assertRaises(ValueError):prove_frontend_relocation(before,after)
        after['environment']['rho']=.97
        with patch('utils.cache_migration.code_tree',return_value='unregistered frontend'):
            with self.assertRaises(ValueError):prove_frontend_relocation(before,after)

if __name__=='__main__':unittest.main()

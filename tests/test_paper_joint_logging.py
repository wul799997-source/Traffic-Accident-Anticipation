"""Validation logging must equal the existing full-batch joint loss."""
import sys,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from models.paper_aligned_risk import PaperAlignedAccidentModel,PaperModelConfig
from datasets.targets import make_batch
from losses.joint import joint_loss
from scripts import joint_training as train

class ValidationLoggingTest(unittest.TestCase):
    def test_gradient_diagnostics_do_not_change_optimizer_update(self):
        torch.set_num_threads(1);torch.manual_seed(9)
        cfg=PaperModelConfig(input_dim=8,future_dim=8,tcn_hidden_dim=8,tcn_feature_dim=8,interval_hidden_dim=8,shn_hidden_dim=8)
        first=PaperAlignedAccidentModel(cfg);second=PaperAlignedAccidentModel(cfg)
        second.load_state_dict(first.state_dict())
        info=torch.tensor([[1,1,0,149,1,18,3.],[1,2,0,149,0,-1,-1]],dtype=torch.float32)
        zeros=torch.zeros(2,30);batch=make_batch(info,30,5,1,(zeros,zeros),'cpu')
        h=torch.randn(2,30,8);state=torch.get_rng_state().clone()
        for model,probe in [(first,False),(second,True)]:
            torch.set_rng_state(state);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
            out=model(h,include_base=False)
            if probe:
                targets=train.precise_targets(batch)
                for k,target in [('warning_logit','warning'),('final_future3_logit','future3')]:
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(out[k],targets[target])
                    torch.autograd.grad(loss,list(model.parameters()),retain_graph=True,allow_unused=True)
            joint_loss(out,batch)['total'].backward();opt.step()
        for name,value in first.state_dict().items():torch.testing.assert_close(value,second.state_dict()[name],atol=0,rtol=0)

    def test_validation_unequal_microbatch_normalization(self):
        torch.set_num_threads(1);torch.manual_seed(3)
        cfg=PaperModelConfig(input_dim=8,future_dim=8,tcn_hidden_dim=8,tcn_feature_dim=8,interval_hidden_dim=8,shn_hidden_dim=8)
        model=PaperAlignedAccidentModel(cfg).eval();h=torch.randn(3,30,8)
        info=torch.tensor([[1,1,0,149,1,18,3.0],[1,2,0,149,0,-1,-1],[1,3,0,149,1,10,1.67]],dtype=torch.float32)
        zeros=torch.zeros(3,30);batch=make_batch(info,30,5,1,(zeros,zeros),'cpu')
        expected=joint_loss(model(h,include_base=False),batch)
        loader=[(h[:2],None,None,info[:2]),(h[2:],None,None,info[2:])]
        original=train.encode_shared_states
        train.encode_shared_states=lambda env,agent,video,*a,**k:video
        agent=SimpleNamespace(policy_accident=torch.nn.Identity(),policy_fixation=torch.nn.Identity())
        args=SimpleNamespace(max_val_batches=0,observation_cache_dir='',frame_interval=5)
        env=SimpleNamespace(device='cpu',step_size=1)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                before=torch.get_rng_state().clone()
                result=train.evaluate(loader,env,agent,model,args,None,Path(tmp)/'predictions.npz')
                self.assertTrue(torch.equal(before,torch.get_rng_state()))
            for k,v in expected.items():self.assertAlmostEqual(result['loss_'+k],float(v.detach()),places=5,msg=k)
            self.assertEqual(result['hn_supervision_available'],0.)
            self.assertEqual(result['loss_hard_negative'],0.)
        finally:train.encode_shared_states=original
if __name__=='__main__':unittest.main(verbosity=2)

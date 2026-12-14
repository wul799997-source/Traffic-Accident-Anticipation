"""Executable Stage-3 contracts; CPU synthetic tests need no video runtime."""
import sys, unittest, tempfile, copy,json
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from models.paper_aligned_risk import PaperAlignedAccidentModel,PaperModelConfig
from datasets.targets import precise_targets, make_batch
from losses.joint import joint_loss, denominators
from datasets.semantic_cache import HardNegativeCache
from models.factory import initialize_model
from utils.checkpoints import atomic_save, rng_state, restore_rng

class JointMVPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        self.cfg=PaperModelConfig(input_dim=8,future_dim=8,tcn_hidden_dim=8,tcn_feature_dim=8,
            interval_hidden_dim=8,shn_hidden_dim=8,tcn_dropout=0.,interval_dropout=0.,shn_dropout=0.)
        self.model=PaperAlignedAccidentModel(self.cfg)
        self.model.base_accident.requires_grad_(False);self.model.freeze_reference_mapping()
        info=torch.tensor([[1,1,0,149,1,18,3.0],[1,2,0,149,0,-1,-1],[1,3,0,149,1,10,1.67]],dtype=torch.float32)
        hn=torch.tensor([[0.]*9,[1.]*9,[0.]*9])
        self.batch=make_batch(info,9,5,1,(hn,hn*.6),'cpu')
        self.x=torch.randn(3,9,8)

    def test_final_losses_reach_each_upstream_group_and_updates(self):
        encoder=torch.nn.Linear(8,8)
        groups={'encoder':list(encoder.parameters()),'future3':list(self.model.future3.parameters()),
            'tcn':list(self.model.risk_tcn.parameters()),'interval':list(self.model.interval.parameters()),
            'fusion':list(self.model.fusion.parameters()),'final':list(self.model.shn_predictor.parameters())}
        named=list(encoder.named_parameters())+[('model.'+n,p) for n,p in self.model.named_parameters()]
        params=[p for _,p in named if p.requires_grad]
        before={n:p.detach().clone() for n,p in named}
        out=self.model(encoder(self.x),include_base=False)
        self.assertIsNone(out['base_accident_logit'])
        for k in ['warning_logit','final_future3_logit']:
            target=precise_targets(self.batch)
            element=torch.nn.functional.binary_cross_entropy_with_logits(out[k],target['warning' if k=='warning_logit' else 'future3'],reduction='none')
            loss=(element*target['mask']).sum()/target['mask'].sum()
            gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
            grads={id(p):g for p,g in zip(params,gs)}
            for name,ps in groups.items():
                norm=sum(float(grads[id(p)].abs().sum()) for p in ps if p.requires_grad and grads[id(p)] is not None)
                self.assertGreater(norm,0,(k,name))
        loss=joint_loss(out,self.batch)['total'];self.assertTrue(torch.isfinite(loss))
        opt=torch.optim.AdamW(params,lr=1e-4);loss.backward();opt.step()
        for name,ps in groups.items():
            self.assertTrue(any(not torch.equal(p,before[n]) for n,p in named if any(p is v for v in ps)),name)
        for n,p in named:
            if not p.requires_grad:self.assertTrue(torch.equal(p,before[n]),n);self.assertIsNone(p.grad)

    def test_logical_batch_accumulation_matches_full_batch(self):
        self.batch['valid_mask'][0,:2]=0
        full=self.model(self.x,include_base=False)
        l=joint_loss(full,self.batch);l['total'].backward()
        expected={n:p.grad.clone() for n,p in self.model.named_parameters() if p.grad is not None}
        self.model.zero_grad(set_to_none=True);acc={}
        # Uneven final microbatch, different HN and interval denominators.
        den=denominators(self.batch)
        for start,end in [(0,1),(1,3)]:
            b={k:v[start:end] for k,v in self.batch.items()}
            result=joint_loss(self.model(self.x[start:end],include_base=False),b,den)
            result['total'].backward()
            for k,v in result.items():acc[k]=acc.get(k,0)+float(v.detach())
        for k,v in l.items():self.assertAlmostEqual(float(v.detach()),acc[k],places=5,msg=k)
        for n,p in self.model.named_parameters():
            if n in expected:torch.testing.assert_close(p.grad,expected[n],atol=3e-6,rtol=2e-5,msg=n)

    def test_exact_interval_edges_and_post_toa_mask(self):
        b=dict(self.batch);b['label']=torch.tensor([1.]);b['toa']=torch.tensor([0.])
        b['cur_times']=torch.zeros(1,9);b['valid_mask']=torch.ones(1,9)
        b['delta_frames']=torch.tensor([[91,90,61,60,31,30,1,0,-1]])
        t=precise_targets(b)
        self.assertEqual(t['interval_class'].tolist(),[[-1,2,2,1,1,0,0,-1,-1]])
        self.assertEqual(t['mask'].tolist(),[[1,1,1,1,1,1,1,0,0]])

    def test_evaluation_uses_the_same_exact_frame_boundaries(self):
        from utils.metrics import evaluate_predictions
        data=dict(gt_labels=np.array([1,0]),toas=np.array([110/30,-1]),
            cur_times=np.array([[80/30,50/30,20/30]]*2),valid_mask=np.ones((2,3)),
            delta_frames=np.array([[30,60,90],[-110,-80,-50]]))
        score=np.array([[.9]*3,[.1]*3])
        metric=evaluate_predictions(score,score,data,interval_scores=np.stack([np.eye(3),np.eye(3)]))
        self.assertEqual(metric['Interval Accuracy'],1.)
        self.assertEqual(metric['Future-3s AUC'],1.)

    def test_causality_and_probability_contract(self):
        self.model.eval();a=self.model(self.x,include_base=False)
        x=self.x.clone();x[:,5:]+=torch.randn_like(x[:,5:])*100
        b=self.model(x,include_base=False)
        for k in ['warning_prob','final_future3_prob','future3_prob','tcn_prob','interval_prob']:
            torch.testing.assert_close(a[k][:,:5],b[k][:,:5],atol=1e-6,rtol=1e-6)
            self.assertTrue(bool(((a[k]>=0)&(a[k]<=1)).all()))
        torch.testing.assert_close(a['interval_prob'].sum(-1),torch.ones(3,9))
        torch.testing.assert_close(a['interval_risk'].sum(-1),a['future3_prob'])
        self.assertEqual(tuple(a['interval_prob'].shape),(3,9,3))

    def test_initialization_restores_only_temporal_heads(self):
        state={k:v.clone() for k,v in self.model.state_dict().items() if k.startswith(('base_accident.','future3.','risk_tcn.','interval.'))}
        ck=dict(stage='paper_stage1_time_risk_initialization_raw_video',model_config=self.cfg.to_dict(),time_risk_state_dict=state)
        new=initialize_model(ck,'cpu')
        for n,p in new.state_dict().items():
            if n.startswith(('future3.','risk_tcn.','interval.')):torch.testing.assert_close(p,state[n],atol=0,rtol=0)
        self.assertTrue(all(not p.requires_grad for p in new.risk_tcn.reference_linear.parameters()))
        self.assertTrue(all(not p.requires_grad for p in new.base_accident.parameters()))
        self.assertTrue(all(p.requires_grad for p in new.fusion.parameters()))
        bad=copy.deepcopy(ck);bad['time_risk_state_dict'].pop('future3.readout.bias')
        with self.assertRaises(ValueError):initialize_model(bad,'cpu')

    def test_hn_identity_reorder_and_reject_misalignment(self):
        ds=SimpleNamespace(data_list=['1/001','1/002'],clips=[(0,149),(5,154)],labels=[0,1])
        score=np.array([[.5,.9],[.7,.8]],dtype=np.float32)
        cand=np.array([[1,1],[0,0]],dtype=np.float32)
        d=dict(vids=np.array(ds.data_list),clip_start_frames=np.array([0,5]),gt_labels=np.array([0,1]),
            raw_frame_indices=np.array([[0,5],[5,10]]),teacher_score=score,
            teacher_candidate_mask=cand,semantic_mask=cand,hard_negative_mask=cand,
            hard_negative_weight=np.clip((score-.4)/(.6+1e-6),0,1)*cand)
        d['metadata']=np.asarray(json.dumps(dict(formal_semantic_cache=True,dry_run_keep_all=False,
            complete_candidate_coverage=True,candidate_threshold=.4,
            teacher_score_definition='future3_prob (p_3s^tea)',provenance={'fixture':'synthetic'})))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.npz';np.savez(p,**{k:v[::-1] if v.ndim else v for k,v in d.items()})
            cache=HardNegativeCache(p,ds);m,w=cache.lookup(torch.tensor([[1,1,0],[1,2,5]]))
            np.testing.assert_array_equal(m.numpy(),cand)
            d['raw_frame_indices'][0,0]=1;np.savez(p,**d)
            with self.assertRaises(ValueError):HardNegativeCache(p,ds)

    def test_checkpoint_optimizer_rng_roundtrip(self):
        opt=torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],lr=1e-4)
        joint_loss(self.model(self.x,include_base=False),self.batch)['total'].backward();opt.step()
        generator=torch.Generator().manual_seed(3);state=rng_state(generator)
        expected=torch.rand(4);restore_rng(state,generator);torch.testing.assert_close(torch.rand(4),expected)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'last.pt';atomic_save(path,dict(model=self.model.state_dict(),optimizer=opt.state_dict()))
            restored=PaperAlignedAccidentModel(self.cfg);restored.load_state_dict(torch.load(path,weights_only=False)['model'])
            self.model.eval();restored.eval()
            torch.testing.assert_close(self.model(self.x)['warning_prob'],restored(self.x)['warning_prob'])
            restored.base_accident.requires_grad_(False);restored.freeze_reference_mapping()
            opt2=torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad],lr=1e-4)
            opt2.load_state_dict(torch.load(path,weights_only=False)['optimizer'])
            for m,o in [(self.model,opt),(restored,opt2)]:
                o.zero_grad();joint_loss(m(self.x,include_base=False),self.batch)['total'].backward();o.step()
            for n,p in self.model.state_dict().items():torch.testing.assert_close(p,restored.state_dict()[n],atol=0,rtol=0)

if __name__=='__main__':unittest.main(verbosity=2)

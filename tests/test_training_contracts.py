"""Exact targets, temporal reductions and fixed-supervision input contracts."""
import copy,json,sys,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from datasets.targets import build_targets,make_batch
from datasets.semantic_cache import HardNegativeCache
from losses.temporal import Stage1LossConfig,compute_stage1_losses,temporal_denominators
from models.paper_aligned_risk import PaperAlignedAccidentModel,PaperModelConfig
from utils.cache_migration import prove_frontend_relocation

class TrainingContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(31)

    def test_temporal_loss_and_optimizer_update_match_uneven_microbatches(self):
        cfg=PaperModelConfig(input_dim=8,future_dim=8,tcn_hidden_dim=8,tcn_feature_dim=8,
            interval_hidden_dim=8,shn_hidden_dim=8,tcn_dropout=0,interval_dropout=0,shn_dropout=0)
        full=PaperAlignedAccidentModel(cfg);micro=PaperAlignedAccidentModel(cfg)
        micro.load_state_dict(full.state_dict())
        h=torch.randn(3,30,8)
        info=torch.tensor([[1,1,0,149,1,0,4.333333],[1,2,0,149,0,-1,-1],[1,3,0,149,1,0,2.333333]])
        batch=make_batch(info,30,5,1,(torch.zeros(3,30),torch.zeros(3,30)),'cpu')
        batch['valid_mask'][0,:3]=0
        target=build_targets(batch);den=temporal_denominators(target);cfg_loss=Stage1LossConfig()
        opt1=torch.optim.AdamW(full.parameters(),lr=1e-4);opt2=torch.optim.AdamW(micro.parameters(),lr=1e-4)
        expected=compute_stage1_losses(full.forward_time_init(h),target,cfg_loss)
        expected['total'].backward()
        accumulated={}
        for start,end in [(0,1),(1,3)]:
            sub={k:v[start:end] for k,v in batch.items()}
            got=compute_stage1_losses(micro.forward_time_init(h[start:end]),build_targets(sub),cfg_loss,den)
            got['total'].backward()
            for k,v in got.items():accumulated[k]=accumulated.get(k,0)+float(v.detach())
        for k,v in expected.items():self.assertAlmostEqual(float(v.detach()),accumulated[k],places=5)
        for (n,p),(q,r) in zip(full.named_parameters(),micro.named_parameters()):
            self.assertEqual(n,q)
            if p.grad is not None:torch.testing.assert_close(p.grad,r.grad,atol=3e-6,rtol=3e-5)
        opt1.step();opt2.step()
        for n,p in full.state_dict().items():torch.testing.assert_close(p,micro.state_dict()[n],atol=2e-7,rtol=1e-5)

    def test_stage1_cpu_cuda_closed_boundaries_and_zero_interval(self):
        expected=[2,1,0,-1]
        values=[]
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            # Historical CPU 2.000000238 subtraction must not change class.
            time=torch.tensor([[40/30,70/30,100/30,130/30]],dtype=torch.float32,device=device)
            b=dict(label=torch.tensor([1.],device=device),toa=torch.tensor([130/30],dtype=torch.float32,device=device),
                cur_times=time,valid_mask=torch.ones(1,4,device=device))
            t=build_targets(b);values.append(t['interval_class'].cpu())
            self.assertEqual(t['interval_class'].tolist(),[expected])
        for x in values[1:]:torch.testing.assert_close(values[0],x,atol=0,rtol=0)
        logits={k:torch.zeros(1,4,requires_grad=True) for k in ['base_accident_logit','future3_logit','tcn_logit']}
        logits['interval_logits']=torch.zeros(1,4,3,requires_grad=True)
        b=dict(label=torch.zeros(1),toa=-torch.ones(1),cur_times=torch.arange(4)[None,:]/6,valid_mask=torch.ones(1,4))
        loss=compute_stage1_losses(logits,build_targets(b),Stage1LossConfig())
        self.assertEqual(float(loss['interval']),0);loss['total'].backward()
        self.assertTrue(torch.isfinite(logits['base_accident_logit'].grad).all())

    def fixture(self):
        ds=SimpleNamespace(data_list=['1/001','1/002'],clips=[(0,149),(5,154)],labels=[0,1])
        score=np.array([[.5,.9],[np.nan,np.nan]],dtype=np.float32);cand=np.array([[1,1],[0,0]],dtype=np.float32)
        meta=dict(formal_semantic_cache=True,dry_run_keep_all=False,complete_candidate_coverage=True,
            candidate_threshold=.4,teacher_score_definition='future3_prob (p_3s^tea)',provenance={'fixture':'correct'})
        data=dict(vids=np.array(ds.data_list),clip_start_frames=np.array([0,5]),gt_labels=np.array([0,1]),
            raw_frame_indices=np.array([[0,5],[5,10]]),teacher_score=score,teacher_candidate_mask=cand,
            semantic_mask=cand.copy(),hard_negative_mask=cand.copy(),hard_negative_weight=np.where(cand>0,(score-.4)/(.6+1e-6),0))
        return ds,data,meta

    def test_hn_rejects_smoke_incomplete_and_wrong_teacher(self):
        ds,data,meta=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'hn.npz'
            def save(d,m):np.savez(path,**d,metadata=np.asarray(json.dumps(m)))
            save(data,meta);HardNegativeCache(path,ds,expected_provenance={'fixture':'correct'})
            with self.assertRaises(ValueError):HardNegativeCache(path,ds,expected_provenance={'fixture':'wrong'})
            for change in [dict(dry_run_keep_all=True),dict(formal_semantic_cache=False),dict(complete_candidate_coverage=False)]:
                save(data,dict(meta,**change))
                with self.assertRaises(ValueError):HardNegativeCache(path,ds)
            bad=copy.deepcopy(data)
            bad['teacher_score'][0]=np.nan
            for k in ['teacher_candidate_mask','semantic_mask','hard_negative_mask','hard_negative_weight']:bad[k][0]=0
            save(bad,meta)
            with self.assertRaises(ValueError):HardNegativeCache(path,ds)
            legacy=dict(meta);legacy.pop('provenance');save(data,legacy)
            with self.assertRaises(ValueError):HardNegativeCache(path,ds)

    def test_migration_rejects_changed_algorithm_or_configuration(self):
        # A mismatched configured rho is rejected before any source exceptions.
        a=dict(environment={'env_model':'old','rho':.97},source_sha256={})
        b=dict(environment={'env_model':'new','rho':.95},source_sha256={})
        with self.assertRaises(ValueError):prove_frontend_relocation(a,b)

    def test_semantic_producer_never_marks_incomplete_teacher_formal(self):
        # A two-position synthetic artifact, mocked VLM; no Qwen model/data run.
        from scripts import build_semantic_supervision as sem
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'training').mkdir();(root/'training/training.txt').write_text('fixture')
            for name in ['stage1.pt','drive.pt','visual.pt','frontend.yml','teacher.npz']:(root/name).write_bytes(b'fixture')
            dest=root/'semantic';dest.mkdir()
            cfg=SimpleNamespace(ENV=SimpleNamespace(frame_interval=5,step_size=1,data_path=str(root),env_model=str(root/'visual.pt')),
                                _config_path=str(root/'frontend.yml'))
            args=SimpleNamespace(max_qwen_frames=0,reuse_qwen_jsonl='',dry_run_keep_all=False,
                qwen_model_path='mock',output_dir=str(dest),no_progress=True,keep_extracted_frames=False,
                _teacher_formal_complete=False,stage1_checkpoint=str(root/'stage1.pt'),_drive_checkpoint=str(root/'drive.pt'),
                candidate_threshold=.4)
            score=np.array([[.8,.2]],dtype=np.float32);candidate=np.array([[True,False]])
            artifact=sem.TeacherArtifacts(labels=np.array([0]),vids=np.array(['1/001']),clip_start_frames=np.array([0]),
                clip_end_frames=np.array([9]),original_toa_frames=np.array([-1]),cur_times=np.array([[0,1/6]]),
                valid_mask=np.ones((1,2)),raw_frame_indices=np.array([[0,5]]),teacher_score=score,candidate_mask=candidate,
                difficulty=np.where(candidate,(score-.4)/(.6+1e-6),0))
            def image(*args):
                path=Path(args[-1]);path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b'fake-image-fixture')
            with patch.object(sem,'qwen_model_identity',return_value='mock'),patch.object(sem,'load_qwen_model',return_value=(None,None)),\
                 patch.object(sem,'extract_raw_frame',side_effect=image),patch.object(sem,'qwen_single_frame',return_value=(True,'{"usable": true}')):
                _,metadata=sem.build_semantic_cache(artifact,cfg,args,str(root/'teacher.npz'))
            self.assertTrue(metadata['complete_candidate_coverage'])
            self.assertFalse(metadata['formal_semantic_cache'])
            self.assertFalse(metadata['teacher_formal_complete'])

if __name__=='__main__':unittest.main(verbosity=2)

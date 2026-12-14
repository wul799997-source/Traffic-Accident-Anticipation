"""Synthetic user-list checks; no experimental data or fixed split sizes."""
import contextlib,io,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from datasets.dada2000 import PaperStage1DADA2KS
from datasets.dada_base import DADA2KS
from datasets.split_lists import read_clip_list,first_source_label_indices
from utils.runtime import setup_raw_video_loaders

class UserSplitTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def manifest(self,phase,text):
        p=self.root/phase/(phase+'.txt');p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(text,encoding='utf-8');return p
    def cfg(self):
        return NS(ENV=NS(data_path=str(self.root),frame_interval=5,use_salmap=False,
            input_shape=[480,640],output_shape=[60,80],image_shape=[330,792]))

    def test_arbitrary_counts_keep_rows_exact_timestamps_and_loader_rng(self):
        self.manifest('training','1/001 1 0 149 137\n1/001 1 5 154 137\n2/003 0 0 149 -1\n')
        self.manifest('validation','3/001 1 0 149 130\n3/002 0 0 149 -1\n')
        before=torch.get_rng_state()
        train,val=setup_raw_video_loaders(self.cfg(),batch_size=2,num_workers=0,seed=11)
        self.assertEqual((len(train.dataset),len(val.dataset)),(3,2))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        ds=train.dataset;legacy=DADA2KS(str(self.root),'training',interval=5,data_aug=True)
        self.assertEqual((ds.data_list,ds.clips,ds.labels,ds.toas),
                         (legacy.data_list,legacy.clips,legacy.labels,legacy.toas))
        for i in range(len(ds)):np.testing.assert_array_equal(ds.gather_info(i)[:6],legacy.gather_info(i))
        self.assertAlmostEqual(float(ds.gather_info(0)[6]),137/30,places=5)

    def test_test_only_manifest_and_first_source_label_selection(self):
        self.manifest('testing','1/001 1 0 149 137\n1/001 1 5 154 137\n2/001 0 0 149 -1\n')
        loader,=setup_raw_video_loaders(self.cfg(),batch_size=2,num_workers=0,seed=11,phases=('testing',))
        self.assertEqual(len(loader.dataset),3)
        self.assertEqual(first_source_label_indices(loader.dataset),[0,2])
        self.assertFalse((self.root/'training').exists())

    def test_invalid_rows_rejected(self):
        invalid=['','source_id label start end toa','1/001 2 0 149 130',
            '../001 1 0 149 130','1/1 1 0 149 130','1/001 0 0 149 12',
            '1/001 1 0 149 200','1/001 1 -1 148 100','1/001 1 20 10 20',
            '1/001 1 0 140 100','1/001 1 0.0 149 100',
            '1/001 1 0 149 130\n1/001 1 0 149 131']
        for text in invalid:
            with self.subTest(text=text),self.assertRaises(ValueError):
                read_clip_list(self.manifest('training',text))

    def test_whitespace_and_bom(self):
        self.assertEqual(read_clip_list(self.manifest('training','\ufeff\n  1/001\t1  0 149 137\n\n')),
                         [('1/001',1,0,149,137)])

    def test_preflight_checks_only_current_stage_and_actual_files(self):
        from scripts import check_resources
        self.manifest('testing','1/001 1 0 149 130\n1/001 1 5 154 130\n2/001 0 0 149 -1\n')
        bindings={'dataset':str(self.root)}
        for key in ['visual_checkpoint','drive_checkpoint','stage1_checkpoint','stage3_checkpoint']:
            p=self.root/(key+'.pt');p.write_bytes(b'fixture');bindings[key]=str(p)
        for v in ['1/001','2/001']:
            for part in ['rgb_videos/'+v+'.avi','coordinate/'+v+'_coordinate.txt']:
                p=self.root/'testing'/part;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
        output=io.StringIO()
        with patch.object(check_resources,'load_resources',return_value=bindings),\
             patch('sys.argv',['check_resources.py','--stage','infer','--check-files']),\
             contextlib.redirect_stdout(output):check_resources.main()
        lists=json.loads(output.getvalue())['lists']
        self.assertEqual(set(lists),{'testing'})
        self.assertEqual((lists['testing']['rows'],lists['testing']['evaluated_rows']),(3,2))
        (self.root/'testing/rgb_videos/2/001.avi').unlink()
        with patch.object(check_resources,'load_resources',return_value=bindings),\
             patch('sys.argv',['check_resources.py','--stage','infer','--check-files']),\
             self.assertRaises(FileNotFoundError):check_resources.main()

    def test_stage1_preflight_accepts_user_counts(self):
        from scripts.time_risk_initialization import check_paper_alignment
        agent=NS(arch_type='rae',policy_accident=NS(lstm_cell=NS(hidden_size=64)))
        model=NS(config=NS(input_dim=64,tcn_layers=3,tcn_kernel_size=3,interval_count=3))
        check_paper_alignment(self.cfg(),agent,model,NS(dataset=range(3)),NS(dataset=range(2)),NS())

    def test_stage2_preflight_accepts_user_counts(self):
        from scripts.build_semantic_supervision import preflight
        self.manifest('training','1/001 1 0 149 137\n2/001 0 0 149 -1\n')
        ds=PaperStage1DADA2KS(str(self.root),'training',interval=5)
        args=NS(candidate_threshold=.4,batch_size=2,max_teacher_batches=0,
                max_qwen_frames=0,allow_nonstandard_protocol=False)
        preflight(args,self.cfg(),ds,NS(len_clip=1,step_size=1),{'paper_target_batch_size':32})

    def test_cache_validator_reports_actual_user_counts(self):
        from scripts import validate_observation_cache as validator
        from utils.observation_cache import finish_cache
        self.manifest('training','1/001 1 0 149 137\n2/001 0 0 149 -1\n')
        self.manifest('validation','3/001 0 0 149 -1\n')
        cfg=self.cfg();cfg.SAC=NS();cfg.ENV.saliency='MLNet'
        paths={}
        for name in ['config','drive_checkpoint','stage1_checkpoint','visual_checkpoint','hn_cache']:
            p=self.root/(name+'.fixture');p.write_bytes(name.encode());paths[name]=str(p)
        cfg.ENV.env_model=paths['visual_checkpoint']
        loaders=setup_raw_video_loaders(cfg,batch_size=2,num_workers=0,seed=11)
        for split,loader in zip(['train','val'],loaders):
            ds=loader.dataset
            for v in ds.data_list:
                p=self.root/ds.phase/'rgb_videos'/(v+'.avi')
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
            cache=self.root/'cache'/split;cache.mkdir(parents=True)
            np.save(cache/'observations.npy',np.zeros((len(ds),30,128),dtype=np.float32))
            info=np.stack([ds.gather_info(i) for i in range(len(ds))])
            finish_cache(cache,ds,{'fixture':True},info,np.arange(len(ds)),0.)
        ds=loaders[0].dataset
        hn=NS(index={(v,c[0]):i for i,(v,c) in enumerate(zip(ds.data_list,ds.clips))},
            data={'gt_labels':np.array(ds.labels),'raw_frame_indices':np.array([c[0]+np.arange(30)*5 for c in ds.clips]),
                  'hard_negative_mask':np.zeros((len(ds),30))},all_pass=True)
        helper=NS(load_runtime_config=lambda a,d:cfg,configure_stage1_drive_encoder=lambda a:None,
                  setup_raw_video_loaders=setup_raw_video_loaders)
        agent=NS(load_models_from_file=lambda p:None)
        report=self.root/'alignment.json'
        argv=['validate_observation_cache.py','--dataset',str(self.root),
              '--cache_root',str(self.root/'cache'),'--report',str(report)]
        for name,p in paths.items():argv.extend(['--'+name,p])
        with patch('sys.argv',argv),patch.object(validator,'stage1_helpers',return_value=helper),\
             patch('models.frontend.sac.sac.SAC',return_value=agent),\
             patch.object(validator,'frontend_contract',return_value={'fixture':True}),\
             patch.object(validator,'HardNegativeCache',return_value=hn),\
             contextlib.redirect_stdout(io.StringIO()):validator.main()
        result=json.loads(report.read_text())
        self.assertEqual((result['training_clips'],result['validation_clips']),(2,1))
        self.assertEqual((result['training_frames'],result['validation_frames']),(60,30))

    def test_reused_teacher_matches_user_rows_and_timestamps(self):
        from scripts.build_semantic_supervision import preflight_reused_teacher_cache
        from datasets.semantic_protocol import build_candidate_mask,compute_teacher_difficulty
        rows=[('1/001',0,0,149,-1),('2/001',1,0,149,137)]
        score=np.zeros((2,30),dtype=np.float32);valid=np.ones_like(score);labels=np.array([0,1])
        cand=build_candidate_mask(labels,valid,score,.4)
        a=NS(teacher_score=score,valid_mask=valid,labels=labels,candidate_mask=cand,
            difficulty=compute_teacher_difficulty(score,cand,.4),vids=np.array(['1/001','2/001']),
            clip_start_frames=np.array([0,0]),clip_end_frames=np.array([149,149]),original_toa_frames=np.array([-1,137]))
        args=NS(allow_nonstandard_protocol=False,candidate_threshold=.4)
        preflight_reused_teacher_cache(a,{'formal_complete':True},args,rows)
        for wrong in [rows[:-1],[rows[0],('2/001',1,0,149,138)]]:
            with self.assertRaises(ValueError):preflight_reused_teacher_cache(a,{},args,wrong)

    def test_provenance_uses_runtime_list(self):
        from datasets.semantic_cache import semantic_provenance
        p=self.manifest('training','1/001 1 0 149 137\n')
        w=self.root/'fixture.pt';w.write_bytes(b'fixture')
        kw=dict(stage1_checkpoint=w,drive_checkpoint=w,config=w,dataset=self.root,visual_checkpoint=w)
        before=semantic_provenance(**kw);p.write_text('2/001 0 0 149 -1\n')
        self.assertNotEqual(before['training'],semantic_provenance(**kw)['training'])

    def test_inference_entry_with_only_user_test_list(self):
        from scripts import joint_training as jt
        from utils.checkpoints import sha256
        self.manifest('testing','1/001 1 0 149 137\n1/001 1 5 154 137\n2/001 0 0 149 -1\n')
        paths={}
        for key in ['config','drive_checkpoint','stage1_checkpoint','visual_checkpoint','checkpoint']:
            p=self.root/(key+'.fixture');p.write_bytes(key.encode());paths[key]=str(p)
        cfg=self.cfg();cfg.SAC=NS()
        cfg.ENV.fusion='static';cfg.ENV.len_clip=1;cfg.ENV.step_size=1
        cfg.ENV.env_model=paths['visual_checkpoint']
        policy=torch.nn.Linear(1,1);model=torch.nn.Linear(1,1)
        agent=NS(policy_accident=policy,load_models_from_file=lambda p:None)
        env=NS(observe_model=torch.nn.Identity(),output_shape=[60,80],
               set_model=lambda **kw:None,close=lambda:None)
        helper=NS(load_runtime_config=lambda a,d:cfg,setup_raw_video_loaders=setup_raw_video_loaders,
                  configure_stage1_drive_encoder=lambda a:list(policy.parameters()))
        stage={'policy_accident_state_dict':policy.state_dict()}
        ck=dict(format=jt.FORMAT,epoch=2,model_state_dict=model.state_dict(),
                policy_accident_state_dict=policy.state_dict(),
                provenance={key:sha256(paths[key]) for key in
                    ['config','drive_checkpoint','stage1_checkpoint','visual_checkpoint']})
        argv=['joint_training.py','--mode','infer','--split','test','--device','cpu',
              '--dataset',str(self.root),'--output_dir',str(self.root/'out')]
        for key,value in paths.items():argv.extend(['--'+key,value])
        def fixture_evaluation(*args):
            np.savez(args[-1],warning_prob=np.zeros((len(args[0].dataset),30)))
            return {'AP':1.0}
        with patch('sys.argv',argv),patch.object(jt,'stage1_helpers',return_value=helper),\
             patch('models.frontend.environment.DashCamEnv',return_value=env),\
             patch('models.frontend.sac.sac.SAC',return_value=agent),\
             patch.object(jt,'initialize_model',return_value=model),\
             patch.object(jt.torch,'load',side_effect=[stage,ck]),\
             patch.object(jt,'evaluate',side_effect=fixture_evaluation) as evaluate,\
             contextlib.redirect_stdout(io.StringIO()):jt.main()
        selected=evaluate.call_args.args[0].dataset
        self.assertEqual(selected.indices,[0,2])
        self.assertEqual(json.loads((self.root/'out/metrics.json').read_text()),{'AP':1.0})
        self.assertFalse((self.root/'training').exists())

if __name__=='__main__':unittest.main()

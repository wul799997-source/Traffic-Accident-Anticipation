"""Stage2 cache IO/alignment/sampler/basic-gradient contracts (no videos)."""
import sys,unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,Subset
from utils.observation_cache import finish_cache, ObservationCache, cached_loader, unroll_observations, sha256

class Clips(Dataset):
    def __init__(self,root):
        self.root_path=str(root);self.phase='training';self.data_list=['1/001','1/002','1/003']
        self.clips=[(i*5,i*5+149) for i in range(3)];self.labels=[1,0,1]
        for v in self.data_list:
            p=root/'training/rgb_videos'/(v+'.avi');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fake-test-only')
    def __len__(self):return 3
    def gather_info(self,i):
        return np.array([1,i+1,*self.clips[i],self.labels[i],18 if self.labels[i] else -1,3. if self.labels[i] else -1.],dtype=np.float32)
    def __getitem__(self,i):return torch.zeros(30,3,2,2),torch.empty(0),torch.empty(0),self.gather_info(i)

class ObservationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.ds=Clips(self.root);self.front={'unit_contract':'fixed'}
    def tearDown(self):self.tmp.cleanup()
    def build(self,name='cache',n=3):
        out=self.root/name;out.mkdir()
        obs=np.arange(n*30*128,dtype=np.float32).reshape(n,30,128)/10000
        np.save(out/'observations.npy',obs)
        info=np.stack([self.ds.gather_info(i) for i in range(n)])
        finish_cache(out,self.ds,self.front,info,np.arange(n),0.)
        return out,obs,info
    def rewrite_metadata(self,out,key,value):
        with np.load(out/'metadata.npz') as d:items={k:d[k] for k in d.files}
        items[key]=value;np.savez(out/'metadata.npz',**items)
        m=json.loads((out/'manifest.json').read_text());m['metadata_sha256']=sha256(out/'metadata.npz')
        (out/'manifest.json').write_text(json.dumps(m))
    def test_lookup_by_identity_not_order_and_reject_changed_toa(self):
        out,obs,info=self.build();c=ObservationCache(out,self.ds,self.front)
        torch.testing.assert_close(c.lookup(torch.from_numpy(info[[2,0]])),torch.from_numpy(obs[[2,0]]))
        wrong=info.copy();wrong[0,6]+=.1
        with self.assertRaises(ValueError):c.lookup(wrong)
    def test_reject_wrong_frontend_source_and_corrupt_bytes(self):
        out,_,_=self.build()
        with self.assertRaises(ValueError):ObservationCache(out,self.ds,{'different':True})
        p=self.root/'training/rgb_videos/1/001.avi';p.write_bytes(b'changed input source')
        with self.assertRaises(ValueError):ObservationCache(out,self.ds,self.front)
        out2,_,_=self.build('cache2');p=out2/'observations.npy'
        with p.open('r+b') as f:f.seek(-1,2);f.write(b'x')
        with self.assertRaises(ValueError):ObservationCache(out2,self.ds,self.front)
    def test_reject_wrong_frame_mask_and_label_even_with_new_checksum(self):
        for key in ['raw_frame_indices','valid_mask','info']:
            out,_,info=self.build(key)
            if key=='raw_frame_indices':v=info[:,2:3].astype(np.int64)+np.arange(30)[None,:]*5;v[0,0]+=1
            elif key=='valid_mask':v=np.ones((3,30),np.float32);v[0,0]=0
            else:v=info.copy();v[0,4]=0
            self.rewrite_metadata(out,key,v)
            with self.assertRaises(ValueError):ObservationCache(out,self.ds,self.front)
    def test_partial_cache_never_accepted_as_formal(self):
        out,_,_=self.build(n=1)
        with self.assertRaises(ValueError):ObservationCache(out,self.ds,self.front)
        c=ObservationCache(out,self.ds,self.front,allow_partial=True);self.assertEqual(len(c.info),1)
    def test_loader_preserves_sampler_generator_and_cpu_rng(self):
        out,_,_=self.build();g=torch.Generator().manual_seed(123)
        raw=DataLoader(self.ds,batch_size=2,shuffle=True,generator=g)
        start=g.get_state().clone();rng=torch.get_rng_state().clone()
        cached,_=cached_loader(raw,out,self.front)
        self.assertTrue(torch.equal(start,g.get_state()));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        a=[i[:,1].tolist() for _,_,_,i in raw];g.set_state(start)
        b=[i[:,1].tolist() for _,_,_,i in cached];self.assertEqual(a,b)
        self.assertEqual(next(iter(cached))[0].shape[1:],(30,128))
    def test_cached_unroll_preserves_trainable_encoder_graph(self):
        from models.frontend.sac.agents import AccidentPolicy, FixationPolicy
        from scripts.joint_training import encode_shared_states
        agent=SimpleNamespace(arch_type='rae',policy_accident=AccidentPolicy(128,1,8,dim_latent=8,arch_type='rae'),
            policy_fixation=FixationPolicy(128,2,8,dim_latent=8,arch_type='rae'))
        agent.policy_fixation.requires_grad_(False);agent.policy_fixation.eval()
        h=encode_shared_states(None,agent,torch.randn(2,30,128),None,None,None,require_grad=True)
        self.assertEqual(h.shape,(2,30,8));h.square().mean().backward()
        for name,p in agent.policy_accident.named_parameters():
            if name.startswith(('state_encoder.','linear1.','linear2.','lstm_cell.')):
                self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
        self.assertTrue(all(p.grad is None for p in agent.policy_fixation.parameters()))

    def test_subset_batched_fetch_cannot_bypass_observation_cache(self):
        out,obs,_=self.build()
        raw=DataLoader(Subset(self.ds,[2,0]),batch_size=2,shuffle=False)
        cached,_=cached_loader(raw,out,self.front)
        value,_,_,info=next(iter(cached))
        self.assertEqual(value.shape,(2,30,128))
        torch.testing.assert_close(value,torch.from_numpy(obs[[2,0]]))

if __name__=='__main__':unittest.main(verbosity=2)

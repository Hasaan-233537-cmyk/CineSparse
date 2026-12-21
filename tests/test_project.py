import unittest,os
from pathlib import Path
import numpy as np
import torch
from fastapi.testclient import TestClient
from data_pipeline import Dataset
from models import build
from recommender import engine
from api import app

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=engine();cls.d=cls.e.data;cls.client=TestClient(app)
    def test_dataset_counts(self):
        self.assertEqual((self.d.n_users,self.d.n_items),(6040,3883))
        self.assertEqual(sum(x['all'] for x in self.d.split_counts),1000209)
        self.assertEqual(sum(x['positive'] for x in self.d.split_counts),575281)
        self.assertEqual([x['all'] for x in self.d.split_counts],[797758,99692,102759])
        self.assertEqual([x['positive'] for x in self.d.split_counts],[469250,53006,53025])
        self.assertEqual(self.d.features.shape,(3883,19))
    def test_reproducible_subsets(self):
        d=self.d
        for l in [1,.5,.25,.1]:
            a=d.subset(l,42); b=d.subset(l,42)
            self.assertTrue(np.array_equal(a,b))
            self.assertEqual(np.unique(a[:,0]).size,d.eligible[0])
            self.assertTrue(d.train_seen[a[:,0],a[:,1]].all())
        self.assertFalse(np.array_equal(d.subset(.1,42),d.subset(.1,123)))
    def test_negative_excludes_known(self):
        u=self.d.subset(.1,42)[:,0]; i=self.d.negatives(u,np.random.default_rng(42))
        self.assertFalse(self.d.known[u,i].any())
    def test_split_disjoint(self):
        d=self.d; val=d.targets(1); test=d.targets(2)
        self.assertFalse((d.train_seen & val).any());self.assertFalse((d.train_seen & test).any());self.assertFalse((val & test).any())
    def test_equivalent_vectorized_inference(self):
        for mode in ['mf','neumf','hybrid','no_genre','no_year']:
            m=build(mode,self.d,dict(dim=8,hidden=16,bn=True)).eval()
            us=torch.tensor([1,2]);items=torch.tensor([0,7,100])
            with torch.no_grad():
                a=m.all_scores(us)[:,items]
                b=m(us[:,None].expand(-1,3).flatten(),items[None,:].expand(2,-1).flatten()).reshape(2,3)
            self.assertTrue(torch.allclose(a,b,atol=1e-5),mode)
    def test_checkpoint_recommendation(self):
        for mode in ['popular','mf','neumf','hybrid']:
            result=self.e.recommend(1,mode,100,10); items=[x['movie_id'] for x in result['recommendations']]
            self.assertEqual(len(set(items)),10)
            i=np.searchsorted(self.d.movie_ids,items)
            self.assertFalse(self.d.train_seen[0,i].any())
            scores=[x['score'] for x in result['recommendations']]
            self.assertEqual(scores,sorted(scores,reverse=True))
    def test_api(self):
        self.assertEqual(self.client.get('/health').status_code,200)
        r=self.client.get('/recommend/1?model=hybrid&level=10&k=10')
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(len(r.json()['recommendations']),10)
        self.assertEqual(self.client.get('/recommend/99999').status_code,404)
        self.assertEqual(self.client.get('/recommend/1?k=0').status_code,422)
        self.assertEqual(self.client.get('/recommend/1?level=20').status_code,422)
        self.assertEqual(self.client.get('/recommend/1?model=bad').status_code,422)
    def test_cold_user_fallback(self):
        u=int(self.d.user_ids[np.flatnonzero(self.d.train_count==0)[0]])
        self.assertEqual(self.e.recommend(u)['model'],'popular')

if __name__=='__main__':unittest.main()

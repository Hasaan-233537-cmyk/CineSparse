"""Checkpoint-backed recommender shared by the REST API and Streamlit."""
from pathlib import Path
import os
from functools import lru_cache
from threading import RLock
import numpy as np
import torch
from models import build
from data_pipeline import Dataset

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('CINESPARSE_DATA',ROOT/'data'))
MODES=['popular','mf','neumf','hybrid']
LEVELS=[100,50,25,10]

class Recommender:
    def __init__(self,data_path=DATA,root=ROOT):
        self.data=Dataset(data_path); self.root=Path(root); self.lock=RLock()
        self.user_index={int(v):i for i,v in enumerate(self.data.user_ids)}
    @lru_cache(maxsize=16)
    def get_model(self,mode,level,seed=42):
        if mode=='popular':
            return np.bincount(self.data.subset(level/100,seed)[:,1],minlength=self.data.n_items)
        ck=torch.load(self.root/'checkpoints'/f'{mode}_{level}_s{seed}.pt',map_location='cpu',weights_only=True)
        if ck['hashes']!=self.data.hashes: raise ValueError('Dataset files do not match the checkpoint training data.')
        model=build(mode,self.data,ck['config']); model.load_state_dict(ck['state']); return model.eval()
    @torch.inference_mode()
    def recommend(self,user_id,mode='hybrid',level=100,k=10):
        if user_id not in self.user_index: raise KeyError('Unknown MovieLens user ID')
        if level not in LEVELS or mode not in MODES or not 1<=k<=50: raise ValueError('Invalid model, level or k')
        u=self.user_index[user_id]
        effective='popular' if self.data.train_count[u]==0 else mode
        with self.lock:
            model=self.get_model(effective,level)
            score=model.astype(float).copy() if effective=='popular' else model.all_scores(torch.tensor([u]))[0].numpy().copy()
        # Deployment only knows original training history; no validation/test data used for masking.
        score[self.data.train_seen[u]]=-np.inf
        top=np.argsort(-score,kind='stable')[:k]; out=[]
        for rank,i in enumerate(top,1):
            m=self.data.movies.iloc[i]
            out.append(dict(rank=rank,movie_id=int(m.movie_id),title=m.title,genres=m.genres.split('|'),year=int(self.data.year[i]),score=round(float(score[i]),6)))
        return dict(user_id=user_id,requested_model=mode,model=effective,retained_percent=level,history_positives=int(self.data.train_count[u]),score_type='training_positive_count' if effective=='popular' else 'preference_logit',recommendations=out)

@lru_cache(maxsize=1)
def engine():
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    return Recommender()

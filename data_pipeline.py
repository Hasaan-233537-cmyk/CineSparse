"""MovieLens 1M parsing, chronological split, controlled sparsity and evaluation masks."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib

class Dataset:
    def __init__(self, path):
        path=Path(path)
        self.movies=pd.read_csv(path/'movies.dat',sep='::',engine='python',encoding='latin-1',names=['movie_id','title','genres']).sort_values('movie_id').reset_index(drop=True)
        self.users=pd.read_csv(path/'users.dat',sep='::',engine='python',names=['user_id','gender','age','occupation','zip'],dtype={'zip':str}).sort_values('user_id').reset_index(drop=True)
        r=pd.read_csv(path/'ratings.dat',sep='::',engine='python',names=['user_id','movie_id','rating','timestamp'])
        assert not r.isna().any().any() and not self.movies.isna().any().any() and not self.users.isna().any().any()
        assert not r.duplicated(['user_id','movie_id']).any() and self.movies.movie_id.is_unique and self.users.user_id.is_unique
        self.n_users,self.n_items=len(self.users),len(self.movies)
        self.user_ids=self.users.user_id.to_numpy(); self.movie_ids=self.movies.movie_id.to_numpy()
        r['u']=r.user_id.map({v:i for i,v in enumerate(self.user_ids)}); r['i']=r.movie_id.map({v:i for i,v in enumerate(self.movie_ids)})
        assert r[['u','i']].notna().all().all() and r.rating.between(1,5).all()
        r=r.sort_values(['u','timestamp','movie_id'],kind='stable').reset_index(drop=True)
        group=r.groupby('u',sort=False); n=group.u.transform('size'); pos=group.cumcount()
        r['split']=np.where(pos<np.floor(.8*n),0,np.where(pos<np.floor(.9*n),1,2))
        self.rating_counts=r.rating.value_counts().sort_index().to_dict()
        self.split_counts=[{'all':int((r.split==s).sum()),'positive':int(((r.split==s)&(r.rating>=4)).sum())} for s in range(3)]
        self.known=np.zeros((self.n_users,self.n_items),dtype=bool)
        self.known[r.u.to_numpy(),r.i.to_numpy()]=True
        self.train_seen=np.zeros_like(self.known)
        tr=r[r.split==0]; self.train_seen[tr.u,tr.i]=True
        self.pos=[]
        for s in range(3):
            x=r[(r.split==s)&(r.rating>=4)]
            self.pos.append(x[['u','i']].to_numpy(dtype=np.int64))
        self.train_count=np.bincount(self.pos[0][:,0],minlength=self.n_users)
        self.genres=sorted({g for x in self.movies.genres for g in x.split('|')})
        year=self.movies.title.str.extract(r'\((\d{4})\)\s*$')[0].astype(float)
        self.year=year.fillna(year.median()).to_numpy()
        self.features=np.column_stack([np.array([[g in x.split('|') for g in self.genres] for x in self.movies.genres],dtype=np.float32),(self.year-self.year.min())/max(1,self.year.max()-self.year.min())]).astype(np.float32)
        self.eligible=[int(np.unique(p[:,0]).size) for p in self.pos]
        self.hashes={f:hashlib.sha256((path/f).read_bytes()).hexdigest() for f in ('ratings.dat','movies.dat','users.dat')}
    def subset(self, fraction, seed):
        rng=np.random.default_rng(seed); p=self.pos[0]; bounds=np.r_[0,np.cumsum(self.train_count)]
        selection=[]
        for u,n in enumerate(self.train_count):
            if n:
                k=max(1,int(n*fraction)); selection.append(rng.permutation(np.arange(bounds[u],bounds[u+1]))[:k])
        return p[np.concatenate(selection)]
    def negatives(self, users, rng):
        items=rng.integers(self.n_items,size=len(users))
        bad=self.known[users,items]
        while bad.any():
            items[bad]=rng.integers(self.n_items,size=int(bad.sum())); bad=self.known[users,items]
        return items
    def targets(self, split):
        rel=np.zeros_like(self.known); x=self.pos[split]; rel[x[:,0],x[:,1]]=True
        return rel
    def candidates(self,split,negatives=160,seed=2026):
        """Fixed sampled validation pool: all held-out positive targets + unseen distractors."""
        rng=np.random.default_rng(seed+split); rel=self.targets(split); us=np.flatnonzero(rel.any(axis=1))
        k=negatives+int(rel.sum(1).max())
        items=np.zeros((len(us),k),dtype=np.int64); labels=np.zeros((len(us),k),dtype=bool); valid=np.zeros_like(labels)
        for j,u in enumerate(us):
            targets=np.flatnonzero(rel[u]); unseen=np.flatnonzero(~self.known[u]); neg=rng.choice(unseen,min(negatives,len(unseen)),replace=False)
            allitems=np.r_[targets,neg]; items[j,:len(allitems)]=allitems; labels[j,:len(targets)]=True; valid[j,:len(allitems)]=True
        return us,items,labels,valid

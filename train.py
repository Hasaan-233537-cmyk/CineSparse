"""Train, tune, then evaluate frozen models on the untouched test set."""
import argparse,csv,json,os,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data_pipeline import Dataset
from models import build

BASE=dict(dim=16,hidden=32,dropout=.1,bn=False,lr=.008,optimizer='Adam',batch=8192,decay=1e-6,neg=1,epochs=4)
DISCOUNT=1/np.log2(np.arange(2,12))
SEEDS=[42,123,777]
def append(path,row):
    exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row)); 
        if not exists: w.writeheader()
        w.writerow(row)
def metrics(top,rel,users,counts,nitems):
    hits=rel[np.arange(len(top))[:,None],top] if rel.ndim==2 else rel
    recall=hits.sum(1)/counts
    ideal=(np.arange(10)[None,:]<counts[:,None])@DISCOUNT
    ndcg=(hits@DISCOUNT)/ideal
    return recall,ndcg

@torch.inference_mode()
def val_eval(model,candidates):
    us,items,labels,valid=candidates
    scores=[]; losses=[]
    model.eval()
    for j in range(0,len(us),128):
        ix=items[j:j+128]; uu=np.broadcast_to(us[j:j+128,None],ix.shape).copy()
        x=model(torch.from_numpy(uu.ravel()),torch.from_numpy(ix.ravel())).reshape(ix.shape)
        y=torch.from_numpy(labels[j:j+128]).float()
        v=torch.from_numpy(valid[j:j+128])
        losses.append((nn.functional.binary_cross_entropy_with_logits(x[v],y[v],reduction='sum').item(),int(v.sum())))
        scores.append(x.numpy())
    score=np.concatenate(scores); score[~valid]=-np.inf
    ids=np.argsort(-score,axis=1,kind='stable')[:,:10]; hits=np.take_along_axis(labels,ids,axis=1); n=labels.sum(1)
    recall=hits.sum(1)/n; ndcg=(hits@DISCOUNT)/((np.arange(10)[None,:]<n[:,None])@DISCOUNT)
    return float(recall.mean()),float(ndcg.mean()),sum(a for a,b in losses)/sum(b for a,b in losses)

@torch.inference_mode()
def full_eval(model,data,split,pop=None):
    rel=data.targets(split); us=np.flatnonzero(rel.any(1)); top=[]
    if model is not None: model.eval()
    for j in range(0,len(us),96):
        u=us[j:j+96]
        score=np.broadcast_to(pop,(len(u),data.n_items)).copy().astype(float) if model is None else model.all_scores(torch.from_numpy(u)).numpy()
        score[data.known[u]&~rel[u]]=-np.inf
        # Stable rank ties by movie index, catalogue order is MovieID ascending.
        idx=np.argsort(-score,axis=1,kind='stable')[:,:10]; top.append(idx)
    top=np.concatenate(top); hits=np.take_along_axis(rel[us],top,axis=1); n=rel[us].sum(1)
    rec=hits.sum(1)/n; ndcg=(hits@DISCOUNT)/((np.arange(10)[None,:]<n[:,None])@DISCOUNT)
    short=data.train_count[us]<=np.median(data.train_count[us])
    return dict(recall=float(rec.mean()),ndcg=float(ndcg.mean()),coverage=float(np.unique(top).size/data.n_items),users=len(us),short_users=int(short.sum()),short_recall=float(rec[short].mean()),short_ndcg=float(ndcg[short].mean()),long_users=int((~short).sum()),long_recall=float(rec[~short].mean()),long_ndcg=float(ndcg[~short].mean()))

def fit(data,p,mode,cfg,seed,run,root,val):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng=np.random.default_rng(seed+11); model=build(mode,data,cfg)
    opt=getattr(torch.optim,cfg['optimizer'])(model.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'])
    lossfn=nn.BCEWithLogitsLoss(); best=-1; stale=0; start=time.monotonic()
    config=cfg.copy()
    for epoch in range(1,cfg['epochs']+1):
        model.train(); order=rng.permutation(len(p)); pu,pi=p[order].T
        nu=np.repeat(pu,cfg['neg']); ni=data.negatives(nu,rng)
        u=np.r_[pu,nu]; i=np.r_[pi,ni]; y=np.r_[np.ones(len(p),np.float32),np.zeros(len(nu),np.float32)]
        permutation=rng.permutation(len(y)); u=torch.from_numpy(u[permutation]); i=torch.from_numpy(i[permutation]); y=torch.from_numpy(y[permutation])
        total=0.
        for j in range(0,len(y),cfg['batch']):
            uu,ii,yy=u[j:j+cfg['batch']],i[j:j+cfg['batch']],y[j:j+cfg['batch']]
            if len(yy)==1 and cfg['bn']: continue
            opt.zero_grad(set_to_none=True); loss=lossfn(model(uu,ii),yy); loss.backward(); opt.step(); total+=loss.item()*len(yy)
        r,n,vl=val_eval(model,val)
        append(root/'results/history.csv',dict(run=run,mode=mode,epoch=epoch,train_loss=total/len(y),val_loss=vl,val_recall=r,val_ndcg=n,seconds=round(time.monotonic()-start,2)))
        if n>best+1e-5:
            best=n; stale=0; best_epoch=epoch
            torch.save(dict(mode=mode,config=config,state=model.state_dict(),seed=seed,features=data.genres,hashes=data.hashes,epoch=epoch,val_ndcg=n,val_recall=r),root/'checkpoints'/f'{run}.pt')
        else: stale+=1
        print(f'{run} epoch {epoch} loss={total/len(y):.4f} valNDCG={n:.4f}',flush=True)
        if stale>=2: break
    return dict(run=run,mode=mode,seed=seed,retained=len(p),best_epoch=best_epoch,val_ndcg=best,seconds=round(time.monotonic()-start,2),**cfg)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data',default='data'); parser.add_argument('--threads',type=int,default=4); parser.add_argument('--max-epochs',type=int,default=4); parser.add_argument('--root',default='.'); parser.add_argument('--resume',action='store_true'); a=parser.parse_args()
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    root=Path(a.root); (root/'results').mkdir(exist_ok=True); (root/'checkpoints').mkdir(exist_ok=True)
    if not a.resume:
        for f in ['history.csv','runs.csv','tuning.csv','test_metrics.csv']:
            (root/'results'/f).unlink(missing_ok=True)
    data=Dataset(a.data); val=data.candidates(1); base={**BASE,'epochs':a.max_epochs}
    (root/'results/dataset.json').write_text(json.dumps(dict(users=data.n_users,movies=data.n_items,ratings=sum(x['all'] for x in data.split_counts),rating_counts=data.rating_counts,split=data.split_counts,positive_users=data.eligible,genres=data.genres,year_min=float(data.year.min()),year_max=float(data.year.max()),hashes=data.hashes,median_history=float(np.median(data.train_count)),torch=torch.__version__),indent=2))
    def fit_record(p,mode,cfg,seed,run,file,level,kind):
        if a.resume and file.exists():
            with file.open() as f:
                for row in csv.DictReader(f):
                    if row['run']==run: return float(row['val_ndcg'])
        row=fit(data,p,mode,cfg,seed,run,root,val)
        append(file,dict(kind=kind,level=level,**row)); return row['val_ndcg']
    # validation-only one-variable variations at 10% training; capped iteration experiment.
    variations={'base':{},'lr_low':{'lr':.002},'sgd':{'optimizer':'SGD','lr':.08},'batch_small':{'batch':2048},'dropout_high':{'dropout':.35},'weight_decay':{'decay':.001},'batchnorm':{'bn':True},'wide':{'dim':32,'hidden':64},'neg2':{'neg':2},'short':{'epochs':max(1,a.max_epochs//2)}}
    tuning={}
    p=data.subset(.1,42)
    for name,delta in variations.items():
        cfg={**base,**delta}; score=fit_record(p,'hybrid',cfg,42,f'tune_{name}',root/'results/tuning.csv',.1,'tune')
        tuning[name]=score
    winner=max(tuning,key=tuning.get); cfg={**base,**variations[winner]}
    (root/'results/selected.json').write_text(json.dumps(dict(winner=winner,config=cfg,validation_scores=tuning),indent=2))
    print('SELECTED',winner,cfg,flush=True)
    # Freeze decisions before any test ranking.
    jobs=[]
    for level in [1.,.5,.25,.1]:
        for seed in ([42] if level==1 else SEEDS):
            p=data.subset(level,seed); tag=f'{int(level*100)}_s{seed}'
            for mode in ['mf','neumf','hybrid']:
                run=f'{mode}_{tag}'; fit_record(p,mode,cfg,seed,run,root/'results/runs.csv',level,'main'); jobs.append((run,mode,level,seed))
            jobs.append((f'popular_{tag}','popular',level,seed))
    for seed in SEEDS:
        for mode in ['no_genre','no_year']:
            run=f'{mode}_10_s{seed}'; fit_record(data.subset(.1,seed),mode,cfg,seed,run,root/'results/runs.csv',.1,'ablation'); jobs.append((run,mode,.1,seed))
    for run,mode,level,seed in jobs:
        dest=root/'results/test_metrics.csv'
        if a.resume and dest.exists() and run in {x['run'] for x in csv.DictReader(dest.open())}: continue
        p=data.subset(level,seed); model=None; pop=None
        if mode=='popular': pop=np.bincount(p[:,1],minlength=data.n_items)
        else:
            ck=torch.load(root/'checkpoints'/f'{run}.pt',weights_only=True,map_location='cpu'); model=build(mode,data,ck['config']); model.load_state_dict(ck['state'])
        m=full_eval(model,data,2,pop); append(dest,dict(run=run,mode=mode,level=level,seed=seed,retained=len(p),**m)); print('TEST',run,m['recall'],m['ndcg'],m['coverage'],flush=True)
if __name__=='__main__': main()

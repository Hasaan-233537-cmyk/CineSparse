from pathlib import Path
import pandas as pd
import numpy as np
import torch
from models import build
r=Path(__file__).resolve().parent/'results'
d=pd.read_csv(r/'test_metrics.csv'); run=pd.read_csv(r/'runs.csv'); tune=pd.read_csv(r/'tuning.csv')
assert len(d)==46 and len(run)==36 and len(tune)==10,(len(d),len(run),len(tune))
assert d.run.is_unique and run.run.is_unique and tune.run.is_unique
assert (d.users==5821).all()
assert d[['recall','ndcg','coverage','short_ndcg','long_ndcg']].apply(lambda x:x.between(0,1).all()).all()
for level in [1,.5,.25,.1]:
 for mode in ['popular','mf','neumf','hybrid']:
    x=d[(d.level==level)&(d['mode']==mode)]
    assert set(x.seed)==({42} if level==1 else {42,123,777})
    assert x.retained.nunique()==1
for mode in ['no_genre','no_year']:
 assert set(d[d['mode']==mode].seed)=={42,123,777}
for x in list(run.run)+list(tune.run):
 p=r.parent/'checkpoints'/f'{x}.pt'
 assert p.exists() and p.stat().st_size>1000,x
(r/'experiment_validation.txt').write_text('Verified 46 unique full-catalogue evaluations; 36 comparison/ablation model training records; 10 tuning runs; 46 saved learned checkpoints.\nAll 5,821 eligible test users included in each run.\nAll ranking metrics within [0,1].\nMain conditions contain all specified seeds.\n')
print('Experiment completeness validation passed.')

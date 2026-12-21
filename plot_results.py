"""Build figures only from the recorded experiment CSVs."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results'
P=R/'figures';P.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233e56','text.color':'#233e56','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white'})
names={'popular':'Most popular','mf':'Matrix factorization','neumf':'NeuMF','hybrid':'Hybrid NeuMF','no_genre':'Without genres','no_year':'Without year'}
markers={'popular':'D','mf':'s','neumf':'^','hybrid':'o'}
styles={'popular':':','mf':'-.','neumf':'--','hybrid':'-'}
colors={'popular':'#8394a7','mf':'#dd9538','neumf':'#2182b9','hybrid':'#087e70','no_genre':'#789cb6','no_year':'#ab7dce'}
def save(fig,name):
    fig.savefig(P/name,dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(fig)
def main():
    d=pd.read_csv(R/'test_metrics.csv'); main=d[d['mode'].isin(['popular','mf','neumf','hybrid'])]
    hist=pd.read_csv(R/'history.csv'); tune=pd.read_csv(R/'tuning.csv')
    summary=d.groupby(['level','mode'])[['recall','ndcg','coverage','short_ndcg','long_ndcg']].agg(['mean','std','count']); summary.columns=['_'.join(col) for col in summary.columns]; summary.reset_index().to_csv(R/'summary.csv',index=False)
    f,ax=plt.subplots(1,2,figsize=(9.8,3.2))
    for j,m in enumerate(['neumf','hybrid']):
        sel=hist[hist.run==f'{m}_100_s42']
        ax[j].plot(sel.epoch,sel.train_loss,marker='o',color='#136eae',label='Training BCE')
        ax[j].plot(sel.epoch,sel.val_loss,marker='s',color='#d99040',label='Validation BCE')
        ax[j].set_title(names[m]+' • 100%');ax[j].set_xlabel('Epoch');ax[j].set_ylabel('BCE loss');ax[j].set_xticks(sel.epoch);ax[j].grid(alpha=.2);ax[j].legend(fontsize=8)
    f.tight_layout();save(f,'loss_curves.png')
    f,ax=plt.subplots(1,2,figsize=(9.8,3.2))
    for j,metric in enumerate(['recall','ndcg']):
        for m in ['popular','mf','neumf','hybrid']:
            x=main[main['mode']==m].groupby('level')[metric].agg(['mean','std']).sort_index()
            ax[j].errorbar(x.index*100,x['mean'],yerr=x['std'].fillna(0),label=names[m],color=colors[m],marker=markers[m],linestyle=styles[m],capsize=3)
        ax[j].set_xlabel('Training positives retained (%)');ax[j].set_ylabel('Recall@10' if j==0 else 'NDCG@10');ax[j].set_xticks([10,25,50,100]);ax[j].grid(alpha=.2)
    ax[1].legend(loc='best',fontsize=8);f.tight_layout();save(f,'ranking_comparison.png')
    f,ax=plt.subplots(figsize=(9.5,3.1))
    for m in ['popular','mf','neumf','hybrid']:
        x=main[main['mode']==m].groupby('level').coverage.agg(['mean','std']).sort_index()
        ax.errorbar(x.index*100,x['mean']*100,yerr=x['std'].fillna(0)*100,label=names[m],color=colors[m],marker=markers[m],linestyle=styles[m],capsize=3)
    ax.set_ylabel('Catalogue coverage (%)');ax.set_xlabel('Training positives retained (%)');ax.set_xticks([10,25,50,100]);ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.2);f.tight_layout();save(f,'coverage.png')
    a=d[(d.level==.1)&d['mode'].isin(['neumf','hybrid','no_genre','no_year'])]; order=['neumf','hybrid','no_genre','no_year']; x=a.groupby('mode').ndcg.agg(['mean','std']).reindex(order)
    f,ax=plt.subplots(figsize=(8,3));bars=ax.bar([names[m] for m in order],x['mean'],yerr=x['std'],capsize=4,color=[colors[m] for m in order]);ax.bar_label(bars,fmt='%.4f',padding=5,fontsize=9);ax.set_ylabel('NDCG@10');ax.set_ylim(0,max(x['mean']+x['std'])*1.22);ax.grid(axis='y',alpha=.2);f.tight_layout();save(f,'ablation.png')
    f,ax=plt.subplots(figsize=(8,3.5)); x=tune.sort_values('val_ndcg')
    ax.barh(x.run.str.replace('tune_','',regex=False),x.val_ndcg,color=['#087e70' if a==x.val_ndcg.max() else '#718da4' for a in x.val_ndcg]);ax.set_xlabel('Sampled validation NDCG@10');ax.grid(axis='x',alpha=.2);f.tight_layout();save(f,'tuning.png')
if __name__=='__main__':main()

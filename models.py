import torch
from torch import nn

class MF(nn.Module):
    def __init__(self, nu,ni,dim=16,**kwargs):
        super().__init__(); self.u=nn.Embedding(nu,dim); self.i=nn.Embedding(ni,dim)
        self.ub=nn.Embedding(nu,1); self.ib=nn.Embedding(ni,1)
        for emb in (self.u,self.i): nn.init.normal_(emb.weight,std=.08)
        for emb in (self.ub,self.ib): nn.init.zeros_(emb.weight)
    def forward(self,u,i):
        return (self.u(u)*self.i(i)).sum(-1)+self.ub(u).squeeze(-1)+self.ib(i).squeeze(-1)
    def all_scores(self,u):
        return self.u(u)@self.i.weight.T+self.ub(u)+self.ib.weight.T

class NeuMF(nn.Module):
    def __init__(self,nu,ni,features,dim=16,hidden=32,dropout=.1,bn=False,mode='neumf',**kwargs):
        super().__init__()
        self.mode=mode; self.dim=dim
        self.gu=nn.Embedding(nu,dim); self.gi=nn.Embedding(ni,dim)
        self.mu=nn.Embedding(nu,dim); self.mi=nn.Embedding(ni,dim)
        for emb in (self.gu,self.gi,self.mu,self.mi): nn.init.normal_(emb.weight,std=.08)
        self.fc1=nn.Linear(2*dim,hidden); self.bn=nn.BatchNorm1d(hidden) if bn else nn.Identity()
        self.fc2=nn.Linear(hidden,hidden//2); self.dropout=nn.Dropout(dropout)
        self.register_buffer('features',torch.as_tensor(features,dtype=torch.float32),persistent=False)
        if mode!='neumf':
            count={'hybrid':features.shape[1],'no_genre':1,'no_year':features.shape[1]-1}[mode]
            self.meta=nn.Sequential(nn.Linear(count,8),nn.ReLU())
        self.out=nn.Linear(dim+hidden//2+(8 if mode!='neumf' else 0),1)
    def metadata(self):
        x=self.features
        if self.mode=='no_genre': x=x[:,-1:]
        if self.mode=='no_year': x=x[:,:-1]
        return self.meta(x)
    def forward(self,u,i):
        g=self.gu(u)*self.gi(i)
        h=self.dropout(torch.relu(self.bn(self.fc1(torch.cat([self.mu(u),self.mi(i)],dim=-1)))))
        h=self.dropout(torch.relu(self.fc2(h)))
        xs=[g,h]
        if self.mode!='neumf':
            x=self.features[i]
            if self.mode=='no_genre': x=x[:,-1:]
            if self.mode=='no_year': x=x[:,:-1]
            xs.append(self.meta(x))
        return self.out(torch.cat(xs,dim=-1)).squeeze(-1)
    def all_scores(self,u):
        # Algebraically equivalent to forward() in eval mode; avoid repeated concatenation.
        d=self.dim; w=self.out.weight[0]; h=self.fc1.weight
        g=(self.gu(u)*w[:d])@self.gi.weight.T
        x=self.mu(u)@h[:,:d].T
        y=self.mi.weight@h[:,d:].T+self.fc1.bias
        z=x[:,None,:]+y[None,:,:]
        z=torch.relu(self.bn(z.flatten(0,1))).view(len(u),len(y),-1)
        z=torch.relu(self.fc2(z))@w[d:d+self.fc2.out_features]
        result=g+z+self.out.bias
        if self.mode!='neumf': result=result+(self.metadata()@w[-8:])[None,:]
        return result

def build(mode,data,config):
    if mode=='mf': return MF(data.n_users,data.n_items,**config)
    return NeuMF(data.n_users,data.n_items,data.features,mode=mode,**config)

"""New reference implementation based on the manuscript, NOT original source."""
import torch
from torch import nn
from torch.nn import functional as F

class GraphAttention(nn.Module):
    def __init__(self,d,heads):
        super().__init__(); assert d%heads==0
        self.h=heads;self.k=d//heads
        self.proj=nn.Linear(d,d,bias=False);self.src=nn.Parameter(torch.empty(heads,self.k));self.dst=nn.Parameter(torch.empty(heads,self.k));self.edge=nn.Embedding(6,heads);self.out=nn.Linear(d,d);self.norm=nn.LayerNorm(d)
        nn.init.xavier_uniform_(self.src);nn.init.xavier_uniform_(self.dst)
    def forward(self,x,bonds,mask):
        b,n,d=x.shape;v=self.proj(x).view(b,n,self.h,self.k)
        a=(v*self.src).sum(-1);c=(v*self.dst).sum(-1)
        scores=F.leaky_relu(a[:,:,None,:]+c[:,None,:,:]+self.edge(bonds),0.2)
        adj=(bonds>0)&mask[:,None,:]&mask[:,:,None]
        # Padded queries attend to themselves only to avoid all-masked softmax.
        adj=adj|(~mask[:,:,None]&torch.eye(n,device=x.device,dtype=torch.bool)[None])
        scores=scores.masked_fill(~adj[:,:,:,None],torch.finfo(scores.dtype).min)
        y=torch.einsum('bijh,bjhk->bihk',scores.softmax(2),v).reshape(b,n,d)
        return self.norm(x+self.out(y))*mask[:,:,None]

class DualGTVAE(nn.Module):
    def __init__(self,vocab_size,atom_dim=23,hidden=512,ff=1024,layers=8,seq_heads=8,dec_heads=16,gat_heads=1,fusion=256,fusion_heads=4,latent=128,condition=256,max_len=160,dropout=.1):
        super().__init__();self.latent=latent;self.condition=condition;self.max_len=max_len
        self.embed=nn.Embedding(vocab_size,hidden,padding_idx=0);self.pos=nn.Embedding(max_len,hidden)
        self.seq=nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden,seq_heads,ff,dropout,batch_first=True),layers,enable_nested_tensor=False)
        self.atom=nn.Linear(atom_dim,hidden);self.gat=nn.ModuleList(GraphAttention(hidden,gat_heads) for _ in range(layers))
        self.dense=nn.Linear(hidden*(layers+1),hidden);self.gq=nn.Linear(hidden,fusion);self.sk=nn.Linear(hidden,fusion)
        self.cross=nn.MultiheadAttention(fusion,fusion_heads,dropout=dropout,batch_first=True);self.fnorm=nn.LayerNorm(fusion)
        self.mu=nn.Linear(fusion,latent);self.logvar=nn.Linear(fusion,latent)
        self.memory=nn.Linear(latent+condition,hidden)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(hidden,dec_heads,ff,dropout,batch_first=True),layers);self.head=nn.Linear(hidden,vocab_size)
    def embedding(self,t):
        return self.embed(t)+self.pos(torch.arange(t.size(1),device=t.device))[None]
    def encode(self,t,atoms,bonds,mask):
        s=self.seq(self.embedding(t),src_key_padding_mask=t.eq(0));g=self.atom(atoms)*mask[:,:,None];history=[g]
        for layer in self.gat:g=layer(g,bonds,mask);history.append(g)
        q=self.gq(self.dense(torch.cat(history,-1)));k=self.sk(s)
        v,_=self.cross(q,k,k,key_padding_mask=t.eq(0),need_weights=False)
        h=(self.fnorm(q+v)*mask[:,:,None]).sum(1)
        return self.mu(h),self.logvar(h).clamp(-12,12)
    def decode(self,t,z,c):
        causal=torch.ones(t.size(1),t.size(1),device=t.device,dtype=torch.bool).triu(1)
        memory=self.memory(torch.cat([z,c],-1)).unsqueeze(1)
        return self.head(self.dec(self.embedding(t),memory,tgt_mask=causal,tgt_key_padding_mask=t.eq(0)))
    def forward(self,t,atoms,bonds,mask,c):
        mu,lv=self.encode(t,atoms,bonds,mask);z=mu+torch.randn_like(mu)*torch.exp(.5*lv)
        return self.decode(t[:,:-1],z,c),mu,lv

def loss_fn(logits,t,mu,lv,beta):
    recon=F.cross_entropy(logits.reshape(-1,logits.size(-1)),t[:,1:].reshape(-1),ignore_index=0)
    kl=(-.5*(1+lv-mu.square()-lv.exp()).sum(-1)).mean()
    return recon+beta*kl,recon,kl

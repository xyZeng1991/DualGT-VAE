"""Train NEW reference implementation; does not reproduce historical checkpoints."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from molecules import smiles_rows,vocab_from,encode,collate,ATOM_DIM
from model import DualGTVAE,loss_fn

class Molecules(Dataset):
    def __init__(self,rows,vocab,max_len):self.rows=rows;self.vocab=vocab;self.max_len=max_len
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return encode(self.rows[i],self.vocab,self.max_len)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--init',type=Path);p.add_argument('--condition',type=Path);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--limit',type=int);a=p.parse_args()
    cfg=json.loads(a.config.read_text());seed=cfg['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    rows=list(smiles_rows(a.train));rows=rows[:a.limit] if a.limit else rows
    if not rows:raise ValueError('Empty training input')
    params=cfg['model'];init=torch.load(a.init,map_location='cpu',weights_only=True) if a.init else None
    vocab=init['vocab'] if init else vocab_from(rows)
    if init and init['model_config']!=params:raise ValueError('Model configuration differs from initial checkpoint')
    net=DualGTVAE(len(vocab),atom_dim=ATOM_DIM,**params).to(a.device)
    if init:net.load_state_dict(init['state'])
    c=np.load(a.condition,allow_pickle=False) if a.condition else np.zeros(params['condition'],dtype=np.float32)
    if c.shape!=(params['condition'],) or not np.isfinite(c).all():raise ValueError('Condition must be a finite vector of configured dimension')
    if cfg['stage']=='finetune' and (a.condition is None or a.init is None):raise ValueError('Fine-tuning requires a real pocket condition vector and a pretrained checkpoint')
    condition=torch.tensor(c,dtype=torch.float32,device=a.device)
    dl=DataLoader(Molecules(rows,vocab,params['max_len']),batch_size=cfg['batch_size'],shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);a.out.mkdir(parents=True,exist_ok=True)
    log=[]
    for epoch in range(cfg['epochs']):
        net.train();total=0.;count=0;processed=0
        for i,batch in enumerate(dl):
            if batch is None:continue
            t,x,e,m=[v.to(a.device) for v in batch];progress=(epoch+i/max(1,len(dl)))/max(1,cfg['epochs']);frac=progress if cfg['schedule']=='monotonic' else (progress*cfg['cycles'])%1
            beta=cfg['beta_min']+(cfg['beta_max']-cfg['beta_min'])*min(1,frac)
            pred,mu,lv=net(t,x,e,m,condition.expand(t.size(0),-1));loss,rec,kl=loss_fn(pred,t,mu,lv,beta)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();total+=float(loss.detach());count+=1;processed+=t.size(0)
        if not count:raise ValueError('No encodable molecules')
        entry={'epoch':epoch+1,'loss_mean_batches':total/count,'processed':processed,'input_rows':len(rows)};log.append(entry);print(entry,flush=True)
        torch.save({'state':net.state_dict(),'vocab':vocab,'model_config':params,'condition':condition.cpu(),'training_config':cfg,'status':'new reference training, not historical experiment'},a.out/'checkpoint.pt')
        (a.out/'training_log.json').write_text(json.dumps(log,indent=2)+'\n')
if __name__=='__main__':main()

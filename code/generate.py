"""Sample a newly trained checkpoint; preserve invalid/unfinished samples for evaluation."""
import argparse,csv
from pathlib import Path
import torch
from model import DualGTVAE
from molecules import ATOM_DIM

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=30000);p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=42);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=p.parse_args()
    if min(a.n,a.batch)<=0 or a.temperature<=0:raise ValueError('Positive n, batch and temperature required')
    torch.manual_seed(a.seed);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);v=ck['vocab'];net=DualGTVAE(len(v),atom_dim=ATOM_DIM,**ck['model_config']).to(a.device);net.load_state_dict(ck['state']);net.eval();c=ck['condition'].to(a.device)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['sample_id','SMILES','terminated'])
        for start in range(0,a.n,a.batch):
            b=min(a.batch,a.n-start);z=torch.randn(b,net.latent,device=a.device);t=torch.ones(b,1,dtype=torch.long,device=a.device);done=torch.zeros(b,dtype=torch.bool,device=a.device)
            for _ in range(net.max_len-1):
                logits=net.decode(t,z,c.expand(b,-1))[:,-1,:]/a.temperature;logits[:,[0,1,3]]=float('-inf');nxt=torch.multinomial(logits.softmax(-1),1).squeeze(1);nxt=torch.where(done,0,nxt);done|=nxt.eq(2);t=torch.cat([t,nxt[:,None]],1)
                if done.all():break
            for i,(row,end) in enumerate(zip(t.cpu().tolist(),done.cpu().tolist())):w.writerow([start+i,''.join(v[j] for j in row if j>=4),int(end)])
if __name__=='__main__':main()

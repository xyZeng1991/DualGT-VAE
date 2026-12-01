"""Character tokenization and RDKit graph construction (new implementation choices)."""
import csv,gzip
from rdkit import Chem
import torch
SPECIAL=['<pad>','<bos>','<eos>','<unk>']
ELEMENTS=['C','N','O','F','S','Cl','Br','H','other']
HYB=['SP','SP2','SP3','SP3D','SP3D2','other']
ATOM_DIM=23

def smiles_rows(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); col=next((c for c in reader.fieldnames or [] if c.lower()=='smiles'),None)
        if col is None:raise ValueError('CSV needs SMILES column')
        for r in reader:
            if r[col] and r[col].strip():yield r[col].strip()

def vocab_from(smiles):return SPECIAL+sorted(set(''.join(smiles)))
def atom_features(a):
    elem=a.GetSymbol();hyb=str(a.GetHybridization());deg=a.GetDegree()
    return [float(elem==e if e!='other' else elem not in ELEMENTS[:-1]) for e in ELEMENTS]+[float(deg==i) for i in range(5)]+[float(deg>=5),float(a.GetFormalCharge()),float(a.GetIsAromatic())]+[float(hyb==h if h!='other' else hyb not in HYB[:-1]) for h in HYB]

def encode(s,vocab,max_len):
    if len(s)+2>max_len:return None
    m=Chem.MolFromSmiles(s)
    if m is None or not m.GetNumAtoms():return None
    index={s:i for i,s in enumerate(vocab)};tokens=[1]+[index.get(c,3) for c in s]+[2]
    if 3 in tokens:return None
    x=torch.tensor([atom_features(a) for a in m.GetAtoms()],dtype=torch.float32);n=x.size(0);assert x.size(1)==ATOM_DIM
    bonds=torch.zeros(n,n,dtype=torch.long);bonds.fill_diagonal_(5)
    kinds={Chem.BondType.SINGLE:1,Chem.BondType.DOUBLE:2,Chem.BondType.TRIPLE:3,Chem.BondType.AROMATIC:4}
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx();bonds[i,j]=bonds[j,i]=kinds.get(b.GetBondType(),1)
    return torch.tensor(tokens),x,bonds

def collate(rows):
    rows=[r for r in rows if r is not None]
    if not rows:return None
    b=len(rows);l=max(r[0].numel() for r in rows);n=max(r[1].size(0) for r in rows)
    t=torch.zeros(b,l,dtype=torch.long);x=torch.zeros(b,n,ATOM_DIM);e=torch.zeros(b,n,n,dtype=torch.long);mask=torch.zeros(b,n,dtype=torch.bool)
    for i,(tok,a,bond) in enumerate(rows):
        k=a.size(0);t[i,:tok.numel()]=tok;x[i,:k]=a;e[i,:k,:k]=bond;mask[i,:k]=True
    return t,x,e,mask

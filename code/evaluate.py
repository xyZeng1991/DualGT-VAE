"""New basic validity, uniqueness, novelty and scaffold-frequency evaluation.
Not the historical MOSES evaluator; use official MOSES for exact benchmark protocol.
"""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from molecules import smiles_rows

def canonical(s):
    m=Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m,isomericSmiles=True) if m is not None and m.GetNumAtoms() else None

def scaffolds(smiles):
    return Counter(sc for s in smiles if (sc:=MurckoScaffold.MurckoScaffoldSmiles(smiles=s)))

def cosine(a,b):
    den=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return sum(v*b.get(k,0) for k,v in a.items())/den if den else None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--generated',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--test-scaffolds',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.generated.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if not rows:raise ValueError('No generated rows')
    valid=[s for row in rows if (s:=canonical(row['SMILES'])) is not None];first=valid[:10000];unique=set(valid)
    train={s for x in smiles_rows(a.train) if (s:=canonical(x)) is not None}
    result={'status':'new reference metrics, not historical MOSES evaluation','total':len(rows),'valid_count':len(valid),'validity':len(valid)/len(rows),'unique_at_10k':len(set(first))/len(first) if first else None,'novelty_unique':len(unique-train)/len(unique) if unique else None,'novelty_valid_rows':sum(s not in train for s in valid)/len(valid) if valid else None}
    if a.test_scaffolds:result['scaffold_cosine']=cosine(scaffolds(valid),scaffolds(s for x in smiles_rows(a.test_scaffolds) if (s:=canonical(x)) is not None))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()

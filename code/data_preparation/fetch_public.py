"""Fetch public reference inputs; never substitutes for historical experimental files."""
import argparse, csv, gzip, hashlib, json, os, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = 'https://media.githubusercontent.com/media/molecularsets/moses/master/moses/dataset/data/'
FILES = {
 'moses/train.csv.gz': (BASE+'train.csv.gz', '786f0313aa6b9ba5514df685f885742a70ea8d86f1a4fa48115f7f80a634265c'),
 'moses/test.csv.gz': (BASE+'test.csv.gz', 'f896fbf3764f88d94670b9959e5872c600c12152a18233823e820761b7a791b2'),
 'moses/test_scaffolds.csv.gz': (BASE+'test_scaffolds.csv.gz', 'adffb2192c1bfe31ab0e13154d4af19a37dc18bdbf3cd7b4491e04405128adde'),
 'structures/7VSI.cif': ('https://files.rcsb.org/download/7VSI.cif', None),
 'structures/7WMV.cif': ('https://files.rcsb.org/download/7WMV.cif', None),
}
def fetch(rel, url, expected, root):
    p=root/rel; p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.part')
    h=hashlib.sha256()
    try:
        with urllib.request.urlopen(url,timeout=120) as src, tmp.open('wb') as out:
            while chunk:=src.read(1024*1024): h.update(chunk);out.write(chunk)
        digest=h.hexdigest()
        if expected and digest!=expected: raise ValueError(f'Hash mismatch: {rel}: {digest}')
        if rel.endswith('.gz'):
            with gzip.open(tmp,'rt',encoding='utf-8',newline='') as f:
                reader=csv.DictReader(f); names=reader.fieldnames or []
                if not any(s.lower()=='smiles' for s in names): raise ValueError(f'Unexpected columns: {names}')
                count=sum(1 for _ in reader)
        else:
            if not tmp.read_text(encoding='utf-8').lstrip().startswith('data_'): raise ValueError('Not an mmCIF file')
            count=None
        os.replace(tmp,p)
        return {'path':rel,'url':url,'sha256':digest,'expected_sha256':expected,'rows':count,'bytes':p.stat().st_size}
    finally:
        tmp.unlink(missing_ok=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=['all','moses','structures'],default='all');p.add_argument('--out',type=Path,default=ROOT/'data/public');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True); manifest=a.out/'download_manifest.json'; results=json.loads(manifest.read_text()) if manifest.exists() else {}
    failures=[]
    for rel,(url,sha) in FILES.items():
        if a.group!='all' and not rel.startswith(a.group+'/'): continue
        try: results[rel]=fetch(rel,url,sha,a.out); print(json.dumps(results[rel]))
        except Exception as e: failures.append(rel);print(f'FAILED {rel}: {e}')
        manifest.write_text(json.dumps(results,indent=2)+'\n')
    if failures: raise SystemExit('Failed: '+', '.join(failures))
if __name__=='__main__':main()

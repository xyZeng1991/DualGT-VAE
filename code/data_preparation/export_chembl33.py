"""Export target activity rows from a local ChEMBL 33 SQLite database.
Raw export, not the historical curated dataset. No current API substitution.
"""
import argparse,csv,sqlite3
from pathlib import Path
QUERY='''SELECT a.activity_id, td.chembl_id AS target_chembl_id, cs.accession,
    md.chembl_id AS molecule_chembl_id, st.canonical_smiles, ass.chembl_id AS assay_chembl_id,
    ass.assay_type, a.standard_type, a.standard_relation, a.standard_value, a.standard_units,
    a.pchembl_value, a.data_validity_comment, a.potential_duplicate
FROM activities a JOIN assays ass ON a.assay_id=ass.assay_id
JOIN target_dictionary td ON ass.tid=td.tid
JOIN target_components tc ON td.tid=tc.tid
JOIN component_sequences cs ON tc.component_id=cs.component_id
JOIN molecule_dictionary md ON a.molregno=md.molregno
JOIN compound_structures st ON a.molregno=st.molregno
WHERE cs.accession=? AND td.organism='Homo sapiens'
AND td.target_type='SINGLE PROTEIN'
ORDER BY a.activity_id'''
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--db',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not a.db.is_file(): raise SystemExit('Supply the extracted ChEMBL 33 SQLite file')
    a.out.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro',uri=True) as db:
        version=db.execute('SELECT * FROM version').fetchall();print('Database version:',version)
        if not any('chembl_33' in str(v).lower() for v in version):raise SystemExit('Expected ChEMBL 33; verify version table')
        for name,acc in [('sglt2','P31639'),('sglt1','P13866')]:
            cur=db.execute(QUERY,(acc,)); path=a.out/f'{name}_activity_raw.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow([d[0] for d in cur.description]);n=0
                for row in cur:w.writerow(row);n+=1
            print(path,n)
if __name__=='__main__':main()

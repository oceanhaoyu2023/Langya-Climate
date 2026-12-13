"""Read-only inventory audit for Langya-Climate's frozen retrieval index.

The expected ntotal (19002) is from the manuscript. If a FAISS binary is
provided, validate the size against the actual index. Otherwise the inventory
is conditional on the reported size and idx+1 mapping. No DB/index is modified.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=Path(__file__).parent / 'train/rag_faiss_autoencoder/input_target.db')
    p.add_argument('--ntotal', type=int, default=19002)
    p.add_argument('--faiss', type=Path, help='Optional actual faiss_index.bin for direct size validation')
    a = p.parse_args()
    n = a.ntotal
    if a.faiss:
        import faiss
        idx = faiss.read_index(str(a.faiss))
        if idx.ntotal != n:
            raise ValueError(f'Actual FAISS ntotal={idx.ntotal}, expected {n}')
    with sqlite3.connect(a.db.resolve().as_uri()+'?mode=ro', uri=True) as c:
        all_rows = c.execute('SELECT id, target_path FROM targets ORDER BY id').fetchall()
    rows = [(i,s) for i,s in all_rows if 1 <= i <= n]
    if [i for i,_ in rows] != list(range(1,n+1)):
        raise ValueError('Missing/noncontiguous SQLite IDs in indexed range')
    models, experiments, families = Counter(), Counter(), Counter()
    members, model_exps = defaultdict(set), defaultdict(set)
    for _, path in rows:
        model, tail = path.split('PLACEHOLDER')
        _, exp, member = tail.split('_')
        models[model] += 1; experiments[exp] += 1
        members[model].add(member); model_exps[model].add(exp)
        if exp in {'historical','esm-hist','hist-nat','hist-GHG','hist-aer','hist-bgc'}: fam = 'historical'
        elif 'ssp' in exp: fam = 'SSP'
        elif exp in {'piControl','esm-piControl'}: fam = 'pre-industrial control'
        elif exp in {'1pctCO2','1pctCO2-bgc','1pctCO2-rad','abrupt-4xCO2'}: fam = 'idealized CO2'
        elif exp == 'omip2-spunup': fam = 'OMIP2-spunup'
        elif exp in {'lgm','lig127k'}: fam = 'paleoclimate'
        else: raise ValueError(f'Unknown experiment {exp}')
        families[fam] += 1
    def report(counts):
        return {k:{'positions':v,'share_percent':round(100*v/n, 2)} for k,v in sorted(counts.items())}
    result = {'index_size':n,'actual_faiss_size_verified':bool(a.faiss),
              'mapping':'SQLite id = FAISS idx + 1',
              'distinct_indexed_target_paths':len(set(s for _,s in rows)),
              'metadata_rows':len(all_rows),'distinct_metadata_target_paths':len(set(s for _,s in all_rows)),
              'unindexed_metadata_rows':len(all_rows)-n,'models':report(models),
              'experiments':report(experiments),'families':report(families),
              'model_member_counts':{k:len(v) for k,v in sorted(members.items())},
              'model_experiment_counts':{k:len(v) for k,v in sorted(model_exps.items())},
              'note':'The count denominator includes repeated startup mappings. SST/T300 climatologies and model-year ranges cannot be recomputed from the path metadata alone.'}
    print(json.dumps(result,indent=2))

if __name__ == '__main__':main()

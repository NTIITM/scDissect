"""More models on the paper's 17 datasets (after reproduce/fourth_model/prepare.py has mirrored the datasets and linked
the paper's results into WORK): add the encodings of further models (same gene panel, same 1022-gene cap as the paper's
models), report how many of the kept genes each model's input contains, and write two configurations:
  more.yaml       all analyses for the new models (the tGPT scope: no divergence, hybrid models of the comp group)
  compare.yaml    Section 3.6 across the paper's three models, tGPT and the new models (pairwise tables include
                  every earlier pair; move <split>/compare of the four-model run aside first, it is overwritten)

usage: python reproduce/more_models/prepare.py WORK --models nicheformer uce [--gpus 2,3,5]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import scdissect as sd                                                     # noqa: E402
from scdissect import adapters as A                                        # noqa: E402

ORIGINAL = ('MS_donor', 'hBone', 'hPancreas_study')
EXT = ('tsLung', 'tsLung_r', 'tsBoneMarrow', 'tsBoneMarrow_r', 'tsMuscle', 'tsMuscle_r', 'tsBladder', 'tsBladder_r',
       'scaAB', 'scaCEL', 'scaDropseq', 'scaInDrops', 'scaSS2', 'cd4Batch')
PAPER = ('geneformer', 'scgpt', 'scfoundation', 'tgpt')     # tgpt: the fourth model (reproduce/fourth_model)


def coverage(ds, name, cells=2000):
    """fraction of a cell's kept panel genes (expressed, known to the model, top 1022) present in the model's input"""
    ad = A.get(name)
    arr = ds.arrays(ad)
    tok = ds.panel_tokens(ad)
    x = ds.panel_expression().tocsr()
    rows = np.random.default_rng(0).choice(x.shape[0], min(cells, x.shape[0]), replace=False)
    ngenes = int(ds.manifest.get('max_positions', 1024))-2
    import torch
    out = []
    for c in rows:
        cols = x.indices[x.indptr[c]:x.indptr[c+1]]
        vals = x.data[x.indptr[c]:x.indptr[c+1]]
        keep = tok[cols] >= 0
        cols, vals = cols[keep], vals[keep]
        if len(cols) > ngenes:
            cols = cols[np.lexsort((cols, -vals))[:ngenes]]
        ids = np.asarray(arr[f'{ad.prefix}_ids'][c, :int(arr['length'][c])]).astype(np.int64)
        t = torch.as_tensor(ids)[None]
        g = ad.gene_mask(t, torch.zeros_like(t, dtype=torch.bool))[0].numpy()
        out.append(len(np.intersect1d(ids[g], tok[cols]))/max(len(cols), 1))
    return float(np.mean(out)), float(np.quantile(out, 0.1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--gpus', default='1')
    a = ap.parse_args()
    work = Path(a.work)
    entries, cov = [], {}
    for d in ORIGINAL+EXT:
        ds = sd.Dataset(work/'data'/d)
        for m in a.models:
            if ds.panel_tokens(m) is None:
                ds.add_model(m)
                ds = sd.Dataset(work/'data'/d)
            cov[f'{d}/{m}'] = coverage(ds, m)
            print(d, m, 'kept genes in the input: mean %.3f, 10%% quantile %.3f' % cov[f'{d}/{m}'], flush=True)
        splits = ['test', 'test_iid'] if d in EXT else ['test']
        entries.append(f"  - {{name: {d}, data: {work/'data'/d}, splits: [{', '.join(splits)}]}}")
    (work/'more_models_coverage.json').write_text(json.dumps(cov, indent=1))
    gpus = '['+a.gpus+']'
    common = f"out: {work/'results'}\ndatasets:\n"+'\n'.join(entries)+f"\nseeds: [42, 43, 44]\ncompute: {{gpus: {gpus}}}\n"
    (work/'more.yaml').write_text(common+f"models: [{', '.join(a.models)}]\n"
                                  "analyses: [measure, exchange, hybrid, ablate, groups, revert, trace, redirect]\n"
                                  "options: {layers: true, hybrid_groups: [comp]}\n")
    (work/'compare.yaml').write_text(common+f"models: [{', '.join(PAPER+tuple(a.models))}]\nanalyses: [compare]\n")
    print('wrote', work/'more.yaml', work/'compare.yaml')


if __name__ == '__main__':
    main()

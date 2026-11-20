"""Result directory layout (one per dataset) and loading.

<out>/<dataset>/
  runs/<model>/seed<k>/                     fine-tuned checkpoints (best_model.pt, result.json, logits)
  reference/<model>/<state>.npz|json        training-cell reference (reference.fit)
  <split>/inputs.npz|json                   input-only classifiers (inputs.fit)
  <split>/<model>/<state>/<kind>.npz|json   kind = convergence, divergence, attention, groups, revert, trace, redirect,
                                            exchange, hybrid_comp, hybrid_split, hybrid_depth
  <split>/compare/*.csv                     cross-model tables (compare)
  <split>/summary/*.csv                     per-section summary tables (summarize)
state = 'pretrained' or 'seed<k>'.  Every .json carries the summary of the analysis; every .npz its per-cell arrays."""
import os
from pathlib import Path

import numpy as np

from ._utils import read_json, save_npz, versions, write_json

KINDS = ('convergence', 'divergence', 'attention', 'groups', 'revert', 'trace', 'redirect', 'exchange',
         'hybrid_comp', 'hybrid_split', 'hybrid_depth')


class Results:
    def __init__(self, root):
        self.root = Path(root)

    def run_dir(self, model, seed):
        return self.root/'runs'/model/f'seed{seed}'

    def path(self, kind, model=None, state=None, split='test', suffix='.npz'):
        if kind == 'reference':
            return self.root/'reference'/model/f'{state}{suffix}'
        if kind == 'inputs':
            return self.root/split/f'inputs{suffix}'
        return self.root/split/model/state/f'{kind}{suffix}'

    def done(self, kind, model=None, state=None, split='test'):
        return self.path(kind, model, state, split, '.json').exists()

    def save(self, kind, arrays=None, summary=None, model=None, state=None, split='test'):
        if arrays is not None:
            save_npz(self.path(kind, model, state, split, '.npz'), **arrays)
        summary = dict(summary or {}, kind=kind, versions=versions())
        write_json(self.path(kind, model, state, split, '.json'), summary)       # written last: marks completion

    def arrays(self, kind, model=None, state=None, split='test'):
        p = self.path(kind, model, state, split, '.npz')
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def summary(self, kind, model=None, state=None, split='test'):
        p = self.path(kind, model, state, split, '.json')
        return read_json(p) if p.exists() else None

    def splits(self):
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name not in ('runs', 'reference'))

    def models(self, split='test'):
        d = self.root/split
        return sorted(p.name for p in d.iterdir() if p.is_dir() and p.name not in ('compare', 'summary')) if d.exists() else []

    def states(self, model, split='test'):
        d = self.root/split/model
        return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


# --------------------------------------------------------------------------------------------- paper result store
def import_legacy(store, dataset, out, ext=None, splits=None, models=('geneformer', 'scgpt', 'scfoundation'),
                  seeds=(42, 43, 44), copy=False):
    """Link the result files of the paper's analysis store (unified_20261109 layout) into the scdissect layout, so that
    summaries, comparisons and figures can be computed from them.  ext: True for the 14 extended datasets (store/ext/...,
    split tags <dataset>__<split>); splits default ('test', 'test_iid') for extended and ('test',) for original datasets.
    Returns the number of linked files."""
    store, out = Path(store), Path(out)/dataset
    if ext is None:
        ext = (store/'ext'/'p35'/f'input_{dataset}__test.npz').exists()
    splits = splits or (('test', 'test_iid') if ext else ('test',))
    base = store/'ext' if ext else store
    n = 0

    def link(src, dst):
        nonlocal n
        if not src.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            import shutil
            shutil.copy2(src, dst)
        else:
            os.symlink(src, dst)
        n += 1

    states = ['pretrained']+[f'seed{s}' for s in seeds]
    for m in models:
        for s in seeds:
            src = store/'runs'/m/dataset/f'seed{s}'
            if src.exists():
                dst = out/'runs'/m/f'seed{s}'
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    os.symlink(src, dst)
                    n += 1
        for st in states:
            for sfx in ('.npz', '.json'):
                link(base/'p35'/f'prep_{m}_{dataset}_{st}{sfx}', out/'reference'/m/f'{st}{sfx}')
    for sp in splits:
        tag = f'{dataset}__{sp}' if ext else dataset
        for sfx in ('.npz', '.json'):
            link(base/'p35'/f'input_{tag}{sfx}', out/sp/f'inputs{sfx}')
        for m in models:
            for st in states:
                d = out/sp/m/st
                for sfx in ('.json', '.npz'):
                    link(base/'part1'/f'{m}_{tag}_{st}{sfx}', d/f'convergence{sfx}')
                    link(base/'part1'/f'jsd_{m}_{tag}_{st}{sfx}', d/f'divergence{sfx}')
                    p3 = base/'p35'/f'part3full_{m}_{tag}_{st}{sfx}'
                    link(p3 if p3.exists() else base/'p35'/f'part3_{m}_{tag}_{st}{sfx}', d/f'attention{sfx}')
                    link(base/'p35'/f'part4_{m}_{tag}_{st}{sfx}', d/f'trace{sfx}')
                    p5 = base/'p35'/f'part5full_{m}_{tag}_{st}{sfx}'
                    link(p5 if p5.exists() else base/'p35'/f'part5_{m}_{tag}_{st}{sfx}', d/f'redirect{sfx}')
                    if st != 'pretrained':
                        link(base/'p35'/f'group_{m}_{tag}_{st}{sfx}', d/f'groups{sfx}')
                        link(base/'p35'/f'revert_{m}_{tag}_{st}{sfx}', d/f'revert{sfx}')
                        link(base/'part2'/f'exchange_{m}_{tag}_{st}{sfx}', d/f'exchange{sfx}')
                        for g in ('comp', 'split', 'depth'):
                            link(base/'part2'/f'hybrid_{g}_{m}_{tag}_{st}{sfx}', d/f'hybrid_{g}{sfx}')
    write_json(out/'IMPORTED.json', dict(store=str(store), dataset=dataset, ext=ext, splits=list(splits), files=n, copy=copy))
    return n

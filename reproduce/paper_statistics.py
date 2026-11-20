"""Recompute the paper's statistics with scdissect from the paper's result store, and compare them with the tables the
original analysis code produced.

usage: python reproduce/paper_statistics.py STORE OUT [--legacy-tables DIR] [--jobs N] [--datasets ...]
  STORE   the paper's store (unified_20261109 layout: data/, runs/, part1/, part2/, p35/, ext/...)
  OUT     scdissect result root (linked, nothing is copied)
Writes OUT/paper_statistics.md and OUT/paper_statistics.csv (one row per compared quantity)."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scdissect as sd                                                     # noqa: E402

ORIGINAL = ('MS_donor', 'hBone', 'hPancreas_study')
EXT = ('tsLung', 'tsLung_r', 'tsBoneMarrow', 'tsBoneMarrow_r', 'tsMuscle', 'tsMuscle_r', 'tsBladder', 'tsBladder_r',
       'scaAB', 'scaCEL', 'scaDropseq', 'scaInDrops', 'scaSS2', 'cd4Batch')
MODELS = ('geneformer', 'scgpt', 'scfoundation')


def splits_of(d):
    return ('test', 'test_iid') if d in EXT else ('test',)


def kind_of(d, sp):
    return 'within' if (sp == 'test_iid' or d == 'hBone') else 'cross'


def process(args):
    store, out, d = args
    n = sd.import_legacy(store, d, out)
    R = sd.Results(Path(out)/d)
    data = sd.Dataset(Path(store)/'data'/d)
    for sp in splits_of(d):
        sd.summarize.write_all(R, [sp])
        sd.compare.run(R, data, sp, MODELS)
    return d, n


# ---------------------------------------------------------------------------------------------------- gathering
def gather(out, name, sub='summary'):
    frames = []
    for d in ORIGINAL+EXT:
        for sp in splits_of(d):
            p = Path(out)/d/sp/sub/name
            if p.exists() and p.stat().st_size > 1:
                t = pd.read_csv(p)
                t = t.drop(columns=[c for c in ('dataset', 'split', 'kind') if c in t])
                t.insert(0, 'split', sp)
                t.insert(0, 'dataset', d)
                t.insert(2, 'kind', kind_of(d, sp))
                frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


ROWS = []


def compare_frames(name, old, new, keys, cols, tol=1e-6):
    """join on keys; per column the share of rows that agree within tol (relative to max(1, |old|))"""
    m = old.merge(new, on=keys, how='inner', suffixes=('_old', '_new'))
    for c in cols:
        co, cn = (c, c) if isinstance(c, str) else c
        a = m[co+'_old' if co+'_old' in m else co].astype(float).to_numpy()
        b = m[cn+'_new' if cn+'_new' in m else cn].astype(float).to_numpy()
        both = ~np.isnan(a) & ~np.isnan(b)
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        diff = np.abs(a[both]-b[both])/np.maximum(1, np.abs(a[both]))
        ROWS.append(dict(table=name, quantity=co, rows_old=len(old), rows_joined=len(m), compared=int(both.sum()),
                         agree=int((diff <= tol).sum()), nan_mismatch=nan_mismatch, max_rel_diff=float(diff.max()) if both.any() else np.nan))
        print(f'{name:28s} {co:24s} joined {len(m)}/{len(old)}  agree {(diff <= tol).sum()}/{both.sum()}  nan-mismatch {nan_mismatch}  '
              f'max diff {diff.max() if both.any() else np.nan:.2g}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('store')
    ap.add_argument('out')
    ap.add_argument('--legacy-tables', default='/mnt/nfs/hwluo/tmp', help='folder with the diag37_*.csv tables of Section 3.6')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--datasets', nargs='*', default=list(ORIGINAL+EXT))
    ap.add_argument('--skip-compute', action='store_true')
    a = ap.parse_args()
    store, out, L = Path(a.store), Path(a.out), Path(a.legacy_tables)
    if not a.skip_compute:
        with ProcessPoolExecutor(a.jobs) as ex:
            for d, n in ex.map(process, [(str(store), str(out), d) for d in a.datasets]):
                print('done', d, n, 'files', flush=True)
    S = store/'ext'/'summary'
    # ---- 3.5 specific correction by inheritance and input evidence (p5_link.csv)
    old = pd.read_csv(S/'p5_link.csv').rename(columns={'arch': 'model'})
    old['group'] = old.group.replace({'nfav0_1': 'input_favour_0_1', 'nfav2_3': 'input_favour_2_3', 'nfav4_6': 'input_favour_4_6'})
    new = gather(out, 'redirect.csv')
    new = new[new.heads == 'all']
    compare_frames('3.5 redirect by group', old, new, ['model', 'dataset', 'split', 'state', 'group'], ['cells', 'true_rate', 'placebo_rate'])
    # ---- 3.4 input evidence for B (p4_nfav.csv) and attention bias by layer (p4_bias_layers.csv)
    old = pd.read_csv(S/'p4_nfav.csv').rename(columns={'arch': 'model'})
    new = gather(out, 'errors.csv')
    for g in ('error', 'control'):
        o = old[old.group == g]
        compare_frames(f'3.4 input favour ({g})', o, new, ['model', 'dataset', 'kind', 'state'],
                       [(f'k{k}', f'{g}_favour_B_k{k}') for k in range(7)])
    old = pd.read_csv(S/'p4_bias_layers.csv').rename(columns={'arch': 'model'})
    new = gather(out, 'errors_bias_layers.csv')
    compare_frames('3.4 bias by layer', old, new, ['model', 'dataset', 'kind', 'state', 'layer'], [('bias', 'bias_towards_B')])
    # ---- 3.4 head votes and inheritance (summary/part4.csv, original datasets)
    old = pd.read_csv(store/'summary'/'part4.csv').rename(columns={'arch': 'model'})
    compare_frames('3.4 votes (original data)', old, new.iloc[:0] if False else gather(out, 'errors.csv'), ['model', 'dataset', 'state'],
                   [c for c in ('vote_B', 'vote_A', 'pre_vote_B', 'inherited_share', 'vote_B_inherited', 'vote_B_not_inherited',
                                'agreement_auc', 'bias_layer1', 'bias_last') if c in old])
    # ---- 3.3 interventions (summary/part3.csv and part3_group.csv, original datasets; ext revert.csv)
    old = pd.read_csv(store/'summary'/'part3.csv').rename(columns={'arch': 'model'})
    compare_frames('3.3 attention removal', old, gather(out, 'ablate.csv'), ['model', 'dataset', 'state', 'readout'],
                   ['base_f1', 'uniform_all_drop', 'uniform_layer_max_drop', 'head_change_mean', 'head_max_f1_drop'])
    old = pd.read_csv(store/'summary'/'part3_group.csv').rename(columns={'arch': 'model'})
    compare_frames('3.3 head groups', old, gather(out, 'head_groups.csv'), ['model', 'dataset', 'state'],
                   ['top_effect', 'top_marker', 'random_mean', ('same_effect_mean', 'same_layer_effect_mean'), ('k1_beats', 'top_effect_beats_same_layer')])
    # ---- 3.6 (diag37_*.csv and *_v2 tables)
    old = pd.read_csv(L/'diag37_converge.csv')
    new = gather(out, 'agreement.csv', 'compare')
    compare_frames('3.6 agreement and shared errors', old, new, ['dataset', 'split', 'state'],
                   ['err_mean', 'shared', 'shared_of_any', 'shared_of_err', 'enrich', 'agree'])
    old = pd.read_csv(L/'diag37_converge_cells.csv').rename(columns={'arch': 'model'})
    new = gather(out, 'error_fate.csv', 'compare')
    compare_frames('3.6 error fate (counts)', old, new, ['dataset', 'split', 'model'], ['n_only', 'n_shared'])
    ok = old.n_only.ge(10) & old.n_shared.ge(10)
    compare_frames('3.6 error fate (>=10 cells)', old[ok], new, ['dataset', 'split', 'model'], ['fixed_only', 'fixed_shared'])
    new = gather(out, 'shared_votes.csv', 'compare')
    compare_frames('3.6 head votes shared/only', old, new, ['dataset', 'split', 'model'], ['voteB_shared', 'voteB_only', 'voteA_shared', 'voteA_only'])
    old = pd.read_csv(L/'diag37_xmodel.csv')
    rep = gather(out, 'representations.csv', 'compare')
    rep = rep[rep.split == 'test']
    compare_frames('3.6 representation CKA', old[old.cka.notna()], rep, ['dataset', 'state', 'pair'], ['cka'])
    att = gather(out, 'attention_patterns.csv', 'compare')
    att = att[att.split == 'test']
    compare_frames('3.6 attention patterns', old, att, ['dataset', 'state', 'pair'], ['att_specific', 'att_raw'])
    old = pd.read_csv(L/'diag37_genes.csv')
    new = gather(out, 'marker_recovery.csv', 'compare')
    new = new[new.split == 'test']
    compare_frames('3.6 marker recovery', old, new, ['dataset', 'cls'], [c for c in old.columns if c.startswith(('pre_', 'single_', 'seeds_', 'models'))])
    old = pd.read_csv(S/'p5_shared_v2.csv').rename(columns={'arch': 'model'})
    old['seed'] = 'seed'+old.seed.astype(str)
    compare_frames('3.6 redirect shared/only', old, gather(out, 'redirect_shared.csv', 'compare'), ['model', 'dataset', 'split', 'seed', 'group'],
                   ['cells', 'true_rate', 'placebo_rate'])
    frames = []
    for p in sorted((S/'bio36_v2').glob('*.csv.gz')):
        frames.append(pd.read_csv(p))
    if frames:
        old = pd.concat(frames, ignore_index=True).rename(columns={'arch': 'model'})
        new = gather(out, 'shared_profile.csv.gz', 'compare')
        compare_frames('3.6 shared-error profile', old, new, ['dataset', 'split', 'cell', 'group', 'model', 'Aid', 'Bid'],
                       ['t', 'mkA', 'mkB', 'ngenes', 'nearest'], tol=1e-5)
    df = pd.DataFrame(ROWS)
    df.to_csv(out/'paper_statistics.csv', index=False)
    lines = ['# Paper statistics recomputed with scdissect', '',
             '| table | quantity | compared | agree | NaN mismatch | max rel. diff |', '|---|---|---|---|---|---|']
    for r in ROWS:
        lines.append(f"| {r['table']} | {r['quantity']} | {r['compared']} | {r['agree']} | {r['nan_mismatch']} | {r['max_rel_diff']:.2g} |")
    (out/'paper_statistics.md').write_text('\n'.join(lines)+'\n')
    tot, agr = df.compared.sum(), df.agree.sum()
    print(f'\n{agr}/{tot} compared values agree; {int(df.nan_mismatch.sum())} NaN mismatches')


if __name__ == '__main__':
    main()

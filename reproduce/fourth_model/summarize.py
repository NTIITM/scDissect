"""Does tGPT show the paper's findings?  Key statistics per model over the 31 settings (17 datasets, cross- and
within-source test sets), from the result root prepared by prepare.py and filled by `scdissect run tgpt.yaml` and
`scdissect run compare4.yaml`.

usage: python reproduce/fourth_model/summarize.py RESULTS [--min-errors 20]    -> RESULTS/fourth_model.md, .csv
       python reproduce/fourth_model/summarize.py RESULTS --models geneformer scgpt scfoundation tgpt nicheformer uce
              --partners geneformer scgpt scfoundation --name more_models
              (3.6 pairwise statistics only against the partner models, so the paper's models keep their values)"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import scdissect as sd                                                     # noqa: E402

ORIGINAL = ('MS_donor', 'hBone', 'hPancreas_study')
EXT = ('tsLung', 'tsLung_r', 'tsBoneMarrow', 'tsBoneMarrow_r', 'tsMuscle', 'tsMuscle_r', 'tsBladder', 'tsBladder_r',
       'scaAB', 'scaCEL', 'scaDropseq', 'scaInDrops', 'scaSS2', 'cd4Batch')
MODELS = ('geneformer', 'scgpt', 'scfoundation', 'tgpt')


def settings():
    for d in ORIGINAL+EXT:
        for sp in (('test', 'test_iid') if d in EXT else ('test',)):
            yield d, sp


def frac(x):
    x = pd.Series(x).dropna()
    return f'{int(x.sum())}/{len(x)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--min-errors', type=int, default=20)
    ap.add_argument('--skip-summaries', action='store_true')
    ap.add_argument('--models', nargs='+', default=list(MODELS))
    ap.add_argument('--partners', nargs='+', default=None, help='3.6: compare each model only with these (default: all)')
    ap.add_argument('--name', default='fourth_model')
    a = ap.parse_args()
    partners = a.partners or a.models

    def pair_with(pairs, m):
        """pairs 'a-b' that contain model m and one partner model other than m"""
        def ok(p):
            x, y = p.split('-')[:2]
            return (x == m and y in partners and y != m) or (y == m and x in partners and x != m)
        return pairs.apply(ok)
    root = Path(a.results)
    tabs = {k: [] for k in ('measure', 'exchange', 'ablate', 'errors', 'redirect', 'agreement', 'pairwise', 'patterns', 'fate')}
    for d, sp in settings():
        R = sd.Results(root/d)
        if not a.skip_summaries:
            sd.summarize.write_all(R, [sp])
        for k, f in (('measure', 'summary/measure.csv'), ('exchange', 'summary/exchange.csv'), ('ablate', 'summary/ablate.csv'),
                     ('errors', 'summary/errors.csv'), ('redirect', 'summary/redirect.csv'), ('agreement', 'compare/agreement.csv'),
                     ('pairwise', 'compare/pairwise_agreement.csv'), ('patterns', 'compare/attention_patterns.csv'),
                     ('fate', 'compare/error_fate.csv')):
            p = root/d/sp/f
            if p.exists() and p.stat().st_size > 1:
                t = pd.read_csv(p)
                t.insert(0, 'split', sp)
                t.insert(0, 'dataset', d)
                tabs[k].append(t)
    T = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in tabs.items()}
    rows = []
    for m in a.models:
        r = dict(model=m)
        ms = T['measure']
        if len(ms):
            g = ms[(ms.model == m) & ms.late]
            pre = g[g.state == 'pretrained'].groupby(['dataset', 'split']).cell_type_share.mean()
            ft = g[g.state != 'pretrained'].groupby(['dataset', 'split']).cell_type_share.mean()
            j = pd.concat([pre.rename('pre'), ft.rename('ft')], axis=1).dropna()
            r['3.1 late cell-type share rises'] = frac(j.ft > j.pre)
            r['3.1 median pre -> ft'] = f'{j.pre.median():.2f} -> {j.ft.median():.2f}' if len(j) else ''
        ex = T['exchange']
        if len(ex):
            g = ex[(ex.model == m) & ex.late].groupby(['dataset', 'split', 'state'])[
                ['cell_type_share_input', 'cell_type_share_qk', 'cell_type_share_vo']].mean().groupby(['dataset', 'split']).mean()
            r['3.2 input > Q/K and V/O'] = frac((g.cell_type_share_input > g.cell_type_share_qk) & (g.cell_type_share_input > g.cell_type_share_vo))
        ab = T['ablate']
        if len(ab):
            g = ab[ab.model == m]
            pre = g[(g.state == 'pretrained') & (g.readout == 'lin')].set_index(['dataset', 'split'])
            ft = g[(g.state != 'pretrained') & (g.readout == 'own')].groupby(['dataset', 'split']).mean(numeric_only=True)
            r['3.3 all-layer uniform drop (ft, median)'] = f'{ft.uniform_all_drop.median():.2f}' if len(ft) else ''
            if 'uniform_layer_max_drop' in ft and 'uniform_layer_max_drop' in pre:
                rp = (pre.uniform_layer_max_drop/pre.uniform_all_drop)
                rf = (ft.uniform_layer_max_drop/ft.uniform_all_drop)
                j = pd.concat([rp.rename('pre'), rf.rename('ft')], axis=1).dropna()
                r['3.3 single-layer/all-layer smaller after FT'] = frac(j.ft < j.pre)
        er = T['errors']
        if len(er):
            g = er[(er.model == m)]
            ok = g.groupby(['dataset', 'split']).errors.min() >= a.min_errors
            keep = ok[ok].index
            g = g.set_index(['dataset', 'split'])
            g = g[g.index.isin(keep)].reset_index()
            pre = g[g.state == 'pretrained'].set_index(['dataset', 'split']).vote_B
            ft = g[g.state != 'pretrained'].groupby(['dataset', 'split']).vote_B.mean()
            j = pd.concat([pre.rename('pre'), ft.rename('ft')], axis=1).dropna()
            r['3.4 head votes for B higher after FT'] = frac(j.ft > j.pre)
            r['3.4 votes for B median pre -> ft'] = f'{j.pre.median():.2f} -> {j.ft.median():.2f}' if len(j) else ''
            ft2 = g[g.state != 'pretrained'].groupby(['dataset', 'split'])[['vote_B_inherited', 'vote_B_not_inherited']].mean().dropna()
            r['3.4 inherited > not inherited'] = frac(ft2.vote_B_inherited > ft2.vote_B_not_inherited)
        rd = T['redirect']
        if len(rd):
            g = rd[(rd.model == m) & (rd.heads == 'all') & (rd.group == 'all') & (rd.cells >= a.min_errors)]
            pre = g[g.state == 'pretrained'].set_index(['dataset', 'split']).specific
            ft = g[g.state != 'pretrained'].groupby(['dataset', 'split']).specific.mean()
            j = pd.concat([pre.rename('pre'), ft.rename('ft')], axis=1).dropna()
            r['3.5 specific correction higher after FT'] = frac(j.ft > j.pre)
            r['3.5 specific correction median pre -> ft'] = f'{j.pre.median():.2f} -> {j.ft.median():.2f}' if len(j) else ''
        pw = T['pairwise']
        if len(pw):
            g = pw[pair_with(pw.pair, m)]
            r['3.6 agreement with other models rises'] = frac(g.ft > g.pre)
            r['3.6 agreement median pre -> ft'] = f'{g.pre.median():.2f} -> {g.ft.median():.2f}' if len(g) else ''
        pt = T['patterns']
        if len(pt):
            between = pt[pair_with(pt.pair, m) & pt.state.isin(['seed42', 'seed43', 'seed44'])]
            within = pt[(pt.pair == f'{m}-{m}') & pt.state.str.match(r'seed\d+\|seed')]
            r['3.6 attention correlation with other models (median)'] = f'{between.att_specific.median():.2f}' if len(between) else ''
            r['3.6 attention correlation between own seeds (median)'] = f'{within.att_specific.median():.2f}' if len(within) else ''
        rows.append(r)
    out = pd.DataFrame(rows).set_index('model').T
    out.to_csv(root/f'{a.name}.csv')
    md = ['| quantity | '+' | '.join(out.columns)+' |', '|---'*(len(out.columns)+1)+'|']
    md += ['| '+str(i)+' | '+' | '.join('' if pd.isna(v) else str(v) for v in r)+' |' for i, r in out.iterrows()]
    (root/f'{a.name}.md').write_text('# Key findings per model (31 settings)\n\n'+'\n'.join(md)+'\n')
    print(out.to_string())


if __name__ == '__main__':
    main()

"""Per-section summary tables of one dataset (the statistics reported in the paper), from a result directory.

    sd.summarize.write_all(Results('results/pancreas'))   -> results/pancreas/<split>/summary/*.csv
Macro F1 is computed over the model's training classes (Reference classes), as in the paper."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import redirect as RD
from . import trace as TR
from .inputs import favouring
from .results import Results


def f1(y, p, labels):
    return float(f1_score(y, p, labels=labels, average='macro', zero_division=0))


def _states(R, sp, m):
    s = R.states(m, sp)
    return (['pretrained'] if 'pretrained' in s else [])+sorted(x for x in s if x != 'pretrained')


# ------------------------------------------------------------------------------------------------------- 3.1
def section31(R, sp):
    rows = []
    for m in R.models(sp):
        for st in _states(R, sp, m):
            c = R.summary('convergence', m, st, sp)
            if c is None:
                continue
            j = R.summary('divergence', m, st, sp)
            jl = {l['layer']: l['jsd'] for l in j['layers']} if j else {}
            nl = len(c['layers'])
            for l in c['layers']:
                rows.append(dict(model=m, state=st, layer=l['layer'], depth=l['layer']/nl, late=l['layer'] > nl-max(1, nl//3),
                                 head_similarity=l['head_cka'], cell_type_share=l['label_r2'], covariate_share=l['group_beyond'],
                                 gene_count_share=l['tokens_beyond'], write_ratio=l['write_ratio'], effective_rank=l['erank'],
                                 jsd=jl.get(l['layer'], np.nan)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------- 3.2
def section32(R, sp):
    ex, hy = [], []
    for m in R.models(sp):
        for st in _states(R, sp, m):
            e = R.summary('exchange', m, st, sp)
            if e:
                nl = len(e['layers'])
                for l in e['layers']:
                    r = dict(model=m, state=st, layer=l['layer'], late=l['layer'] > nl-max(1, nl//3))
                    for k in ('input', 'qk', 'vo', 'interaction', 'total', 'only_input', 'only_qk', 'only_vo'):
                        r[f'similarity_{k}'] = l[k]
                        r[f'cell_type_share_{k}'] = l['label_r2_effects'][k]
                    ex.append(r)
            for g in ('comp', 'split', 'depth'):
                h = R.summary(f'hybrid_{g}', m, st, sp)
                if h:
                    for name, v in h['configs'].items():
                        for li, x in enumerate(v):
                            hy.append(dict(model=m, state=st, group=g, config=name, layer=li+1, similarity=x,
                                           cell_type_share=h['configs_r2'].get(name, [np.nan]*len(v))[li]))
    return pd.DataFrame(ex), pd.DataFrame(hy)


# ------------------------------------------------------------------------------------------------------- 3.3
def section33(R, sp):
    rows, layers, groups, rev = [], [], [], []
    for m in R.models(sp):
        for st in _states(R, sp, m):
            z = R.arrays('attention', m, st, sp)
            ref = R.arrays('reference', m, st)
            if z is None or ref is None:
                continue
            y, labels = z['labels'], np.unique(ref['classes'])
            for rd in ('lin', 'own'):
                if f'{rd}_base' not in z:
                    continue
                base = z[f'{rd}_base']
                fb = f1(y, base, labels)
                row = dict(model=m, state=st, readout=rd, base_f1=fb, uniform_all_drop=fb-f1(y, z[f'{rd}_uniform_all'], labels))
                if f'{rd}_head' in z:
                    hd, ul = z[f'{rd}_head'], z[f'{rd}_uniform_layer']
                    change = (hd != base[None, None]).mean(-1)
                    hdrop = np.array([[fb-f1(y, hd[l, h], labels) for h in range(hd.shape[1])] for l in range(hd.shape[0])])
                    udrop = np.array([fb-f1(y, ul[l], labels) for l in range(len(ul))])
                    row.update(uniform_layer_max_drop=float(udrop.max()), uniform_layer_argmax=int(udrop.argmax())+1,
                               head_change_median=float(np.median(change)), head_change_mean=float(change.mean()),
                               head_change_max=float(change.max()), head_max_f1_drop=float(hdrop.max()))
                    for l, v in enumerate(udrop):
                        layers.append(dict(model=m, state=st, readout=rd, layer=l+1, uniform_layer_drop=v,
                                           relative_to_all_layers=v/row['uniform_all_drop'] if row['uniform_all_drop'] else np.nan))
                rows.append(row)
            g = R.arrays('groups', m, st, sp)
            if g is not None:
                fb = f1(y, z['own_base'], labels)
                drop = {str(n): fb-f1(y, g[f'own_{n}'], labels) for n in g['set_names']}
                draws = sorted(int(k.split('_')[-1]) for k in drop if k.startswith('random_'))
                sl = lambda pre: np.array([drop[f'{pre}_{k}'] for k in draws if f'{pre}_{k}' in drop])
                groups.append(dict(model=m, state=st, top_effect=drop['top_effect'], top_marker=drop['top_marker'],
                                   bottom=drop['bottom_effect'], random_mean=float(sl('random').mean()),
                                   same_layer_effect_mean=float(sl('same_effect').mean()) if len(sl('same_effect')) else np.nan,
                                   same_layer_marker_mean=float(sl('same_marker').mean()) if len(sl('same_marker')) else np.nan,
                                   top_effect_beats_same_layer=int((drop['top_effect'] > sl('same_effect')).sum()),
                                   top_marker_beats_same_layer=int((drop['top_marker'] > sl('same_marker')).sum())))
            v = R.summary('revert', m, st, sp)
            if v:
                rev.append(dict(model=m, state=st, **{f'f1_{k}': x for k, x in v['macro_f1'].items()}))
    return pd.DataFrame(rows), pd.DataFrame(layers), pd.DataFrame(groups), pd.DataFrame(rev)


def confidence_controlled(R, sp, model, min_cells=20):
    """mean share of cells whose (linear-readout) prediction changes when one head is removed, per state, averaged with
    equal weight over quintiles of the pooled prediction margin (bins with >= min_cells cells in every state)"""
    states = _states(R, sp, model)
    zs = {st: R.arrays('attention', model, st, sp) for st in states}
    if not zs or any(z is None or 'lin_head' not in z for z in zs.values()):
        return None
    edges = np.quantile(np.concatenate([zs[st]['lin_margin'] for st in states]), [0.2, 0.4, 0.6, 0.8])
    per = {}
    for st, z in zs.items():
        b = np.digitize(z['lin_margin'], edges)
        ch = (z['lin_head'] != z['lin_base'][None, None]).mean((0, 1))
        per[st] = [(ch[b == k].mean() if (b == k).sum() >= min_cells else np.nan) for k in range(5)]
    ok = [k for k in range(5) if all(not np.isnan(per[st][k]) for st in states)]
    return {st: float(np.mean([per[st][k] for k in ok])) for st in states} if len(ok) >= 3 else None


# ------------------------------------------------------------------------------------------------------- 3.4
def section34(R, sp):
    rows, bias = [], []
    inp = R.arrays('inputs', split=sp)
    for m in R.models(sp):
        pre = R.arrays('trace', m, 'pretrained', sp)
        for st in _states(R, sp, m):
            tr = R.arrays('trace', m, st, sp)
            if tr is None:
                continue
            row, b = TR.summarize(tr, st != 'pretrained', pre_tr=pre, inp=inp, att=R.arrays('attention', m, st, sp))
            rows.append(dict(model=m, state=st, **row))
            if b is not None:
                for l, v in enumerate(b):
                    bias.append(dict(model=m, state=st, layer=l+1, depth=(l+1)/len(b), bias_towards_B=float(v)))
    return pd.DataFrame(rows), pd.DataFrame(bias)


# ------------------------------------------------------------------------------------------------------- 3.5
def section35(R, sp):
    rows = []
    inp = R.arrays('inputs', split=sp)
    for m in R.models(sp):
        pre = R.arrays('trace', m, 'pretrained', sp)
        for st in _states(R, sp, m):
            rd = R.arrays('redirect', m, st, sp)
            if rd is None:
                continue
            e = rd['idx_true']
            y, pred, cells = rd['labels'], rd['primary_base'], rd['rows']
            groups = {}
            if pre is not None and st != 'pretrained':
                assert np.array_equal(pre['rows'], cells)
                inh = pre['knn'][e] == pred[e]
                groups.update(inherited=inh, not_inherited=~inh)
            if inp is not None:
                nf = favouring(inp, cells[e], y[e], pred[e]) if len(e) else np.array([], int)
                groups.update(input_favour_0_1=(nf >= 0) & (nf <= 1), input_favour_2_3=(nf >= 2) & (nf <= 3), input_favour_4_6=nf >= 4)
            for heads in ('all', 'top'):
                if f'{heads}_true_{rd["primary"]}' not in rd:
                    continue
                res, coll = RD.summarize(rd, groups, heads)
                for r in res:
                    rows.append(dict(model=m, state=st, heads=heads, **r, collateral_damage=coll))
    return pd.DataFrame(rows)


def write_all(R, splits=None):
    R = R if isinstance(R, Results) else Results(R)
    written = []
    for sp in splits or R.splits():
        out = R.root/sp/'summary'
        out.mkdir(parents=True, exist_ok=True)
        tabs = {'measure': section31(R, sp)}
        tabs['exchange'], tabs['hybrid'] = section32(R, sp)
        tabs['ablate'], tabs['ablate_layers'], tabs['head_groups'], tabs['revert'] = section33(R, sp)
        tabs['errors'], tabs['errors_bias_layers'] = section34(R, sp)
        tabs['redirect'] = section35(R, sp)
        cc = [dict(model=m, **(confidence_controlled(R, sp, m) or {})) for m in R.models(sp)]
        tabs['head_change_confidence_controlled'] = pd.DataFrame(cc)
        for k, df in tabs.items():
            if len(df):
                df.to_csv(out/f'{k}.csv', index=False)
                written.append(out/f'{k}.csv')
    return written

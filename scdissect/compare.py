"""Section 3.6: different models after fine-tuning.  CPU, from the per-model results of one dataset and split.

Definitions
  model prediction   pretrained: linear readout; fine-tuned: majority vote of the seeds' trained classifiers (the first
                     seed's prediction when all seeds differ)
  error              prediction != label;  B = the predicted wrong type
  shared error       all models wrong with the same B;  one-model error: this model wrong, all others right
Functions (inputs are the arrays written by ablate.attention / trace.errors / redirect.tilt / reference.fit / inputs.fit,
keyed by model name and state; see results.load):
  agreement(...)        prediction agreement between models, error rates, shared-error share and enrichment
  pairwise_agreement    per model pair, agreement before and after fine-tuning
  error_fate(...)       pretrained one-model vs shared errors: share corrected by fine-tuning (>= min_cells per group)
  shared_votes(...)     late-layer head votes for B (and A) on shared vs one-model fine-tuned errors
  representations(...)  linear CKA between models' final representations of the same training cells
  attention_patterns(...) correlation of type-specific attention patterns between models and between seeds
  marker_recovery(...)  AUROC of attention-derived gene rankings for the 50 training marker genes of each type
  shared_profile(...)   input position of shared / one-model errors on the A -> B axis, marker evidence, related types
  redirect_shared(...)  specific correction (redirect.tilt) on shared vs one-model errors"""
import collections
import itertools

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from .reference import gene_index

SEED_STATES = ('seed42', 'seed43', 'seed44')


def majority(P):
    """P (seeds, cells) -> most common prediction per cell; ties -> the earliest seed's prediction"""
    P = np.asarray(P)
    return np.array([collections.Counter(c).most_common(1)[0][0] for c in P.T])


def _sorted(z, key):
    o = np.argsort(z['rows'])
    return z['rows'][o], z['labels'][o], z[key][o]


def predictions(att, models, seeds=SEED_STATES):
    """att[model][state] = ablate.attention arrays -> (rows, labels, {('pre'|'ft'|'ftlin', model): prediction})"""
    pred, rows, y = {}, None, None
    for a in models:
        r, yy, p = _sorted(att[a]['pretrained'], 'lin_base')
        if rows is None:
            rows, y = r, yy
        assert np.array_equal(r, rows)
        pred[('pre', a)] = p
        own, lin = [], []
        for s in seeds:
            r2, _, o = _sorted(att[a][s], 'own_base')
            assert np.array_equal(r2, rows)
            own.append(o)
            lin.append(_sorted(att[a][s], 'lin_base')[2])
        pred[('ft', a)] = majority(own)
        pred[('ftlin', a)] = majority(lin)
    return rows, y, pred


def _shared(pred, y, st, models):
    e = {a: pred[(st, a)] != y for a in models}
    sh = np.logical_and.reduce([e[a] for a in models])
    for a, b in zip(models[:-1], models[1:]):
        sh &= pred[(st, a)] == pred[(st, b)]
    return e, sh


def agreement(pred, y, models):
    rows = []
    for st in ('pre', 'ft', 'ftlin'):
        e, sh = _shared(pred, y, st, models)
        rate = {a: e[a].mean() for a in models}
        anyw = np.logical_or.reduce([e[a] for a in models])
        agree = np.mean([(pred[(st, a)] == pred[(st, b)]).mean() for a, b in itertools.combinations(models, 2)])
        rows.append(dict(state=st, err_mean=np.mean(list(rate.values())), shared=sh.mean(), shared_of_any=sh.sum()/max(anyw.sum(), 1),
                         shared_of_err=np.mean([sh.sum()/max(e[a].sum(), 1) for a in models]),
                         enrich=sh.mean()/max(np.prod(list(rate.values())), 1e-12), agree=agree, n=len(y)))
    return pd.DataFrame(rows)


def pairwise_agreement(pred, models):
    return pd.DataFrame([dict(pair=f'{a}-{b}', pre=(pred[('pre', a)] == pred[('pre', b)]).mean(),
                              ft=(pred[('ft', a)] == pred[('ft', b)]).mean()) for a, b in itertools.combinations(models, 2)])


def error_fate(pred, y, models, min_cells=5):
    """pretrained errors made by one model only vs by all models: share correct after fine-tuning (majority vote)"""
    epre = {a: pred[('pre', a)] != y for a in models}
    shp = np.logical_and.reduce([epre[a] for a in models])
    nwrong = sum(epre[b].astype(int) for b in models)
    out = []
    for a in models:
        only = epre[a] & ~shp & (nwrong == 1)
        fixed = pred[('ft', a)] == y
        out.append(dict(model=a, fixed_only=fixed[only].mean() if only.sum() >= min_cells else np.nan,
                        fixed_shared=fixed[shp].mean() if shp.sum() >= min_cells else np.nan, n_only=int(only.sum()), n_shared=int(shp.sum())))
    return pd.DataFrame(out)


def shared_votes(pred, y, rows, trace, models, seeds=SEED_STATES, min_cells=10):
    """trace[model][seed] = trace.errors arrays; votes averaged over seeds"""
    _, shf = _shared(pred, y, 'ft', models)
    eft = {a: pred[('ft', a)] != y for a in models}
    out = []
    for a in models:
        onl = eft[a] & np.logical_and.reduce([~eft[b] for b in models if b != a])
        B = pred[('ft', a)]
        vs = []
        for s in seeds:
            r, _, v = _sorted(trace[a][s], 'votes')
            assert np.array_equal(r, rows)
            vs.append(v)
        vB = np.mean([(v == B[:, None, None]).mean((1, 2)) for v in vs], 0)
        vA = np.mean([(v == y[:, None, None]).mean((1, 2)) for v in vs], 0)
        ok = lambda m: m.sum() >= min_cells
        out.append(dict(model=a, voteB_shared=vB[shf].mean() if ok(shf) else np.nan, voteB_only=vB[onl].mean() if ok(onl) else np.nan,
                        voteA_shared=vA[shf].mean() if ok(shf) else np.nan, voteA_only=vA[onl].mean() if ok(onl) else np.nan,
                        n_shared=int(shf.sum()), n_only=int(onl.sum())))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------ representations, genes
def cka(X, Y):
    X = X-X.mean(0)
    Y = Y-Y.mean(0)
    return np.linalg.norm(X.T@Y)**2/(np.linalg.norm(X.T@X)*np.linalg.norm(Y.T@Y))


def representations(refs, models, states=('pretrained',)+SEED_STATES, n=3000):
    """refs[model][state] = reference.fit arrays (same training cells) -> CKA per state and model pair"""
    out = []
    for st in states:
        tr = refs[models[0]][st]['train_rows']
        sub = np.random.default_rng(0).choice(len(tr), min(n, len(tr)), replace=False)
        R = {}
        for a in models:                            # align every model to the first model's cell order by row id
            rows_a = refs[a][st]['train_rows']
            assert np.array_equal(np.sort(rows_a), np.sort(tr)), 'models were fitted on different training cells'
            pos = np.argsort(rows_a)
            idx = pos[np.searchsorted(rows_a[pos], tr[sub])]
            R[a] = refs[a][st]['train_reps'][idx].astype(np.float64)
        for a, b in itertools.combinations(models, 2):
            out.append(dict(state=st, pair=f'{a}-{b}', cka=cka(R[a], R[b])))
    return pd.DataFrame(out)


def panel_maps(data, models, max_genes=1020, max_cells=20000):
    """per model: compact gene index (reference.gene_index) -> panel column, recovered by matching detection patterns
    of cells without truncation (-1 if not matched uniquely)"""
    x = data.panel_expression().tocsr()
    nz = np.diff(x.indptr)
    cells = np.where(nz <= max_genes)[0][:max_cells]
    X = (x[cells] > 0).astype(np.float64)
    xn = np.asarray(X.sum(0)).ravel()
    out = {}
    for m in models:
        ad = m.adapter if hasattr(m, 'adapter') else m
        tok = data.panel_tokens(ad)
        if tok is not None:                                   # stored when the dataset was encoded: exact mapping
            look = gene_index(_Shim(ad), data)
            pm = np.full(look.max()+1, -1)
            for j, t in enumerate(tok):
                if 0 <= t < len(look) and look[t] >= 0:
                    pm[look[t]] = j
            out[ad.name] = pm
            continue
        arr = data.arrays(ad)
        ids = np.asarray(arr[f'{ad.prefix}_ids'])
        look = gene_index(_Shim(ad), data)
        G = look.max()+1
        rr, cc = [], []
        for i in cells:
            v = look[ids[i][(ids[i] >= 0) & (ids[i] < len(look))]]
            v = np.unique(v[v >= 0])
            rr.extend([i]*len(v))
            cc.extend(v.tolist())
        T = sparse.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(x.shape[0], G))[cells]
        M = (T.T @ X).toarray()
        tn = np.asarray(T.sum(0)).ravel()
        best = M.argmax(1)
        ok = (M[np.arange(G), best] == tn) & (tn == xn[best]) & (tn >= 3)
        out[ad.name] = np.where(ok, best, -1)
    return out


class _Shim:
    def __init__(self, ad):
        self.adapter = ad


def _type_patterns(ref, pm, common):
    inv = np.full(pm.max()+1, -1)
    inv[pm[pm >= 0]] = np.where(pm >= 0)[0]
    t = ref['typical'][ref['late']].astype(np.float64).mean((0, 1))[:, inv[common]]
    t = t/t.sum(1, keepdims=True)
    return t


def attention_patterns(refs, pmaps, models, states=('pretrained',)+SEED_STATES):
    """correlation of the type-specific part of the late-layer typical attention (mean over late layers and heads,
    common panel genes), between models (same state) and between states of one model"""
    common = np.array(sorted(set.intersection(*[set(pmaps[a][pmaps[a] >= 0].tolist()) for a in models])))
    T = {}
    for st in states:
        for a in models:
            t = _type_patterns(refs[a][st], pmaps[a], common)
            T[(st, a)] = ((t-t.mean(0, keepdims=True)).ravel(), t.ravel())
    out = []
    for st in states:
        for a, b in itertools.combinations(models, 2):
            out.append(dict(state=st, pair=f'{a}-{b}', att_specific=np.corrcoef(T[(st, a)][0], T[(st, b)][0])[0, 1],
                            att_raw=np.corrcoef(T[(st, a)][1], T[(st, b)][1])[0, 1]))
    pairs = [(s1, s2) for s1, s2 in itertools.combinations(SEED_STATES, 2)]+[('pretrained', s) for s in SEED_STATES]
    for a in models:
        for s1, s2 in pairs:
            if (s1, a) in T and (s2, a) in T:
                out.append(dict(state=f'{s1}|{s2}', pair=f'{a}-{a}', att_specific=np.corrcoef(T[(s1, a)][0], T[(s2, a)][0])[0, 1],
                                att_raw=np.corrcoef(T[(s1, a)][1], T[(s2, a)][1])[0, 1]))
    return pd.DataFrame(out)


def marker_recovery(refs, pmaps, inp, models, min_markers=10):
    """per training type: AUROC of the type-specific late-layer attention ranking for the type's 50 marker genes
    (inputs.fit markers, panel indices); single = mean over seeds; seeds = rank sum over seeds of one model;
    models = rank sum over models (per seed, averaged)"""
    common = np.array(sorted(set.intersection(*[set(pmaps[a][pmaps[a] >= 0].tolist()) for a in models])))
    pos = {g: i for i, g in enumerate(common)}
    mk, icl = inp['markers'], list(inp['classes'])
    sc = {}
    for st in ('pretrained',)+SEED_STATES:
        for a in models:
            cls = list(refs[a][st]['classes'])
            t = _type_patterns(refs[a][st], pmaps[a], common)
            t = t-t.mean(0, keepdims=True)
            sc[(st, a)] = {c: t[cls.index(c)] for c in cls}
    z = lambda v: (rankdata(v)-0.5)/len(v)
    out = []
    for c in icl:
        lab = np.zeros(len(common), bool)
        for g in mk[icl.index(c)]:
            if g in pos:
                lab[pos[g]] = True
        if lab.sum() < min_markers:
            continue
        r = dict(cls=int(c), n_markers=int(lab.sum()))
        for a in models:
            r[f'pre_{a}'] = roc_auc_score(lab, sc[('pretrained', a)][c])
            r[f'single_{a}'] = np.mean([roc_auc_score(lab, sc[(s, a)][c]) for s in SEED_STATES])
            r[f'seeds_{a}'] = roc_auc_score(lab, sum(z(sc[(s, a)][c]) for s in SEED_STATES))
        r['models'] = np.mean([roc_auc_score(lab, sum(z(sc[(s, a)][c]) for a in models)) for s in SEED_STATES])
        r['models_pre'] = roc_auc_score(lab, sum(z(sc[('pretrained', a)][c]) for a in models))
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------- shared errors
def _recovery(rd_by_seed, rows):
    t_sum, t_n, p_sum, p_n = (np.zeros(len(rows)) for _ in range(4))
    for z in rd_by_seed:
        pos = np.searchsorted(rows, z['rows'])
        assert np.array_equal(rows[pos], z['rows'])
        prim = str(z['primary'])
        e, yy = z['idx_true'], z['labels']
        t_sum[pos[e]] += z[f'all_true_{prim}'] == yy[e]
        t_n[pos[e]] += 1
        q = z['idx_placebo']
        p_sum[pos[q]] += z[f'all_placebo_{prim}'] == yy[q]
        p_n[pos[q]] += 1
    return np.where(t_n > 0, t_sum/np.maximum(t_n, 1), np.nan), np.where(p_n > 0, p_sum/np.maximum(p_n, 1), np.nan)


def shared_profile(data, pred, y, rows, inp, redirect, models, split='test', seed=0, controls=200):
    """per cell table of shared errors, one-model errors and pair-matched controls (type A cells that all models classify
    correctly, compared with the same B): position t on the axis from the training centroid of A (0) to that of B (1)
    in PCA-50 input space, marker-score percentiles of A and B among correct cells, detected genes relative to correct
    cells of A, whether B is A's most similar type, and recovery by redirect.tilt (tilt to A, placebo)"""
    names = data.classes
    x = data.panel_expression().tocsr().astype(np.float32)
    tot = np.asarray(x.sum(1)).ravel()
    x = sparse.diags(1e4/np.maximum(tot, 1e-12)) @ x
    x.data = np.log1p(x.data)
    ng_all = np.diff(x.indptr)
    train = data['train']
    pca = PCA(50, random_state=0, svd_solver='randomized').fit(x[train].toarray())
    ytr = data.labels[train]
    classes = np.unique(ytr)
    Ptr = pca.transform(x[train].toarray())
    cen = {c: Ptr[ytr == c].mean(0) for c in classes}
    U = np.stack([cen[c]/np.linalg.norm(cen[c]) for c in classes])
    sim = U @ U.T
    np.fill_diagonal(sim, -9)
    nearest = {int(c): int(classes[sim[i].argmax()]) for i, c in enumerate(classes)}
    err = {a: pred[('ft', a)] != y for a in models}
    Bm = {a: np.where(err[a], pred[('ft', a)], -1) for a in models}
    rec = {a: _recovery(redirect[a], rows) for a in models} if redirect else {}
    allc = ~np.logical_or.reduce([err[a] for a in models])
    _, shared = _shared(pred, y, 'ft', models)
    Pt = pca.transform(x[rows].toarray())
    o = np.argsort(inp['rows'])
    ip = o[np.searchsorted(inp['rows'][o], rows)]
    assert np.array_equal(inp['rows'][ip], rows)
    icl = {int(c): i for i, c in enumerate(inp['classes'])}
    mk = inp['score_marker'][ip]
    ref = {c: mk[allc & (y == c), icl[c]] for c in icl}
    ngmed = {c: np.median(ng_all[rows][allc & (y == c)]) if (allc & (y == c)).sum() else np.nan for c in icl}

    def pct(c, v):
        rr = ref.get(c)
        return float((rr < v).mean()) if rr is not None and len(rr) >= 10 else np.nan
    out = []

    def add(i, A_, B_, group, arch):
        if A_ not in cen or B_ not in cen or A_ not in icl or B_ not in icl:
            return
        v = cen[B_]-cen[A_]
        row = dict(split=split, cell=int(rows[i]), group=group, model=arch, A=names[A_], B=names[B_], Aid=A_, Bid=B_,
                   t=float((Pt[i]-cen[A_]) @ v/(v @ v)), mkA=pct(A_, mk[i, icl[A_]]), mkB=pct(B_, mk[i, icl[B_]]),
                   ngenes=float(ng_all[rows[i]]/ngmed[A_]) if ngmed[A_] else np.nan, nearest=bool(nearest[A_] == B_))
        if rec:
            if arch != 'all':
                row.update(rec_true=rec[arch][0][i], rec_placebo=rec[arch][1][i])
            else:
                for a in models:
                    row[f'rec_true_{a}'] = rec[a][0][i]
                    row[f'rec_placebo_{a}'] = rec[a][1][i]
        out.append(row)
    ref_model = models[1] if len(models) > 1 else models[0]
    for i in np.where(shared)[0]:
        add(i, int(y[i]), int(Bm[ref_model][i]), 'shared', 'all')
    pairs = collections.Counter()
    for a in models:
        oth = [b for b in models if b != a]
        for i in np.where(err[a] & np.logical_and.reduce([~err[b] for b in oth]))[0]:
            add(i, int(y[i]), int(Bm[a][i]), 'only', a)
            pairs[(int(y[i]), int(Bm[a][i]))] += 1
    for i in np.where(shared)[0]:
        pairs[(int(y[i]), int(Bm[ref_model][i]))] += 1
    rng = np.random.default_rng(seed)
    for (A_, B_), _ in pairs.items():
        cand = np.where(allc & (y == A_))[0]
        for i in rng.choice(cand, min(len(cand), controls), replace=False) if len(cand) else []:
            add(i, A_, B_, 'control', 'all')
    return pd.DataFrame(out)


def redirect_shared(redirect, models, seeds=SEED_STATES):
    """redirect[model] = list of redirect.tilt arrays per seed -> specific correction on shared vs one-model errors
    (errors by the seed-majority vote), per model and seed"""
    err, MJ, Z = {}, {}, {}
    for a in models:
        zs = redirect[a]
        r, y = zs[0]['rows'], zs[0]['labels']
        for z in zs:
            assert np.array_equal(z['rows'], r)
        mj = majority(np.stack([z['primary_base'] for z in zs]))
        err[a], MJ[a], Z[a] = mj != y, mj, (zs, r, y)
    shared = np.logical_and.reduce([err[a] for a in models])
    for a, b in zip(models[:-1], models[1:]):
        shared &= MJ[a] == MJ[b]
    out = []
    for a in models:
        only = err[a] & np.logical_and.reduce([~err[b] for b in models if b != a])
        zs, r, y = Z[a]
        for s, z in zip(seeds, zs):
            prim = str(z['primary'])
            e = z['idx_true']
            ok = z[f'all_true_{prim}'] == y[e]
            pl = dict(zip(z['idx_placebo'].tolist(), (z[f'all_placebo_{prim}'] == y[z['idx_placebo']]).tolist()))
            for g, m in (('shared', shared), ('only', only)):
                sel = m[e]
                pv = [pl[i] for i in e[sel].tolist() if i in pl]
                out.append(dict(model=a, seed=s, group=g, cells=int(sel.sum()), true_rate=float(ok[sel].mean()) if sel.any() else np.nan,
                                placebo_rate=float(np.mean(pv)) if pv else np.nan))
    df = pd.DataFrame(out)
    df['specific'] = df.true_rate-df.placebo_rate
    return df


def run(R, data, split, models, seeds=(42, 43, 44), weights=None):
    """all cross-model tables of one dataset and split -> <result root>/<split>/compare/*.csv"""
    from . import adapters
    from ._utils import write_json
    weights = weights or {}
    states = ['pretrained']+[f'seed{s}' for s in seeds]
    seeds_ = tuple(f'seed{s}' for s in seeds)
    att = {a: {st: R.arrays('attention', a, st, split) for st in states} for a in models}
    tr = {a: {st: R.arrays('trace', a, st, split) for st in seeds_} for a in models}
    rd = {a: [R.arrays('redirect', a, st, split) for st in seeds_] for a in models}
    refs = {a: {st: R.arrays('reference', a, st) for st in states} for a in models}
    inp = R.arrays('inputs', split=split)
    out = R.root/split/'compare'
    out.mkdir(parents=True, exist_ok=True)
    rows, y, pred = predictions(att, models, seeds_)
    agreement(pred, y, models).to_csv(out/'agreement.csv', index=False)
    pairwise_agreement(pred, models).to_csv(out/'pairwise_agreement.csv', index=False)
    error_fate(pred, y, models).to_csv(out/'error_fate.csv', index=False)
    shared_votes(pred, y, rows, tr, models, seeds_).to_csv(out/'shared_votes.csv', index=False)
    representations(refs, models, tuple(states)).to_csv(out/'representations.csv', index=False)
    pm = panel_maps(data, [adapters.get(a, weights.get(a)) for a in models])
    attention_patterns(refs, pm, models, tuple(states)).to_csv(out/'attention_patterns.csv', index=False)
    if inp is not None:
        marker_recovery(refs, pm, inp, models).to_csv(out/'marker_recovery.csv', index=False)
        shared_profile(data, pred, y, rows, inp, rd, models, split).to_csv(out/'shared_profile.csv.gz', index=False)
    redirect_shared(rd, models, seeds_).to_csv(out/'redirect_shared.csv', index=False)
    pd.DataFrame(dict(row=rows, label=y, **{f'{s}_{a}': p for (s, a), p in pred.items()})).to_csv(out/'predictions.csv.gz', index=False)
    write_json(out/'DONE.json', dict(models=list(models), seeds=list(seeds_), split=split))
    return out

"""Section 3.5: redirecting attention alone, without changing parameters or inputs.  All evaluation cells, FP32.

Primary readout: the trained classifier for fine-tuned states, the linear readout for pretrained states.
  errors   primary prediction B != true class A;  correct: primary prediction == true class
Tilt (hooks, alpha = 1, every layer): for each selected head, score to a known gene key k += log(T_k + EPS) -
log(a_k + EPS); T = the head's typical pattern of the target class (Reference).  Conditions:
  all_true / all_placebo / all_own   all heads; target = A (errors) / a random training class other than A and B
                                     (errors; drawn once per cell, seed = row index) / own class (correct cells)
  top_true / top_placebo / top_own   the 10 heads with the largest single-removal effect (ablate.attention); same targets
Manipulation check (all_true): per cell, mean over layers and heads of the correlation between log received attention
and log target pattern, before and after the tilt.
summarize(rd) -> specific correction = share recovered to A under the tilt to A minus under the placebo tilt."""
import time

import numpy as np
import torch

from . import hooks
from .reference import Linear, readouts

K_TOP = 10


def tilt(model, data, ref, att, split='test', top=True, alpha=1.0, batch_size=None, cells=None, verbose=True):
    """att: output arrays of ablate.attention() (its head effects select the top heads; layers=False -> top=False)"""
    t0 = time.time()
    ad, device = model.adapter, model.device
    bs = batch_size or ad.batch['trace']
    lin = Linear(ref, device)
    ctl = hooks.install(model)
    ft = model.finetuned
    nl, H = model.n_layers, model.n_heads
    prim = 'own' if ft else 'lin'
    classes = ref['classes']
    cpos = {int(c): i for i, c in enumerate(classes)}
    look = torch.as_tensor(ref['gene_lookup'], device=device)
    known = torch.as_tensor(ref['known'], device=device)
    typ = torch.as_tensor(ref['typical'], device=device)                            # (nl, H, C, G) fp16
    rows, y = att['rows'], att['labels']
    pred = att[f'{prim}_base']
    top = top and f'{prim}_head' in att
    sel_top = []
    if top:
        effect = (att[f'{prim}_head'] != pred[None, None]).mean(-1)
        flat = sorted(((l, h) for l in range(nl) for h in range(H)), key=lambda x: (-effect[x], x))
        sel_top = flat[:K_TOP]
    topmask = torch.zeros(nl, H, dtype=torch.bool, device=device)
    for l, h in sel_top:
        topmask[l, h] = True
    err = np.where((pred != y) & np.isin(y, classes))[0]
    cor = np.where((pred == y) & np.isin(y, classes))[0]
    placebo = np.full(len(rows), -1)
    for i in err:
        opts = [c for c in classes if c != y[i] and c != pred[i]]
        placebo[i] = np.random.default_rng(int(rows[i])).choice(opts) if opts else -1
    groups = {'true': (err, y), 'placebo': (err[placebo[err] >= 0], placebo), 'own': (cor, y)}
    if cells:
        groups = {k: (v[0][:cells], v[1]) for k, v in groups.items()}
    length = data.arrays(ad)['length']
    res, manip = {}, {}
    with torch.no_grad():
        for g, (idx, target) in groups.items():
            for hs in (('all', 'top') if top else ('all',)):
                name = f'{hs}_{g}'
                res[name] = {n: np.full(len(idx), -1, np.int16) for n in (['lin', 'own'] if ft else ['lin'])}
                if name == 'all_true':
                    manip = dict(before=np.zeros(len(idx), np.float32), after=np.zeros(len(idx), np.float32))
                sub = idx[np.argsort(length[rows[idx]], kind='stable')]
                back = {int(i): j for j, i in enumerate(idx)}
                for s in range(0, len(sub), bs):
                    b = sub[s:s+bs]
                    ids, pad, vals = model.batch(data, rows[b])
                    gm = ad.gene_mask(ids, pad)
                    gi = torch.where(gm, look[ids], 0)
                    kn = known[gi] & gm
                    tc = torch.as_tensor([cpos[int(target[i])] for i in b], device=device)
                    ctl.reset()
                    ctl.set_batch(pad, gm)
                    if name == 'all_true':
                        ctl.record = set(range(nl))
                    for l in range(nl):
                        T = typ[l][:, tc].permute(1, 0, 2).float()
                        T = T.gather(2, gi[:, None, :].expand(-1, H, -1))
                        hm = torch.ones(H, dtype=torch.bool, device=device) if hs == 'all' else topmask[l]
                        if hm.any():
                            ctl.tilt[l] = (hm, T, kn, alpha)
                    logits, rep = model.forward(ids, pad, vals)
                    j = [back[int(i)] for i in b]
                    for n, (p, _) in readouts(logits, rep, lin, ft).items():
                        res[name][n][j] = p.cpu().numpy()
                    if name == 'all_true':
                        bef = torch.stack([ctl.manip[l][0].mean(1) for l in range(nl)], 1).mean(1)
                        aft = torch.stack([ctl.manip[l][1].mean(1) for l in range(nl)], 1).mean(1)
                        manip['before'][j] = bef.cpu().numpy()
                        manip['after'][j] = aft.cpu().numpy()
                if verbose:
                    print(model.name, data.name, model.state, name, len(idx), f'{time.time()-t0:.0f}s', flush=True)
    ctl.reset()
    out = dict(rows=rows, labels=y, primary=prim, primary_base=pred, top=np.array(sel_top), placebo=placebo,
               **{f'idx_{g}': v[0] for g, v in groups.items()},
               **{f'{name}_{n}': v for name, d in res.items() for n, v in d.items()},
               manip_before=manip['before'], manip_after=manip['after'])
    summ = {name: float((d[prim] == y[groups[name.split('_', 1)[1]][0]]).mean()) if len(d[prim]) else None
            for name, d in res.items()}
    return out, dict(model=model.name, dataset=data.name, split=split, state=model.state, cells=int(len(rows)), errors=int(len(err)),
                     correct=int(len(cor)), primary=prim, true_class_rate=summ, manip_before=float(manip['before'].mean()),
                     manip_after=float(manip['after'].mean()), seconds=time.time()-t0)


def summarize(rd, groups=None, heads='all'):
    """specific correction on errors: share predicted as A under the tilt to A minus under the placebo tilt.
    groups: optional {name: boolean mask over rd['idx_true']} to split the errors (e.g. inherited, input favour)"""
    prim = str(rd['primary'])
    y = rd['labels']
    e = rd['idx_true']
    resc = rd[f'{heads}_true_{prim}'] == y[e]
    pl_idx = rd['idx_placebo']
    plmap = dict(zip(pl_idx.tolist(), (rd[f'{heads}_placebo_{prim}'] == y[pl_idx]).tolist()))
    out = []
    for g, m in ({'all': np.ones(len(e), bool)} | (groups or {})).items():
        sel = e[m]
        pv = [plmap[i] for i in sel.tolist() if i in plmap]
        tr = float(resc[m].mean()) if m.any() else np.nan
        pr = float(np.mean(pv)) if pv else np.nan
        out.append(dict(group=g, cells=int(m.sum()), true_rate=tr, placebo_rate=pr, specific=tr-pr))
    collateral = None
    if f'{heads}_own_{prim}' in rd:
        c = rd['idx_own']
        collateral = float((rd[f'{heads}_own_{prim}'] != y[c]).mean()) if len(c) else np.nan
    return out, collateral

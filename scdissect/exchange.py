"""Section 3.2: where the convergence of head outputs comes from.

decompose(pre, ft, data)   at every layer, head outputs from the layer input of model a, Q/K of model b and V/O of model c
                           (each pretrained 0 or fine-tuned 1); C(a,b,c) = head similarity (CKA) and cell-type share (R2).
                           Main effect of a part = mean over the four combinations of the other two parts of
                           C(part=1) - C(part=0); only_<part> = C(only this part = 1) - C(0,0,0); total = C(1,1,1) - C(0,0,0).
hybrid(pre, ft, data, group)  whole-model hybrids: parameter groups from the pretrained (0) or fine-tuned (1) model; every
                           layer is then measured with its PRETRAINED Q/K and V/O on the hybrid's layer input, so the
                           measurement depends only on the embedding and the preceding layers.
  group 'comp'   E, A, M in {0,1}: embedding / all attention sublayers / all MLP sublayers                     (8)
        'split'  B, Q, V, L in {0,1}: background (emb + MLP) / Q/K / V+O / LN of all attention sublayers      (16)
                 plus vonly (all fine-tuned except O) and oonly (all fine-tuned except V)                       (2)
        'depth'  none, all, prefix_k = emb + layers 1..k, single_j = layer j only"""
import itertools
import time

import numpy as np
import torch

from . import hooks
from .measure import design, eval_cells, explained, head_cka, head_outputs

COMBOS = list(itertools.product((0, 1), repeat=3))


def effects(Cv):
    out = {'total': Cv[(1, 1, 1)]-Cv[(0, 0, 0)]}
    for p, name in enumerate(('input', 'qk', 'vo')):
        out[name] = float(np.mean([Cv[c]-Cv[c[:p]+(0,)+c[p+1:]] for c in COMBOS if c[p] == 1]))
        one = tuple(1 if j == p else 0 for j in range(3))
        out['only_'+name] = Cv[one]-Cv[(0, 0, 0)]
    out['interaction'] = out['total']-out['input']-out['qk']-out['vo']
    return out


def decompose(pre, ft, data, split='test', cells=None, batch_size=None, verbose=True):
    t0 = time.time()
    ad, device = ft.adapter, ft.device
    bs = batch_size or ad.batch['measure']
    order = eval_cells(ft, data, split, cells)
    A = {0: pre.attention(), 1: ft.attention()}
    nl, H, E = ft.n_layers, ft.n_heads, ft.hidden
    buf = {(l, c): np.zeros((len(order), H, E), dtype=np.float16) for l in range(nl) for c in COMBOS}
    for s in range(0, len(order), bs):
        rows = order[s:s+bs]
        ids, pad, vals = ft.batch(data, rows)
        genes = ad.gene_mask(ids, pad)
        xs = {side: hooks.layer_inputs(m, ids, pad, vals)[2] for side, m in ((0, pre), (1, ft))}
        with torch.no_grad():
            for l in range(nl):
                for c in COMBOS:
                    x = xs[c[0]][l]
                    o, _ = head_outputs(ad, A[c[1]][l], A[c[2]][l], x, x, pad, genes)
                    buf[l, c][s:s+len(rows)] = o.cpu().numpy().astype(np.float16)
    Zl = design(data.labels[order])
    layers = []
    for l in range(nl):
        Cv = {c: head_cka(buf[l, c].astype(np.float32), device)[0] for c in COMBOS}
        Rv = {c: float(explained(buf[l, c].astype(np.float32), Zl, device).mean()) for c in COMBOS}
        layers.append(dict(layer=l+1, cka={''.join(map(str, c)): v for c, v in Cv.items()}, **effects(Cv),
                           label_r2={''.join(map(str, c)): v for c, v in Rv.items()}, label_r2_effects=effects(Rv)))
        for c in COMBOS:
            del buf[l, c]
        if verbose:
            print(ft.name, data.name, ft.state, 'layer', l+1, {k: round(v, 4) for k, v in layers[-1].items() if isinstance(v, float)}, flush=True)
    return dict(model=ft.name, dataset=data.name, split=split, state=ft.state, cells=int(len(order)), layers=layers,
                seconds=time.time()-t0)


def configs(group, nl):
    L = range(nl)
    att = lambda: [f'{p}{i}' for i in L for p in ('qk', 'v', 'o', 'ln')]
    mlp = lambda: [f'mlp{i}' for i in L]
    out = {}
    if group == 'comp':
        for e, a, m in itertools.product((0, 1), repeat=3):
            out[f'comp_{e}{a}{m}'] = (['emb'] if e else [])+(att() if a else [])+(mlp() if m else [])
    elif group == 'split':
        for b, q, v, l in itertools.product((0, 1), repeat=4):
            sel = (['emb']+mlp() if b else [])
            sel += [f'qk{i}' for i in L] if q else []
            sel += [f'{p}{i}' for i in L for p in ('v', 'o')] if v else []
            sel += [f'ln{i}' for i in L] if l else []
            out[f'split_{b}{q}{v}{l}'] = sel
        everything = ['emb']+mlp()+att()
        out['vonly'] = [x for x in everything if not x.startswith('o')]
        out['oonly'] = [x for x in everything if not (x.startswith('v') and x[1:].isdigit())]
    elif group == 'depth':
        out['none'], out['all'] = [], ['emb']+att()+mlp()
        for k in range(nl-1):
            out[f'prefix_{k}'] = ['emb']+[f'{p}{i}' for i in range(k) for p in ('qk', 'v', 'o', 'ln', 'mlp')]
        for j in range(1, nl):
            out[f'single_{j}'] = [f'{p}{j-1}' for p in ('qk', 'v', 'o', 'ln', 'mlp')]
    else:
        raise ValueError(group)
    return out


def _states(pre, ft):
    """(pretrained state with the fine-tuned classifier, fine-tuned state, parameter groups); checks that the groups
    cover every parameter upstream of the measured layers"""
    ad = ft.adapter
    ft_state, pre_state = ft.state_copy(), pre.state_copy()
    for k in pre_state:                                      # classifier heads are not upstream of anything
        if k.startswith(ad.head_prefixes):
            pre_state[k] = ft_state[k]
    P = ad.parts(ft.module)
    covered = {k for v in P.values() for k, _ in v}
    upstream = {k for k in pre_state if not k.startswith(ad.head_prefixes+ad.final_prefixes)}
    assert covered == upstream, f'parameter groups do not cover the model: {sorted(covered ^ upstream)[:10]}'
    return pre_state, ft_state, P


def hybrid(pre, ft, data, group, split='test', cells=None, batch_size=None, done=None, on_config=None, verbose=True):
    """pre: pretrained model (supplies the measured layers' Q/K/V/O); ft: fine-tuned model, whose module is loaded with
    each hybrid state in turn (restored to the fine-tuned state at the end).  done / on_config allow resuming."""
    t0 = time.time()
    ad, device = ft.adapter, ft.device
    bs = batch_size or ad.batch['measure']
    pre_state, ft_state, P = _states(pre, ft)
    A = pre.attention()
    nl, H, E = ft.n_layers, ft.n_heads, ft.hidden
    order = eval_cells(ft, data, split, cells)
    Zl = design(data.labels[order])
    done = done or {'configs': {}, 'configs_r2': {}}
    try:
        for name, sel in configs(group, nl).items():
            if name in done['configs']:
                continue
            ft.module.load_state_dict(hooks.mixed_state(pre_state, ft_state, P, sel), strict=True)
            ft.module.eval()
            buf = [np.zeros((len(order), H, E), dtype=np.float16) for _ in range(nl)]
            for s in range(0, len(order), bs):
                rows = order[s:s+bs]
                ids, pad, vals = ft.batch(data, rows)
                genes = ad.gene_mask(ids, pad)
                xs = hooks.layer_inputs(ft, ids, pad, vals)[2]
                with torch.no_grad():
                    for l in range(nl):
                        o, _ = head_outputs(ad, A[l], A[l], xs[l], xs[l], pad, genes)
                        buf[l][s:s+len(rows)] = o.cpu().numpy().astype(np.float16)
            done['configs'][name] = [head_cka(buf[l].astype(np.float32), device)[0] for l in range(nl)]
            done['configs_r2'][name] = [float(explained(buf[l].astype(np.float32), Zl, device).mean()) for l in range(nl)]
            del buf
            if on_config:
                on_config(done)
            if verbose:
                print(ft.name, data.name, ft.state, group, name, np.round(done['configs'][name], 4).tolist(), f'{time.time()-t0:.0f}s', flush=True)
    finally:
        ft.module.load_state_dict(ft_state, strict=True)
        ft.module.eval()
    return dict(model=ft.name, dataset=data.name, split=split, state=ft.state, group=group, cells=int(len(order)), layers=nl,
                configs=done['configs'], configs_r2=done['configs_r2'],
                definitions=configs(group, nl) if group != 'depth' else None, seconds=time.time()-t0)

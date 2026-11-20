"""Section 3.3: what the models depend on.  All evaluation cells, FP32.

attention(model, data, ref)   per cell the predicted class under
    base          no intervention (native path)
    uniform_all   every layer: each query attends equally to the gene keys of its cell
    uniform_layer layer l only (other layers native), computed on the cached input of layer l
    head          head h of layer l removed (its columns of the output projection set to 0, output bias kept)
  readouts: 'lin' (linear readout of the Reference, all states) and 'own' (trained classifier, fine-tuned states)
head_groups(model, data, ref, att)   ten heads removed together: top_effect (largest single-removal effect),
    top_marker (highest marker attention), bottom_effect, random_k (k = 0..19) and same_effect_k / same_marker_k (each
    member replaced by another head of the same layer that is not in the set, k = 0..19)
revert(ft, pre, data)   parameter groups of all layers reverted to their pretrained values at inference, readout = the
    fine-tuned classifier: none, qk, vo, ln, attn (= qk+vo+ln), mlp, emb"""
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from . import hooks
from ._utils import length_sorted
from .reference import Linear, readouts, second_classes

K_GROUP, DRAWS = 10, 20
REVERT = {'none': [], 'qk': ['qk'], 'vo': ['v', 'o'], 'ln': ['ln'], 'attn': ['qk', 'v', 'o', 'ln'], 'mlp': ['mlp'], 'emb': ['emb']}


def eval_rows(model, data, split='test', cells=None):
    rows = data[split]
    if cells:
        rows = np.random.default_rng(0).choice(rows, min(cells, len(rows)), replace=False)
    return length_sorted(data.arrays(model.adapter)['length'], rows)


def attention(model, data, ref, split='test', layers=True, cells=None, batch_size=None, verbose=True):
    """layers=False: only base and uniform_all (fast)"""
    t0 = time.time()
    ad, device = model.adapter, model.device
    bs = batch_size or ad.batch['intervene']
    lin = Linear(ref, device)
    ctl = hooks.install(model)
    ft = model.finetuned
    nl, H = model.n_layers, model.n_heads
    rows = eval_rows(model, data, split, cells)
    N = len(rows)
    names = ['lin']+(['own'] if ft else [])
    res = {n: dict(base=np.zeros(N, np.int16), margin=np.zeros(N, np.float32), second=np.zeros(N, np.int16),
                   uniform_all=np.zeros(N, np.int16),
                   **(dict(uniform_layer=np.zeros((nl, N), np.int16), head=np.zeros((nl, H, N), np.int16)) if layers else {}))
           for n in names}
    checks = dict(suffix_max=0.0, custom_max=0.0)

    def put(key, idx, logits, rep, sl):
        for n, (p, m) in readouts(logits, rep, lin, ft).items():
            arr = res[n][key]
            if idx is None:
                arr[sl] = p.cpu().numpy()
            else:
                arr[idx][sl] = p.cpu().numpy()
            if key == 'base':
                res[n]['margin'][sl] = m.cpu().numpy()

    with torch.no_grad():
        for s in range(0, N, bs):
            r = rows[s:s+bs]
            sl = slice(s, s+len(r))
            ids, pad, vals = model.batch(data, r)
            gm = ad.gene_mask(ids, pad)
            ctl.reset()
            ctl.set_batch(pad, gm)
            rec = hooks.Inputs(model)
            logits, rep = model.forward(ids, pad, vals)
            rec.close()
            xs = {l: rec.h[l] for l in range(nl)}                  # layer inputs (= attention inputs for post-norm models)
            put('base', None, logits, rep, sl)
            for n, p in second_classes(logits, rep, lin, ft).items():
                res[n]['second'][sl] = p.cpu().numpy()
            scale = rep.abs().max()
            if s == 0:
                for l in (range(nl) if layers else []):
                    with hooks.suffix(model, l, xs[l]):
                        _, r2 = model.forward(ids, pad, vals)
                    checks['suffix_max'] = max(checks['suffix_max'], float((r2-rep).abs().max()/scale))
                ctl.record = set(range(nl))
                ctl.set_batch(pad, gm)
                _, r2 = model.forward(ids, pad, vals)
                ctl.reset()
                ctl.set_batch(pad, gm)
                checks['custom_max'] = float((r2-rep).abs().max()/scale)
                checks['suffix_checked'] = bool(layers)
                assert checks['suffix_max'] < 1e-5 and checks['custom_max'] < 1e-4, checks
            ctl.uniform = set(range(nl))
            put('uniform_all', None, *model.forward(ids, pad, vals), sl)
            ctl.reset()
            ctl.set_batch(pad, gm)
            for l in (range(nl) if layers else []):
                with hooks.suffix(model, l, xs[l]):
                    ctl.uniform = {l}
                    put('uniform_layer', l, *model.forward(ids, pad, vals), sl)
                    ctl.uniform = set()
                    for h in range(H):
                        with hooks.zero_heads(model, [(l, h)]):
                            lg, rp = model.forward(ids, pad, vals)
                        for n, (p, _) in readouts(lg, rp, lin, ft).items():
                            res[n]['head'][l, h, sl] = p.cpu().numpy()
            if verbose and s//bs % 50 == 0:
                print(model.name, data.name, model.state, f'{s+len(r)}/{N}', f'{time.time()-t0:.0f}s', flush=True)
    ctl.reset()
    out = dict(rows=rows, labels=data.labels[rows])
    for n in names:
        for k, v in res[n].items():
            out[f'{n}_{k}'] = v
    y = data.labels[rows]
    summ = {n: dict(base_acc=float((res[n]['base'] == y).mean()), uniform_all_acc=float((res[n]['uniform_all'] == y).mean()),
                    head_change_mean=float((res[n]['head'] != res[n]['base'][None, None]).mean()) if layers else None) for n in names}
    return out, dict(model=model.name, dataset=data.name, split=split, state=model.state, cells=int(N), checks=checks,
                     summary=summ, seconds=time.time()-t0)


def _same_layer(sel, H, rng):
    sel = [tuple(x) for x in sel]
    out = []
    for l, h in sel:
        options = [g for g in range(H) if (l, g) not in sel and (l, g) not in out]
        if not options:                       # more than half of the layer's heads are in the set
            return None
        out.append((l, int(rng.choice(options))))
    return out


def head_sets(effect, marker_enrichment, seed, k=K_GROUP, draws=DRAWS):
    nl, H = effect.shape
    flat = [(l, h) for l in range(nl) for h in range(H)]
    k = max(1, min(k, len(flat)//2))                       # small models: at most half of all heads per set
    order = sorted(flat, key=lambda x: (-effect[x], x))
    menr = np.nan_to_num(marker_enrichment, nan=-np.inf)
    morder = sorted(flat, key=lambda x: (-menr[x], x))
    rng = np.random.default_rng(seed)
    sets = {'top_effect': order[:k], 'top_marker': morder[:k], 'bottom_effect': order[-k:]}
    unavailable = set()
    for j in range(draws):
        sets[f'random_{j}'] = [flat[i] for i in rng.choice(len(flat), k, replace=False)]
        for name, base_set in (('effect', sets['top_effect']), ('marker', sets['top_marker'])):
            alt = _same_layer(base_set, H, rng)
            if alt is None:
                unavailable.add(name)
            else:
                sets[f'same_{name}_{j}'] = alt
    return sets, unavailable


def head_groups(model, data, ref, att, split='test', batch_size=None, verbose=True):
    """att: output arrays of attention() for the same model, split and cells (fine-tuned models)"""
    t0 = time.time()
    ad, device = model.adapter, model.device
    bs = batch_size or ad.batch['intervene']
    assert model.finetuned, 'head groups are defined for fine-tuned models (own classifier)'
    lin = Linear(ref, device)
    hooks.cache_weights(model)
    rows = att['rows']
    effect = (att['own_head'] != att['own_base'][None, None]).mean(-1)
    sets, unavailable = head_sets(effect, ref['marker_enrichment'], model.seed)
    N = len(rows)
    pred = {n: {name: np.zeros(N, np.int16) for name in sets} for n in ('lin', 'own')}
    with torch.no_grad():
        for s in range(0, N, bs):
            r = rows[s:s+bs]
            sl = slice(s, s+len(r))
            ids, pad, vals = model.batch(data, r)
            rec = hooks.Inputs(model)
            logits, rep = model.forward(ids, pad, vals)
            rec.close()
            if s == 0:
                base = readouts(logits, rep, lin, True)
                assert np.array_equal(base['own'][0].cpu().numpy(), att['own_base'][sl])
            for name, sel in sets.items():
                l0 = min(l for l, _ in sel)
                with hooks.zero_heads(model, sel), hooks.suffix(model, l0, rec.h[l0]):
                    lg, rp = model.forward(ids, pad, vals)
                for n, (p, _) in readouts(lg, rp, lin, True).items():
                    pred[n][name][sl] = p.cpu().numpy()
            if verbose and s//bs % 100 == 0:
                print(model.name, data.name, model.state, f'{s+len(r)}/{N}', f'{time.time()-t0:.0f}s', flush=True)
    out = dict(rows=rows, set_names=np.array(list(sets)), sets=np.array([sets[k] for k in sets]))
    for n in pred:
        for name, v in pred[n].items():
            out[f'{n}_{name}'] = v
    return out, dict(model=model.name, dataset=data.name, split=split, state=model.state, cells=int(N),
                     sets={k: [list(map(int, x)) for x in v] for k, v in sets.items()},
                     same_layer_unavailable=sorted(unavailable), seconds=time.time()-t0)


def revert(ft, pre, data, split='test', att=None, cells=None, batch_size=None, verbose=True):
    """att: optional output of attention() for the same cells; the unchanged model must agree with it on >= 99.9%"""
    t0 = time.time()
    ad = ft.adapter
    bs = batch_size or ad.batch['intervene']
    ft_state, pre_state = ft.state_copy(), pre.state_copy()
    P = ad.parts(ft.module)
    rows = eval_rows(ft, data, split, cells)
    y = data.labels[rows]
    classes = data.train_classes
    pred = {}
    try:
        for name, groups in REVERT.items():
            st = {k: v.clone() for k, v in ft_state.items()}
            for g in groups:
                for part in [p for p in P if p == g or (p.startswith(g) and p[len(g):].isdigit())]:
                    for key, rws in P[part]:
                        if rws is None:
                            st[key] = pre_state[key].clone()
                        else:
                            st[key][rws] = pre_state[key][rws]
            ft.module.load_state_dict(st, strict=True)
            ft.module.eval()
            p = np.zeros(len(rows), np.int16)
            with torch.no_grad():
                for s in range(0, len(rows), bs):
                    r = rows[s:s+bs]
                    logits, _ = ft.forward(*ft.batch(data, r))
                    p[s:s+len(r)] = logits.argmax(-1).cpu().numpy()
            pred[name] = p
            if verbose:
                print(ft.name, data.name, split, ft.state, name, f'{time.time()-t0:.0f}s', flush=True)
    finally:
        ft.module.load_state_dict(ft_state, strict=True)
        ft.module.eval()
    checks = {}
    if att is not None:
        assert np.array_equal(att['rows'], rows)
        agree = float((att['own_base'] == pred['none']).mean())
        checks['none_agreement_with_attention_base'] = agree
        assert agree >= 0.999, f'unchanged model differs from the attention() base: agreement {agree}'
    f1 = {k: float(f1_score(y, v, labels=classes, average='macro', zero_division=0)) for k, v in pred.items()}
    out = dict(rows=rows, labels=y, classes=classes, **{f'pred_{k}': v for k, v in pred.items()})
    return out, dict(model=ft.name, dataset=data.name, split=split, state=ft.state, cells=int(len(rows)), macro_f1=f1,
                     groups=REVERT, checks=checks, seconds=time.time()-t0)

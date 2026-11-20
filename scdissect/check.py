"""check_adapter: verify that a model adapter gives the analyses what they assume.  Run it once for every new model.

    sd.check_adapter('mymodel', data)        # data: a Dataset encoded for this model

Checks (each must hold to float32 rounding on real cells):
  native         the explicit FP32 attention built from the module's parameters reproduces the native forward pass
  decomposition  per layer, the sum of the gene-query-mean head outputs plus the output bias equals the gene mean of the
                 attention module's output
  suffix         running layers l.. on the cached input of layer l reproduces the readout representation
  parts          the parameter groups (emb, qk, v, o, ln, mlp) cover every parameter upstream of the readout exactly once
  restore        removing heads and swapping parameters leaves the model unchanged afterwards
  sensitivity    uniform attention in all layers changes the representation (the patch is really used)"""
import numpy as np
import torch

from . import hooks
from .exchange import _states
from .measure import check_layer
from .model import load


def check_adapter(name, data, weights=None, cells=8, split='test', device=None, verbose=True):
    model = load(name, data=data, weights=weights, device=device)
    ad = model.adapter
    arr = data.arrays(ad)
    rows = data[split][:cells]
    rows = rows[np.argsort(arr['length'][rows], kind='stable')]
    ids, pad, vals = model.batch(data, rows)
    genes = ad.gene_mask(ids, pad)
    res = {}
    with torch.no_grad():
        rec = hooks.Inputs(model, outputs=True)
        logits, rep = model.forward(ids, pad, vals)
        rec.close()
        xs, hs, outs = rec.x, rec.h, rec.out
        scale = rep.abs().max()
        ctl = hooks.install(model)
        ctl.reset()
        ctl.set_batch(pad, genes)
        ctl.record = set(range(model.n_layers))
        _, rep2 = model.forward(ids, pad, vals)
        res['native'] = float((rep2-rep).abs().max()/scale)
        ctl.reset()
        res['decomposition'] = max(check_layer(ad, att, xs[i], pad, genes, outs[i]) for i, att in enumerate(model.attention()))
        sfx = 0.0
        for l in range(model.n_layers):
            with hooks.suffix(model, l, hs[l]):
                _, r3 = model.forward(ids, pad, vals)
            sfx = max(sfx, float((r3-rep).abs().max()/scale))
        res['suffix'] = sfx
        before = model.state_copy()
        with hooks.zero_heads(model, [(0, 0), (model.n_layers-1, model.n_heads-1)]):
            model.forward(ids, pad, vals)
        st = model.state_copy()
        for k, v in model.module.state_dict().items():
            v.copy_(st[k])                         # parameter swap round trip
        ctl.set_batch(pad, genes)
        ctl.uniform = set(range(model.n_layers))
        _, r4 = model.forward(ids, pad, vals)
        ctl.reset()
        res['sensitivity'] = float((r4-rep).abs().max()/scale)
        after = model.state_copy()
        res['restore'] = max(float((before[k]-after[k]).abs().max()) for k in before)
    try:
        _states(model, model)
        res['parts'] = 'complete'
    except AssertionError as e:
        res['parts'] = str(e)
    ok = dict(native=res['native'] < 1e-4, decomposition=res['decomposition'] < 1e-4, suffix=res['suffix'] < 1e-5,
              parts=res['parts'] == 'complete', restore=res['restore'] == 0.0, sensitivity=res['sensitivity'] > 1e-3)
    if verbose:
        for k, v in res.items():
            print(f'{"OK " if ok[k] else "BAD"} {k}: {v}')
    return dict(values=res, ok=ok, passed=all(ok.values()), description=ad.describe(model.module))

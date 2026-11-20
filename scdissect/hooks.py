"""Runtime access to attention: record layer inputs, replace attention patterns, remove heads, swap parameters.

Low-level API (all analyses are built on it):

    sd.hooks.install(model)                      # once; the model runs natively until an intervention is switched on
    with sd.control(model, data_rows) as ctl ... # see control()

    ctl.uniform = {l, ...}                       every query of layer l attends equally to the gene keys of its cell
    ctl.tilt[l] = (head_mask, T, known, alpha)   per head: score to gene key k += alpha*(log(T_k+EPS) - log(a_k+EPS)),
                                                 a = attention key k receives (summed over gene queries; 1 = uniform),
                                                 T = target pattern in the same units, known = genes with a target
    ctl.record = {l, ...}; ctl.heads = {l, ...}  record received attention (B, H, L) and gene-query-mean head outputs
                                                 (B, H, D) in ctl.rec[l]
A layer that no switch mentions runs the original module (SDPA / native multi-head attention) unchanged.  A mentioned
layer runs an explicit FP32 softmax attention built from the module's own parameters."""
import math
from contextlib import contextmanager

import torch

from .adapters.base import key_mask

EPS = 1e-3


class Control:
    def __init__(self):
        self.reset()

    def reset(self):
        self.uniform = set()
        self.tilt = {}          # layer -> (head mask (H,) or (B, H) bool, target (B, H, L), known (B, L) bool, alpha)
        self.record = set()
        self.heads = set()
        self.rec = {}
        self.manip = {}         # layer -> (corr before, corr after) per (B, H), for tilted layers that are recorded
        self.calls = 0
        self.pad = self.genes = None

    def active(self, i):
        return i in self.uniform or i in self.tilt or i in self.record

    def set_batch(self, pad, genes):
        """must be called before every forward of a batch"""
        self.pad, self.genes = pad, genes
        self.rec, self.manip = {}, {}


def received(P, g):
    """P (B, H, L, L), g (B, L) float gene mask -> attention received per key summed over gene queries (B, H, L)"""
    return torch.einsum('bq,bhqk->bhk', g, P)


def pearson(x, y, m):
    """x, y (..., L), m (..., L) bool -> Pearson correlation over the masked positions"""
    m = m.float()
    n = m.sum(-1, keepdim=True).clamp(min=2)
    xc = (x-(x*m).sum(-1, keepdim=True)/n)*m
    yc = (y-(y*m).sum(-1, keepdim=True)/n)*m
    return (xc*yc).sum(-1)/((xc**2).sum(-1).sqrt()*(yc**2).sum(-1).sqrt()).clamp(min=1e-12)


def _custom(model, i, att, x):
    ad, ctl = model.adapter, model.control
    pad, genes = ctl.pad, ctl.genes
    g = genes.float()
    q, k = ad.qk(att, x)
    s = (q @ k.transpose(-1, -2))/math.sqrt(q.shape[-1])
    s = s.masked_fill(key_mask(pad, True) if ad.causal else pad[:, None, None, :], -torch.inf)
    P = s.softmax(-1)
    if i in ctl.tilt:
        hm, T, known, alpha = ctl.tilt[i]
        a = received(P, g)
        m = (known & genes).float()[:, None, :]
        delta = alpha*(torch.log(T+EPS)-torch.log(a+EPS))*m
        hm = hm.view(1, -1) if hm.dim() == 1 else hm
        delta = delta*hm[..., None].to(delta.dtype)
        P2 = (s+delta[:, :, None, :]).softmax(-1)
        if i in ctl.record:
            km = (known & genes)[:, None, :].expand_as(a)
            lt = torch.log(T+EPS)
            ctl.manip[i] = (pearson(torch.log(a+EPS), lt, km), pearson(torch.log(received(P2, g)+EPS), lt, km))
        P = P2
    if i in ctl.uniform:
        if ad.causal:                       # equal attention to the gene keys at or before the query; rows without one keep P
            allowed = (g[:, None, :]*torch.ones(g.shape[1], g.shape[1], device=g.device).tril()[None])     # (B, Lq, Lk)
            n = allowed.sum(-1, keepdim=True)
            U = torch.where(n > 0, allowed/n.clamp(min=1), torch.zeros_like(allowed))[:, None]
            P = torch.where((n > 0)[:, None], U.expand_as(P), P)
        else:
            P = (g/g.sum(1, keepdim=True))[:, None, None, :].expand_as(P)
    v = ad.v(att, x)
    ctx = P @ v                                                                      # (B, H, L, dh)
    if i in ctl.record:
        r = {'received': received(P, g)}
        if i in ctl.heads:
            W, _ = ad.out_proj(att)
            cm = (ctx*g[:, None, :, None]).sum(2)/g.sum(1)[:, None, None]
            r['heads'] = torch.einsum('bhd,hde->bhe', cm, W)
        ctl.rec[i] = r
    return ctx


def install(model):
    """patch every attention module of the model once (idempotent); returns model.control"""
    if model.control is not None:
        return model.control
    model.control = Control()
    cache_weights(model)
    for i, att in enumerate(model.attention()):
        def make(i, att):
            def attend(x):
                if not model.control.active(i):
                    return None
                model.control.calls += 1
                return _custom(model, i, att, x.float())
            return attend
        model.adapter.patch(att, make(i, att))
    return model.control


class Inputs:
    """records the attention-sublayer input of every layer during a forward pass (and optionally the output projection's
    output, for the head decomposition check)"""
    def __init__(self, model, outputs=False):
        self.x, self.h, self.out, self.handles = {}, {}, {}, []      # attention inputs, layer inputs, attention outputs
        ad = model.adapter
        for i, att in enumerate(model.attention()):
            self.handles.append(ad.hook_input(att, self._store(self.x, i)))
            self.handles.append(ad.hook_layer_input(model.module, i, self._store(self.h, i)))
            if outputs:
                self.handles.append(ad.hook_output(att, self._store(self.out, i)))

    @staticmethod
    def _store(d, i):
        def f(t):
            d[i] = t
        return f

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def layer_inputs(model, ids, pad, vals, outputs=False):
    """one forward pass -> (logits, representation, {layer: input}, {layer: output} or None)"""
    rec = Inputs(model, outputs)
    try:
        with torch.no_grad():
            logits, rep = model.forward(ids, pad, vals)
    finally:
        rec.close()
    return logits, rep, rec.x, (rec.out if outputs else None)


@contextmanager
def suffix(model, l, x):
    """run only layers l, l+1, ... (0-based); layer l receives the cached LAYER input x (Inputs.h)"""
    lst = model.layers()
    saved = [lst[j] for j in range(l)]
    if l:
        stub = model.adapter.stub(model.module, x)
        for j in range(l):
            lst[j] = stub
    try:
        yield
    finally:
        for j in range(l):
            lst[j] = saved[j]


_OW = {}


def cache_weights(model):
    """output-projection weights and head size per layer; must be called while no layer is stubbed (before suffix)"""
    ad = model.adapter
    _OW[id(model.module)] = [(ad.out_linear(a).weight, ad.heads(a)[1], ad.out_axis) for a in model.attention()]


@contextmanager
def zero_heads(model, heads):
    """heads: iterable of (layer, head); their columns of the output projection are set to 0 (output bias kept) and
    restored afterwards"""
    if id(model.module) not in _OW:
        cache_weights(model)
    saved = []
    with torch.no_grad():
        for l, h in heads:
            w, dh, ax = _OW[id(model.module)][l]
            view = w[:, h*dh:(h+1)*dh] if ax == 1 else w[h*dh:(h+1)*dh]
            saved.append((view, view.clone()))
            view.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for view, v in saved:
                view.copy_(v)


def mixed_state(base_state, other_state, parts, selected):
    """copy of base_state with the parameter groups in `selected` taken from other_state (row slices respected)"""
    st = {k: v.clone() for k, v in base_state.items()}
    for name in selected:
        for key, rows in parts[name]:
            if rows is None:
                st[key] = other_state[key].clone()
            else:
                st[key][rows] = other_state[key][rows]
    return st


@contextmanager
def control(model, pad=None, genes=None):
    """install (once), reset the switches, optionally set the batch; switches are cleared on exit"""
    ctl = install(model)
    ctl.reset()
    if pad is not None:
        ctl.set_batch(pad, genes)
    try:
        yield ctl
    finally:
        ctl.reset()

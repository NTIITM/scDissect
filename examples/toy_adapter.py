"""A complete adapter for a small transformer, as a template for adding a model to scdissect (docs/adding_a_model.md).

The toy model embeds gene tokens, adds a linear embedding of log1p expression, runs a torch nn.TransformerEncoder and
classifies from the CLS token.  Its "pretrained" weights are a fixed random initialisation, so the file also serves the
CPU test suite.  To use your own model, copy this file, replace build() with loading your weights, and keep the
methods' contracts (see scdissect/adapters/base.py).  Register it with @register and list the file under `plugins:` in
the configuration (or import it before calling the Python API)."""
import numpy as np
import torch
from torch import nn

from scdissect.adapters.base import Adapter, register, split_heads

PAD, CLS = 0, 1


class ToyModel(nn.Module):
    def __init__(self, n_genes, n_classes, d=32, heads=4, layers=2):
        super().__init__()
        self.emb = nn.Embedding(n_genes+2, d, padding_idx=PAD)
        self.val = nn.Linear(1, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2*d, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, n_classes)

    def forward(self, ids, pad, vals):
        h = self.encoder(self.emb(ids)+self.val(vals[..., None]), src_key_padding_mask=pad)
        return self.head(h[:, 0]), h[:, 0]


class _Stub(nn.Module):
    def __init__(self, first, x):
        super().__init__()
        self.self_attn = first.self_attn            # nn.TransformerEncoder inspects layers[0].self_attn
        self.x = x

    def forward(self, *a, **k):
        return self.x


@register
class Toy(Adapter):
    name = 'toy'
    prefix = 'toy'
    value_arrays = ('toy_vals',)
    special_positions = 1
    readout = 'final CLS token'
    batch = dict(train_micro=16, eval=64, measure=32, intervene=32, trace=32, reference=64)
    n_genes, width, n_heads, n_layers, backbone_seed = 200, 32, 4, 2, 1234

    # ---- genes: this model knows the symbols G0 .. G<n_genes-1>
    def gene_mapper(self):
        return lambda var_id, symbol: str(symbol) if str(symbol).startswith('G') and str(symbol)[1:].isdigit() \
            and int(str(symbol)[1:]) < self.n_genes else None

    def panel_context(self, keys):
        return dict(tok=np.array([int(k[1:])+2 for k in keys], dtype=np.int64))

    def allocate(self, N, maxlen):
        return {'toy_ids': ((N, maxlen), np.int32, PAD), 'toy_vals': ((N, maxlen), np.float32, 0.0)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        n = len(cols)
        arrays['toy_ids'][c, 0] = CLS
        arrays['toy_ids'][c, 1:n+1] = ctx['tok'][cols]
        arrays['toy_vals'][c, 1:n+1] = np.log1p(vals)
        return n+1

    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['toy_ids'][rows, :L]).astype(np.int64), device=device)
        vals = torch.as_tensor(np.asarray(arrays['toy_vals'][rows, :L]).astype(np.float32), device=device)
        return ids, ids.eq(PAD), vals

    def gene_mask(self, ids, pad):
        return ~pad & ids.ne(CLS)

    # ---- model
    def build(self, n_classes, seed):
        torch.manual_seed(self.backbone_seed)               # stands in for loading pretrained weights
        model = ToyModel(self.n_genes, n_classes, self.width, self.n_heads, self.n_layers)
        torch.manual_seed(seed)
        model.head.reset_parameters()                        # new classifier, initialised with the run's seed
        return model, dict(model=self.name, layers=self.n_layers, heads=self.n_heads)

    def forward(self, module, ids, pad, vals):
        return module(ids, pad, vals)

    def layers(self, module):
        return module.encoder.layers

    def attention(self, module):
        return [l.self_attn for l in self.layers(module)]

    def heads(self, att):
        return att.num_heads, att.embed_dim//att.num_heads

    def qk(self, att, x):
        H, dh = self.heads(att)
        D, w, b = att.embed_dim, att.in_proj_weight, att.in_proj_bias
        return (split_heads(nn.functional.linear(x, w[:D], b[:D]), H, dh),
                split_heads(nn.functional.linear(x, w[D:2*D], b[D:2*D]), H, dh))

    def v(self, att, x):
        H, dh = self.heads(att)
        D = att.embed_dim
        return split_heads(nn.functional.linear(x, att.in_proj_weight[2*D:], att.in_proj_bias[2*D:]), H, dh)

    def out_linear(self, att):
        return att.out_proj

    def hook_input(self, att, fn):
        return att.register_forward_pre_hook(lambda m, args, kwargs: fn((args[0] if args else kwargs['query']).float()), with_kwargs=True)

    def hook_output(self, att, fn):
        return att.register_forward_hook(lambda m, a, out: fn(out[0].float()))

    def patch(self, att, attend):
        orig = att.forward

        def f(query, key, value, *a, **k):
            ctx = attend(query)
            if ctx is None:
                return orig(query, key, value, *a, **k)
            W, b = self.out_proj(att)
            return (torch.einsum('bhld,hde->ble', ctx, W)+b).to(query.dtype), None
        att.forward = f

    def stub(self, module, x):
        return _Stub(self.layers(module)[0], x)

    def parts(self, module):
        P = {'emb': [('emb.weight', None), ('val.weight', None), ('val.bias', None)]}
        D = self.width
        for i in range(self.n_layers):
            b = f'encoder.layers.{i}.'
            P[f'qk{i}'] = [(b+'self_attn.in_proj_weight', slice(0, 2*D)), (b+'self_attn.in_proj_bias', slice(0, 2*D))]
            P[f'v{i}'] = [(b+'self_attn.in_proj_weight', slice(2*D, 3*D)), (b+'self_attn.in_proj_bias', slice(2*D, 3*D))]
            P[f'o{i}'] = [(b+f'self_attn.out_proj.{t}', None) for t in ('weight', 'bias')]
            P[f'ln{i}'] = [(b+f'norm1.{t}', None) for t in ('weight', 'bias')]
            P[f'mlp{i}'] = [(b+f'{n}.{t}', None) for n in ('linear1', 'linear2', 'norm2') for t in ('weight', 'bias')]
        return P


@register
class ToyB(Toy):
    """a second, differently initialised and shaped toy model (for the cross-model comparison)"""
    name = 'toy_b'
    prefix = 'toyb'
    value_arrays = ('toyb_vals',)
    width, n_heads, n_layers, backbone_seed = 24, 3, 3, 99

    def allocate(self, N, maxlen):
        return {'toyb_ids': ((N, maxlen), np.int32, PAD), 'toyb_vals': ((N, maxlen), np.float32, 0.0)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        n = len(cols)
        arrays['toyb_ids'][c, 0] = CLS
        arrays['toyb_ids'][c, 1:n+1] = ctx['tok'][cols]
        arrays['toyb_vals'][c, 1:n+1] = np.log1p(vals)
        return n+1

    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['toyb_ids'][rows, :L]).astype(np.int64), device=device)
        vals = torch.as_tensor(np.asarray(arrays['toyb_vals'][rows, :L]).astype(np.float32), device=device)
        return ids, ids.eq(PAD), vals


def synthetic_anndata(n_cells=360, n_genes=200, n_types=3, seed=0):
    """raw counts with type-specific marker genes and two batches (columns cell_type, batch, split)"""
    import anndata
    import pandas as pd
    rng = np.random.default_rng(seed)
    types = rng.integers(0, n_types, n_cells)
    batch = rng.integers(0, 2, n_cells)
    rate = np.full((n_cells, n_genes), 0.6)
    for t in range(n_types):
        rate[types == t, t*20:(t+1)*20] += 4.0
    rate[batch == 1, 150:170] += 2.0
    X = rng.poisson(rate).astype(np.float32)
    split = np.where(batch == 1, 'test', np.where(rng.random(n_cells) < 0.15, 'val', 'train'))
    obs = pd.DataFrame(dict(cell_type=[f'type{t}' for t in types], batch=[f'b{b}' for b in batch], split=split),
                       index=[f'c{i}' for i in range(n_cells)])
    var = pd.DataFrame(index=[f'G{j}' for j in range(n_genes)])
    return anndata.AnnData(X=X, obs=obs, var=var)

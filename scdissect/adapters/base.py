"""The model interface.  Every analysis in scdissect talks to a model only through these methods, so a new model becomes
available to all analyses by implementing one Adapter subclass (see docs/adding_a_model.md and check_adapter).

Conventions
  ids, pad, vals   one batch: token ids (B, L) int64, padding mask (B, L) bool (True = padding), values (B, L) or None
  gene positions   positions holding a gene token (special tokens and padding excluded), see gene_mask
  layer input x    hidden states entering a layer's attention sublayer (B, L, D), FP32 in all analyses
  head layout      q, k, v as (B, H, L, dh); output projection per head W (H, dh, D) and bias (D,)
"""
import math
import os
from pathlib import Path

import numpy as np


class Adapter:
    name = None                 # registry name
    prefix = None               # file prefix of the encoded arrays in a Dataset directory (e.g. 'gf' -> gf_ids.npy)
    value_arrays = ()           # extra per-position arrays besides <prefix>_ids (e.g. ('sg_vals',))
    special_positions = 0       # positions per cell that are not genes (CLS, EOS, ...)
    readout = ''                # description of the readout representation, for reports
    # parameters that are not upstream of any measured layer (classifier heads, decoders, final norms)
    head_prefixes = ('classifier.', 'cls_decoder.', 'head.', 'decoder.')
    final_prefixes = ('encoder.norm.',)
    # batch sizes used in the paper (cells per forward pass); results do not depend on them beyond float rounding
    batch = dict(train_micro=8, eval=16, measure=8, intervene=16, trace=8, reference=16)
    causal = False              # decoder models: a query attends only to keys at or before its position
    out_axis = 1                # axis of the output-projection weight that runs over heads x head_dim (1: nn.Linear)

    def __init__(self, weights=None):
        self.weights = Path(weights) if weights else default_weights(self.name)

    def __repr__(self):
        return f'{type(self).__name__}(weights={self.weights})'

    # ------------------------------------------------------------------------------------------- genes and encoding
    def gene_mapper(self):
        """-> f(var_id, symbol) returning the model's gene key for a dataset gene, or None if the model lacks it"""
        raise NotImplementedError

    def panel_context(self, keys):
        """keys: model gene keys of the panel columns -> dict of per-column arrays used by encode()"""
        raise NotImplementedError

    def allocate(self, N, maxlen):
        """-> {array name: (shape, dtype, fill value)} for the encoded inputs of N cells"""
        raise NotImplementedError

    def encode(self, arrays, c, cols, vals, total, ctx):
        """write cell c into the allocated arrays.  cols: kept panel columns (ascending), vals: their raw counts,
        total: panel count total of the cell before truncation, ctx: panel_context().  -> number of used positions"""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        """arrays: Dataset.arrays(adapter) -> (ids, pad, vals) for the given rows, cut to the longest cell"""
        raise NotImplementedError

    def gene_mask(self, ids, pad):
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------ model
    def build(self, n_classes, seed):
        """pretrained backbone + new classification head initialised with torch seed = seed -> (module, report)"""
        raise NotImplementedError

    def forward(self, module, ids, pad, vals):
        """-> (logits, readout representation)"""
        raise NotImplementedError

    def layers(self, module):
        """the mutable list of transformer layers (used to run only a suffix of the network)"""
        raise NotImplementedError

    def attention(self, module):
        """attention module of every layer, in order"""
        raise NotImplementedError

    def heads(self, att):
        """-> (number of heads, head dimension)"""
        raise NotImplementedError

    def qk(self, att, x):
        raise NotImplementedError

    def v(self, att, x):
        raise NotImplementedError

    def out_linear(self, att):
        """the output projection (nn.Linear) of the attention module"""
        raise NotImplementedError

    def hook_input(self, att, fn):
        """call fn(x) with the FP32 layer input before every forward of att -> removable handle"""
        raise NotImplementedError

    def hook_layer_input(self, module, i, fn):
        """call fn(h) with the FP32 input of layer i (the residual stream entering the layer; used to run the network
        from layer i on).  Post-norm models: identical to the attention input.  Pre-norm models must override this."""
        return self.hook_input(self.attention(module)[i], fn)

    def hook_output(self, att, fn):
        """call fn(out) with the FP32 output of the attention sublayer's output projection -> removable handle"""
        raise NotImplementedError

    def patch(self, att, attend):
        """replace att's forward: when attend(x) returns a context tensor (B, H, L, dh) it is used as the attention
        context (followed by the module's own output projection); when it returns None the native forward runs"""
        raise NotImplementedError

    def stub(self, module, x):
        """a module that replaces a layer and outputs the cached hidden states x (see hooks.suffix)"""
        raise NotImplementedError

    def parts(self, module):
        """parameter groups -> {name: [(state-dict key, row slice or None), ...]} with names emb, qk<i>, v<i>, o<i>,
        ln<i> (normalisation after the attention sublayer), mlp<i> (MLP sublayer and its normalisation)"""
        raise NotImplementedError

    def set_checkpointing(self, module, on):
        pass

    # ------------------------------------------------------------------------------------- derived (generic)
    def out_proj(self, att):
        """-> W_O per head (H, dh, D), bias (D,)"""
        H, dh = self.heads(att)
        lin = self.out_linear(att)
        if self.out_axis == 0:                                   # Conv1D-style weight (H*dh, D)
            return lin.weight.reshape(H, dh, lin.weight.shape[1]), lin.bias
        return lin.weight.reshape(lin.weight.shape[0], H, dh).permute(1, 2, 0), lin.bias

    def panel_tokens(self, ctx):
        """token (or position id) of every panel column from panel_context(); -1 where the model lacks the gene"""
        for k in ('tok', 'pos'):
            if k in ctx:
                return np.asarray(ctx[k], dtype=np.int64)
        raise NotImplementedError

    def describe(self, module):
        att = self.attention(module)
        H, dh = self.heads(att[0])
        return dict(model=self.name, layers=len(att), heads=H, head_dim=dh, hidden=H*dh, readout=self.readout)


def key_mask(pad, causal):
    """additive-mask helper: True where a query may NOT attend to a key, (B, 1, L, L) or (B, 1, 1, L)"""
    import torch
    m = pad[:, None, None, :]
    if causal:
        L = pad.shape[1]
        m = m | torch.ones(L, L, dtype=torch.bool, device=pad.device).triu(1)[None, None]
    return m


def split_heads(t, H, dh):
    return t.reshape(*t.shape[:-1], H, dh).transpose(1, 2)


def scaled_scores(q, k):
    return q @ k.transpose(-1, -2)/math.sqrt(q.shape[-1])


def default_weights(name):
    """weights directory: $SCDISSECT_WEIGHTS/<name>, default ~/.scdissect/weights/<name>"""
    root = Path(os.environ.get('SCDISSECT_WEIGHTS', Path.home()/'.scdissect'/'weights'))
    return root/name


_REGISTRY = {}


def register(cls):
    """register an Adapter subclass under cls.name (usable as a decorator)"""
    assert cls.name, 'an adapter needs a name'
    _REGISTRY[cls.name] = cls
    return cls


def get(name, weights=None):
    if isinstance(name, Adapter):
        return name
    if name not in _REGISTRY:
        raise KeyError(f'unknown model {name!r}; registered: {sorted(_REGISTRY)}')
    return _REGISTRY[name](weights)


def registered():
    return sorted(_REGISTRY)


def dense_rows(arrays, key, rows, L, dtype):
    return np.asarray(arrays[key][rows, :L]).astype(dtype)

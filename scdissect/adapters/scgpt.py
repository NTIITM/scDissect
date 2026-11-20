"""scGPT whole-human (Cui et al. 2024): transformer encoder over gene tokens with binned expression values, CLS readout.

Weights directory: args.json, best_model.pt, vocab.json of the official whole-human checkpoint.
Model code: scdissect/third_party/scgpt (upstream bowang-lab/scGPT, MIT licence, unmodified).
Encoding: CLS (value 0), the kept genes in panel order, values = upstream per-cell 51-bin quantile binning of the
kept nonzero counts with ties spread at random (random generator seeded with (2026, cell index))."""
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import Adapter, register, split_heads

VALUE_PAD = -2


def scgpt_bins(values, rng):
    """upstream scGPT binning of a cell's nonzero values into 1..50 (51 bins incl. zero), ties spread at random"""
    bins = np.quantile(values, np.linspace(0, 1, 50))
    left, right = np.digitize(values, bins), np.digitize(values, bins, right=True)
    return np.ceil(rng.random(len(values))*(right-left)+left).astype(np.int16)


class _Stub(nn.Module):
    def __init__(self, first, x):
        super().__init__()
        self.self_attn = first.self_attn          # nn.TransformerEncoder reads layers[0].self_attn.batch_first
        self.x = x

    def forward(self, *a, **k):
        return self.x


@register
class ScGPT(Adapter):
    name = 'scgpt'
    prefix = 'sg'
    value_arrays = ('sg_vals',)
    special_positions = 1
    readout = 'final CLS token'
    batch = dict(train_micro=16, eval=64, measure=32, intervene=64, trace=32, reference=32)

    def __init__(self, weights=None):
        super().__init__(weights)
        self._vocab = None

    @property
    def vocab(self):
        if self._vocab is None:
            self._vocab = json.loads((self.weights/'vocab.json').read_text())
        return self._vocab

    @property
    def pad_id(self):
        return self.vocab['<pad>']

    @property
    def cls_id(self):
        return self.vocab['<cls>']

    # ---------------------------------------------------------------------------------------------- genes
    def gene_mapper(self):
        vocab = self.vocab
        return lambda var_id, symbol: str(symbol) if str(symbol) in vocab else None

    def panel_context(self, keys):
        return dict(tok=np.array([self.vocab[k] for k in keys], dtype=np.int64))

    def allocate(self, N, maxlen):
        return {'sg_ids': ((N, maxlen), np.int32, self.pad_id), 'sg_vals': ((N, maxlen), np.int16, VALUE_PAD)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        n = len(cols)
        rng = np.random.default_rng(np.random.SeedSequence([2026, c]))
        arrays['sg_ids'][c, 0] = self.cls_id
        arrays['sg_vals'][c, 0] = 0
        arrays['sg_ids'][c, 1:n+1] = ctx['tok'][cols]
        arrays['sg_vals'][c, 1:n+1] = scgpt_bins(vals, rng)
        return n+1

    # --------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['sg_ids'][rows, :L]).astype(np.int64), device=device)
        vals = torch.as_tensor(np.asarray(arrays['sg_vals'][rows, :L]).astype(np.float32), device=device)
        return ids, ids.eq(self.pad_id), vals

    def gene_mask(self, ids, pad):
        return ~pad & ids.ne(self.cls_id)

    # ----------------------------------------------------------------------------------------------- model
    def build(self, n_classes, seed):
        from ..third_party.scgpt.model import TransformerModel
        torch.manual_seed(seed)
        d = self.weights
        args = json.loads((d/'args.json').read_text())
        vocab = self.vocab
        torch.manual_seed(seed)
        model = TransformerModel(ntoken=len(vocab), d_model=args['embsize'], nhead=args['nheads'], d_hid=args['d_hid'],
                                 nlayers=args['nlayers'], nlayers_cls=3, n_cls=n_classes, vocab=vocab, dropout=args['dropout'],
                                 pad_token='<pad>', pad_value=args['pad_value'], input_emb_style='continuous',
                                 cell_emb_style='cls', do_mvc=False, use_fast_transformer=False,
                                 pre_norm=args.get('pre_norm', False))
        original = torch.load(d/'best_model.pt', map_location='cpu', weights_only=True)
        converted = {k.replace('Wqkv.', 'in_proj_'): v for k, v in original.items()}     # as upstream load_pretrained
        prefixes = ('encoder.', 'value_encoder.', 'transformer_encoder.')
        current = model.state_dict()
        required = [k for k in current if k.startswith(prefixes)]
        missing = [k for k in required if k not in converted or converted[k].shape != current[k].shape]
        if missing:
            raise RuntimeError(f'pretrained backbone is incomplete: {missing}')
        loaded = {k: v for k, v in converted.items() if k in current and v.shape == current[k].shape
                  and not k.startswith('cls_decoder.')}
        model.load_state_dict(loaded, strict=False)
        for k in required:
            if not torch.equal(model.state_dict()[k], converted[k]):
                raise RuntimeError(f'pretrained parameter was not loaded exactly: {k}')
        report = dict(model='scGPT', layers=args['nlayers'], heads=args['nheads'], hidden=args['embsize'],
                      backbone_tensors_loaded_exactly=len(required),
                      classification_head='new upstream ClsDecoder (3 layers) on the final CLS token')
        return model, report

    def forward(self, module, ids, pad, vals):
        h = module._encode(ids, vals, pad)
        return module.cls_decoder(h[:, 0]), h[:, 0]

    def layers(self, module):
        return module.transformer_encoder.layers

    def attention(self, module):
        return [l.self_attn for l in self.layers(module)]

    def heads(self, att):
        return att.num_heads, att.embed_dim//att.num_heads

    def qk(self, att, x):
        H, dh = self.heads(att)
        D, w, b = att.embed_dim, att.in_proj_weight, att.in_proj_bias
        return split_heads(F.linear(x, w[:D], b[:D]), H, dh), split_heads(F.linear(x, w[D:2*D], b[D:2*D]), H, dh)

    def v(self, att, x):
        H, dh = self.heads(att)
        D = att.embed_dim
        return split_heads(F.linear(x, att.in_proj_weight[2*D:], att.in_proj_bias[2*D:]), H, dh)

    def out_linear(self, att):
        return att.out_proj

    def hook_input(self, att, fn):
        return att.register_forward_pre_hook(lambda m, args, kwargs: fn((args[0] if args else kwargs['query']).float()),
                                             with_kwargs=True)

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

    def emb_keys(self):
        return ('encoder.embedding.weight', 'encoder.enc_norm.weight', 'encoder.enc_norm.bias', 'value_encoder.linear1.weight',
                'value_encoder.linear1.bias', 'value_encoder.linear2.weight', 'value_encoder.linear2.bias',
                'value_encoder.norm.weight', 'value_encoder.norm.bias')

    def layer_prefix(self):
        return 'transformer_encoder.layers.'

    def parts(self, module):
        P = {'emb': [(k, None) for k in self.emb_keys()]}
        D = self.attention(module)[0].embed_dim
        for i in range(len(self.layers(module))):
            b = f'{self.layer_prefix()}{i}.'
            P[f'qk{i}'] = [(b+'self_attn.in_proj_weight', slice(0, 2*D)), (b+'self_attn.in_proj_bias', slice(0, 2*D))]
            P[f'v{i}'] = [(b+'self_attn.in_proj_weight', slice(2*D, 3*D)), (b+'self_attn.in_proj_bias', slice(2*D, 3*D))]
            P[f'o{i}'] = [(b+f'self_attn.out_proj.{t}', None) for t in ('weight', 'bias')]
            P[f'ln{i}'] = [(b+f'norm1.{t}', None) for t in ('weight', 'bias')]
            P[f'mlp{i}'] = [(b+f'{n}.{t}', None) for n in ('linear1', 'linear2', 'norm2') for t in ('weight', 'bias')]
        return P

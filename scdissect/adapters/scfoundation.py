"""scFoundation (Hao et al. 2024): encoder of the xTrimoGene asymmetric autoencoder over expressed genes, value embedding
with total-count tokens; readout = mean of the final gene-token states.

Weights directory: models.ckpt of the official release (branch 'cell').  Model code: scdissect/third_party/scfoundation
(upstream biomap-research/scFoundation model/, Apache-2.0, unmodified).
Encoding: S and T tokens with value log10(panel total before truncation), the kept genes in ascending scFoundation
gene index, values log1p(1e4 x / panel total)."""
import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .scgpt import ScGPT
from .base import Adapter, register

THIRD = Path(__file__).resolve().parent.parent/'third_party'/'scfoundation'
ASSETS = Path(__file__).resolve().parent.parent/'assets'
SF_T, SF_S, SF_PAD_POS, SF_PAD_VAL = 19264, 19265, 19266, 103.0


def _upstream():
    if str(THIRD) not in sys.path:
        sys.path.insert(0, str(THIRD))
    from load import convertconfig                                       # noqa: E402  (upstream module names)
    from pretrainmodels import select_model
    from pretrainmodels.transformer import pytorchTransformerModule
    from pretrainmodels.reversible import SequentialSequence, route_args
    return convertconfig, select_model, pytorchTransformerModule, SequentialSequence, route_args


def build_backbone(branch, checkpointing=True):
    """official modules with the released weights loaded strictly; checkpointing wrappers only change memory use"""
    convertconfig, select_model, pytorchTransformerModule, SequentialSequence, route_args = _upstream()

    def encoder_checkpoint(self, x, padding_mask):
        if not self.training or not torch.is_grad_enabled():
            return pytorchTransformerModule.forward(self, x, padding_mask)
        for layer in self.transformer_encoder:
            x = checkpoint(layer, x, src_key_padding_mask=padding_mask, use_reentrant=False, preserve_rng_state=True)
        return self.norm(x)

    def decoder_checkpoint(self, x, output_attentions=False, **kwargs):
        assert not output_attentions
        if not self.training or not torch.is_grad_enabled():
            return SequentialSequence.forward(self, x, output_attentions=False, **kwargs)
        args = route_args(self.args_route, kwargs, len(self.layers))
        for (attn, mlp), (a, b) in zip(self.layers, args):
            x = x+checkpoint(attn, x, use_reentrant=False, **a)
            x = x+checkpoint(mlp, x, use_reentrant=False, **b)
        return x

    restored = convertconfig(branch)
    cfg, state = restored['config'], restored['model_state_dict']
    model = select_model(cfg)
    model.load_state_dict(state, strict=True)
    assert set(model.state_dict()) == set(state)
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    model.decoder.fix_projection_matrices_()
    torch.backends.mha.set_fastpath_enabled(False)          # keep the eval path identical to the training path
    if checkpointing:
        model.encoder.forward = types.MethodType(encoder_checkpoint, model.encoder)
        model.decoder.performer.net.forward = types.MethodType(decoder_checkpoint, model.decoder.performer.net)
    return model.eval()


class ScFoundationClassifier(nn.Module):
    def __init__(self, base, n_classes):
        super().__init__()
        self.token_emb, self.pos_emb, self.encoder = base.token_emb, base.pos_emb, base.encoder
        self.head = nn.Linear(768, n_classes)

    def encode(self, ids, pad, vals):
        x = self.token_emb(vals.unsqueeze(2))+self.pos_emb(ids)
        return self.encoder(x, padding_mask=pad)

    def forward(self, ids, pad, vals):
        h = self.encode(ids, pad, vals)
        g = (~pad & ids.lt(SF_T)).to(h.dtype)[..., None]
        pooled = (h*g).sum(1)/g.sum(1).clamp(min=1)
        return self.head(pooled), pooled


@register
class ScFoundation(ScGPT):
    """shares the nn.MultiheadAttention accessors with scGPT"""
    name = 'scfoundation'
    prefix = 'sf'
    value_arrays = ('sf_vals',)
    special_positions = 2
    readout = 'mean of the final gene-token states'
    batch = dict(train_micro=8, eval=16, measure=8, intervene=16, trace=8, reference=16)
    branch = 'cell'

    def __init__(self, weights=None):
        Adapter.__init__(self, weights)

    # ---------------------------------------------------------------------------------------------- genes
    def gene_mapper(self):
        table = pd.read_csv(THIRD/'OS_scRNA_gene_index.19264.tsv', sep='\t')
        vocab = dict(zip(table['gene_name'], table['index']))
        with gzip.open(ASSETS/'scfoundation_aliases.json.gz', 'rt') as fh:
            aliases = json.load(fh)         # HGNC previous/alias symbols and Ensembl ids mapping to one scFoundation gene

        def f(var_id, symbol):
            key = str(var_id).split('.')[0] if str(var_id).startswith('ENSG') else str(symbol)
            return str(symbol) if str(symbol) in vocab else (key if key in vocab else aliases.get(key))
        return f

    def panel_context(self, keys):
        table = pd.read_csv(THIRD/'OS_scRNA_gene_index.19264.tsv', sep='\t')
        vocab = dict(zip(table['gene_name'], table['index']))
        return dict(pos=np.array([vocab[k] for k in keys], dtype=np.int64))

    def allocate(self, N, maxlen):
        return {'sf_ids': ((N, maxlen), np.int32, SF_PAD_POS), 'sf_vals': ((N, maxlen), np.float32, SF_PAD_VAL)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        n = len(cols)
        o = np.argsort(ctx['pos'][cols], kind='stable')
        depth = np.log10(total)
        arrays['sf_ids'][c, 0], arrays['sf_ids'][c, 1] = SF_S, SF_T
        arrays['sf_vals'][c, 0] = arrays['sf_vals'][c, 1] = depth
        arrays['sf_ids'][c, 2:n+2] = ctx['pos'][cols[o]]
        arrays['sf_vals'][c, 2:n+2] = np.log1p(1e4*vals[o]/total)
        return n+2

    # --------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['sf_ids'][rows, :L]).astype(np.int64), device=device)
        vals = torch.as_tensor(np.asarray(arrays['sf_vals'][rows, :L]).astype(np.float32), device=device)
        return ids, ids.eq(SF_PAD_POS), vals

    def gene_mask(self, ids, pad):
        return ~pad & ids.lt(SF_T)

    # ----------------------------------------------------------------------------------------------- model
    def build(self, n_classes, seed):
        torch.manual_seed(seed)
        original = torch.load(self.weights/'models.ckpt', map_location='cpu', weights_only=False)[self.branch]
        base = build_backbone(original, checkpointing=True)
        torch.manual_seed(seed)
        model = ScFoundationClassifier(base, n_classes)
        enc = model.encoder.transformer_encoder
        report = dict(model='scFoundation', branch=self.branch, layers=len(enc), heads=enc[0].self_attn.num_heads,
                      hidden=enc[0].self_attn.embed_dim, classification_head='new linear on the mean final gene-token state')
        return model, report

    def forward(self, module, ids, pad, vals):
        return module(ids, pad, vals)

    def layers(self, module):
        return module.encoder.transformer_encoder

    def emb_keys(self):
        return ('token_emb.emb.weight', 'token_emb.emb_mask.weight', 'token_emb.emb_pad.weight', 'token_emb.mlp.weight',
                'token_emb.mlp.bias', 'token_emb.mlp2.weight', 'token_emb.mlp2.bias', 'pos_emb.weight')

    def layer_prefix(self):
        return 'encoder.transformer_encoder.'

    def set_checkpointing(self, module, on):
        pass

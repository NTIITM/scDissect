"""Geneformer V2-316M (Theodoris et al. 2023; Chen et al. 2024): BERT encoder, rank-value encoding, CLS readout.

Weights directory (scdissect download geneformer): config.json, model.safetensors and the gc104M dictionaries
token_dictionary_gc104M.pkl, gene_median_dictionary_gc104M.pkl, gene_name_id_dict_gc104M.pkl, ensembl_mapping_dict_gc104M.pkl
Encoding: CLS, the kept genes ordered by expression / corpus median (descending, stable), EOS."""
import pickle

import numpy as np
import torch
from torch import nn

from .base import Adapter, register, split_heads

PAD, MASK, CLS, EOS = 0, 1, 2, 3


class GeneformerClassifier(nn.Module):
    def __init__(self, backbone, class_count):
        super().__init__()
        self.bert = backbone
        self.classifier = nn.Linear(backbone.config.hidden_size, class_count)

    def forward(self, input_ids, attention_mask):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state[:, 0]
        return self.classifier(hidden), hidden


class _Stub(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = x

    def forward(self, *a, **k):
        return (self.x,)


@register
class Geneformer(Adapter):
    name = 'geneformer'
    prefix = 'gf'
    special_positions = 2
    readout = 'final CLS token'
    batch = dict(train_micro=4, eval=16, measure=4, intervene=8, trace=4, reference=8)

    # ---------------------------------------------------------------------------------------------- genes
    def _dicts(self):
        load = lambda f: pickle.load(open(self.weights/f, 'rb'))
        return (load('token_dictionary_gc104M.pkl'), load('gene_median_dictionary_gc104M.pkl'),
                load('gene_name_id_dict_gc104M.pkl'), load('ensembl_mapping_dict_gc104M.pkl'))

    def gene_mapper(self):
        vocab, med, names, ens = self._dicts()

        def f(var_id, symbol):
            g = str(var_id).split('.')[0] if str(var_id).startswith('ENSG') else names.get(str(symbol), names.get(str(symbol).upper()))
            g = ens.get(g, g)
            return g if (g in vocab and g in med and med[g] > 0) else None
        return f

    def panel_context(self, keys):
        vocab, med, _, _ = self._dicts()
        return dict(tok=np.array([vocab[k] for k in keys], dtype=np.int64),
                    med=np.array([med[k] for k in keys], dtype=np.float64))

    def allocate(self, N, maxlen):
        return {'gf_ids': ((N, maxlen), np.int32, PAD)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        n = len(cols)
        r = np.argsort(-(vals/ctx['med'][cols]), kind='stable')
        ids = arrays['gf_ids']
        ids[c, 0] = CLS
        ids[c, 1:n+1] = ctx['tok'][cols[r]]
        ids[c, n+1] = EOS
        return n+2

    # --------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['gf_ids'][rows, :L]).astype(np.int64), device=device)
        return ids, ids.eq(PAD), None

    def gene_mask(self, ids, pad):
        return ids.ge(4)

    # ----------------------------------------------------------------------------------------------- model
    def build(self, n_classes, seed):
        import json
        from safetensors import safe_open
        from transformers import BertConfig, BertModel
        torch.manual_seed(seed)
        d = self.weights
        config = BertConfig.from_pretrained(d, local_files_only=True)
        backbone, loading = BertModel.from_pretrained(d, config=config, add_pooling_layer=False, attn_implementation='sdpa',
                                                     local_files_only=True, output_loading_info=True)
        if loading['missing_keys'] or loading['mismatched_keys'] or loading['error_msgs']:
            raise RuntimeError(f'incomplete pretrained backbone: {loading}')
        if any(not k.startswith('cls.') for k in loading['unexpected_keys']):
            raise RuntimeError(f'unexpected non-MLM parameters: {loading["unexpected_keys"]}')
        checked = 0
        with safe_open(d/'model.safetensors', framework='pt', device='cpu') as tensors:
            for key, value in backbone.state_dict().items():
                if not torch.equal(value, tensors.get_tensor('bert.'+key)):
                    raise RuntimeError(f'backbone parameter was not loaded exactly: {key}')
                checked += 1
        model = GeneformerClassifier(backbone, n_classes)
        report = dict(model='Geneformer', layers=config.num_hidden_layers, heads=config.num_attention_heads,
                      hidden=config.hidden_size, backbone_tensors_loaded_exactly=checked,
                      classification_head='new linear on the final CLS token (no BERT pooler)')
        return model, report

    def forward(self, module, ids, pad, vals):
        return module(ids, ~pad)

    def layers(self, module):
        return module.bert.encoder.layer

    def attention(self, module):
        return [l.attention for l in self.layers(module)]

    def heads(self, att):
        return att.self.num_attention_heads, att.self.attention_head_size

    def qk(self, att, x):
        H, dh = self.heads(att)
        return split_heads(att.self.query(x), H, dh), split_heads(att.self.key(x), H, dh)

    def v(self, att, x):
        H, dh = self.heads(att)
        return split_heads(att.self.value(x), H, dh)

    def out_linear(self, att):
        return att.output.dense

    def hook_input(self, att, fn):
        def pre(module, args, kwargs):
            fn((kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]).float())
        return att.self.register_forward_pre_hook(pre, with_kwargs=True)

    def hook_output(self, att, fn):
        return att.output.dense.register_forward_hook(lambda m, a, out: fn(out.float()))

    def patch(self, att, attend):
        target = att.self
        orig = target.forward

        def f(hidden_states, *a, **k):
            ctx = attend(hidden_states)
            if ctx is None:
                return orig(hidden_states, *a, **k)
            B, H, L, dh = ctx.shape
            return (ctx.transpose(1, 2).reshape(B, L, H*dh).to(hidden_states.dtype),)
        target.forward = f

    def stub(self, module, x):
        return _Stub(x)

    def parts(self, module):
        P = {'emb': [(k, None) for k in ('bert.embeddings.word_embeddings.weight', 'bert.embeddings.position_embeddings.weight',
                                         'bert.embeddings.token_type_embeddings.weight', 'bert.embeddings.LayerNorm.weight',
                                         'bert.embeddings.LayerNorm.bias')]}
        for i in range(len(self.layers(module))):
            b = f'bert.encoder.layer.{i}.'
            P[f'qk{i}'] = [(b+f'attention.self.{n}.{t}', None) for n in ('query', 'key') for t in ('weight', 'bias')]
            P[f'v{i}'] = [(b+f'attention.self.value.{t}', None) for t in ('weight', 'bias')]
            P[f'o{i}'] = [(b+f'attention.output.dense.{t}', None) for t in ('weight', 'bias')]
            P[f'ln{i}'] = [(b+f'attention.output.LayerNorm.{t}', None) for t in ('weight', 'bias')]
            P[f'mlp{i}'] = [(b+f'{n}.{t}', None) for n in ('intermediate.dense', 'output.dense', 'output.LayerNorm')
                            for t in ('weight', 'bias')]
        return P

    def set_checkpointing(self, module, on):
        if on:
            module.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            module.bert.gradient_checkpointing_disable()

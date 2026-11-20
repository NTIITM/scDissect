"""tGPT (Shen et al. 2023, iSEEEK): a GPT-2 decoder over rank-ordered gene tokens.  Causal attention, pre-layer
normalisation and Conv1D projections, so it also exercises the decoder code paths of scdissect.

Weights directory: config.json, pytorch_model.bin, tokenizer.json of lixiangchun/transcriptome-gpt-1024-8-16-64
(Hugging Face), loaded into transformers' GPT2Model with every checkpoint tensor used.
Encoding: </b>, the 64 most highly expressed genes of the cell in descending order (ties: one fixed random order of the
panel genes), </s>.  Readout: mean of the final hidden states over the gene tokens (new linear classifier)."""
import json

import numpy as np
import torch
from torch import nn

from .base import Adapter, register, split_heads

PAD, BOS, EOS = 0, 1, 2
TOP = 64


class TGPTClassifier(nn.Module):
    def __init__(self, gpt, n_classes):
        super().__init__()
        self.gpt = gpt
        self.head = nn.Linear(gpt.config.n_embd, n_classes)

    def forward(self, ids, pad, vals=None):
        h = self.gpt(input_ids=ids, attention_mask=(~pad).long(), use_cache=False).last_hidden_state
        g = (~pad & ids.ge(4)).to(h.dtype)[..., None]
        pooled = (h*g).sum(1)/g.sum(1).clamp(min=1)
        return self.head(pooled), pooled


class _Stub(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = x

    def forward(self, *a, **k):
        return (self.x,)


@register
class TGPT(Adapter):
    name = 'tgpt'
    prefix = 'tg'
    special_positions = 2
    readout = 'mean of the final gene-token states'
    causal = True
    out_axis = 0
    head_prefixes = ('head.',)
    final_prefixes = ('gpt.ln_f.',)
    batch = dict(train_micro=16, eval=128, measure=64, intervene=128, trace=64, reference=128)

    def __init__(self, weights=None):
        super().__init__(weights)
        self._vocab = None

    @property
    def vocab(self):
        if self._vocab is None:
            self._vocab = json.loads((self.weights/'tokenizer.json').read_text())['model']['vocab']
        return self._vocab

    # ---------------------------------------------------------------------------------------------- genes
    def gene_mapper(self):
        vocab = self.vocab
        return lambda var_id, symbol: str(symbol) if vocab.get(str(symbol), 0) >= 4 else None

    def panel_context(self, keys):
        return dict(tok=np.array([self.vocab[k] for k in keys], dtype=np.int64),
                    tie=np.random.default_rng(0).random(len(keys)))

    def allocate(self, N, maxlen):
        return {'tg_ids': ((N, min(maxlen, TOP+2)), np.int32, PAD)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        order = cols[np.lexsort((ctx['tie'][cols], -vals))][:TOP]
        n = len(order)
        ids = arrays['tg_ids']
        ids[c, 0] = BOS
        ids[c, 1:n+1] = ctx['tok'][order]
        ids[c, n+1] = EOS
        return n+2

    # --------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['tg_ids'][rows, :L]).astype(np.int64), device=device)
        return ids, ids.eq(PAD), None

    def gene_mask(self, ids, pad):
        return ~pad & ids.ge(4)

    # ----------------------------------------------------------------------------------------------- model
    def build(self, n_classes, seed):
        from transformers import GPT2Config, GPT2Model
        torch.manual_seed(seed)
        cfg = GPT2Config.from_json_file(self.weights/'config.json')
        gpt = GPT2Model(cfg)
        state = torch.load(self.weights/'pytorch_model.bin', map_location='cpu', weights_only=True)
        state = {k[len('transformer.'):]: v for k, v in state.items() if k.startswith('transformer.')}
        missing, unexpected = gpt.load_state_dict(state, strict=False)
        # the checkpoint also stores the causal-mask buffers attn.bias / attn.masked_bias, which GPT2Model no longer keeps
        if missing or not all(k.endswith(('attn.bias', 'attn.masked_bias')) for k in unexpected):
            raise RuntimeError(f'tGPT weights incomplete: missing {missing}, unexpected {unexpected}')
        torch.manual_seed(seed)
        model = TGPTClassifier(gpt, n_classes)
        return model, dict(model='tGPT', layers=cfg.n_layer, heads=cfg.n_head, hidden=cfg.n_embd,
                           classification_head='new linear on the mean final gene-token state')

    def forward(self, module, ids, pad, vals):
        return module(ids, pad)

    def layers(self, module):
        return module.gpt.h

    def attention(self, module):
        return [b.attn for b in self.layers(module)]

    def heads(self, att):
        return att.num_heads, att.head_dim

    def _proj(self, att, x, lo, hi):
        return x @ att.c_attn.weight[:, lo:hi]+att.c_attn.bias[lo:hi]

    def qk(self, att, x):
        H, dh = self.heads(att)
        D = H*dh
        return split_heads(self._proj(att, x, 0, D), H, dh), split_heads(self._proj(att, x, D, 2*D), H, dh)

    def v(self, att, x):
        H, dh = self.heads(att)
        D = H*dh
        return split_heads(self._proj(att, x, 2*D, 3*D), H, dh)

    def out_linear(self, att):
        return att.c_proj

    def hook_input(self, att, fn):
        return att.register_forward_pre_hook(lambda m, args, kwargs: fn((args[0] if args else kwargs['hidden_states']).float()),
                                             with_kwargs=True)

    def hook_layer_input(self, module, i, fn):
        return self.layers(module)[i].register_forward_pre_hook(
            lambda m, args, kwargs: fn((args[0] if args else kwargs['hidden_states']).float()), with_kwargs=True)

    def hook_output(self, att, fn):
        return att.c_proj.register_forward_hook(lambda m, a, out: fn(out.float()))

    def patch(self, att, attend):
        orig = att.forward

        def f(hidden_states, *a, **k):
            ctx = attend(hidden_states)
            if ctx is None:
                return orig(hidden_states, *a, **k)
            W, b = self.out_proj(att)
            return (torch.einsum('bhld,hde->ble', ctx, W)+b).to(hidden_states.dtype), None
        att.forward = f

    def stub(self, module, x):
        return _Stub(x)

    def parts(self, module):
        P = {'emb': [('gpt.wte.weight', None), ('gpt.wpe.weight', None)]}
        D = module.gpt.config.n_embd
        for i in range(len(self.layers(module))):
            b = f'gpt.h.{i}.'
            P[f'qk{i}'] = [(b+'attn.c_attn.weight', (slice(None), slice(0, 2*D))), (b+'attn.c_attn.bias', slice(0, 2*D))]
            P[f'v{i}'] = [(b+'attn.c_attn.weight', (slice(None), slice(2*D, 3*D))), (b+'attn.c_attn.bias', slice(2*D, 3*D))]
            P[f'o{i}'] = [(b+f'attn.c_proj.{t}', None) for t in ('weight', 'bias')]
            P[f'ln{i}'] = [(b+f'ln_1.{t}', None) for t in ('weight', 'bias')]          # pre-norm of the attention sublayer
            P[f'mlp{i}'] = [(b+f'{n}.{t}', None) for n in ('mlp.c_fc', 'mlp.c_proj', 'ln_2') for t in ('weight', 'bias')]
        return P

"""Nicheformer (Schaar et al. 2025): a BERT-style encoder (PyTorch nn.TransformerEncoder, post-normalisation, learnable
positions) pretrained on SpatialCorpus-110M, dissociated and spatial cells of human and mouse.  Rank-ordered gene
tokens, as Geneformer, but a different corpus, gene normalisation and context tokens.

Weights directory: config.json, model.safetensors, vocab.json of theislab/Nicheformer (Hugging Face, revision 0ba4ba16)
and dissociated_mean_script.npy (theislab/nicheformer data/model_means: per-gene mean of the dissociated corpus).
The model is re-implemented here from the upstream modeling_nicheformer.py (no remote code); every backbone tensor of
the checkpoint is loaded and compared exactly.
Encoding (upstream tokenization notebook for dissociated data): the kept genes ordered by
log1p(1e4 x / panel total / gene mean) descending (gene mean rounded half up, 0 -> 1; ties as np.argsort over the genes
in vocabulary order), after three context tokens [species = human, assay, modality = dissociated].  The assay token is
the padding token, which upstream assigns to any technology outside its list; the model does not see the protocol
(the other models do not either).  Readout: mean of the final gene-token states (upstream fine-tuning pools the
states after the context tokens), new linear classifier.
Gene symbols are mapped to Ensembl ids with assets/nicheformer_symbols.json.gz (Geneformer gc104M gene_name_id
dictionary restricted to the Nicheformer vocabulary, 20,104 symbols)."""
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .base import register
from .scgpt import ScGPT, _Stub

ASSETS = Path(__file__).resolve().parent.parent/'assets'
PAD, MASK, CLS = 0, 1, 2
HUMAN, DISSOCIATED = 5, 3
AUX = 30                                    # first gene token


class NicheformerClassifier(nn.Module):
    def __init__(self, cfg, n_classes):
        super().__init__()
        d = cfg['dim_model']
        self.embeddings = nn.Embedding(cfg['n_tokens']+5, d, padding_idx=1)
        self.positional_embedding = nn.Embedding(cfg['context_length'], d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=cfg['nheads'], dim_feedforward=cfg['dim_feedforward'],
                                           batch_first=True, dropout=cfg['dropout'], layer_norm_eps=1e-12)
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg['nlayers'], enable_nested_tensor=False)
        self.dropout = nn.Dropout(cfg['dropout'])
        self.head = nn.Linear(d, n_classes)

    def forward(self, ids, pad):
        L = ids.shape[1]
        x = self.dropout(self.embeddings(ids)+self.positional_embedding(torch.arange(L, device=ids.device))[None])
        h = self.encoder(x, src_key_padding_mask=pad)
        g = (~pad & ids.ge(AUX)).to(h.dtype)[..., None]
        pooled = (h*g).sum(1)/g.sum(1).clamp(min=1)
        return self.head(pooled), pooled


@register
class Nicheformer(ScGPT):
    name = 'nicheformer'
    prefix = 'nf'
    value_arrays = ()
    special_positions = 3
    readout = 'mean of the final gene-token states'
    head_prefixes = ('head.',)
    final_prefixes = ()
    batch = dict(train_micro=16, eval=64, measure=32, intervene=64, trace=32, reference=32)

    @property
    def vocab(self):
        if self._vocab is None:
            self._vocab = json.loads((self.weights/'vocab.json').read_text())
        return self._vocab

    @property
    def pad_id(self):
        return PAD

    @property
    def cls_id(self):
        return -1                                 # no CLS token in the input

    # ---------------------------------------------------------------------------------------------- genes
    def gene_mapper(self):
        vocab = self.vocab
        sym = json.loads(gzip.open(ASSETS/'nicheformer_symbols.json.gz', 'rt').read())

        def f(var_id, symbol):
            v = str(var_id).split('.')[0]
            g = v if v.startswith('ENSG') else sym.get(str(symbol), sym.get(str(symbol).upper()))
            return g if g is not None and vocab.get(g, -1) >= AUX else None
        return f

    def panel_context(self, keys):
        tok = np.array([self.vocab[k] for k in keys], dtype=np.int64)
        mean = np.nan_to_num(np.load(self.weights/'dissociated_mean_script.npy'))
        mean = np.where(mean % 1 >= 0.5, np.ceil(mean), np.floor(mean))
        mean = np.where(mean == 0, 1, mean)
        return dict(tok=tok, mean=mean[tok-AUX])

    def allocate(self, N, maxlen):
        return {'nf_ids': ((N, maxlen+1), np.int32, PAD)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        tok = ctx['tok'][cols]
        o = np.argsort(tok, kind='stable')                         # upstream sorts genes in vocabulary order
        x = np.log1p(vals[o]*(10000.0/max(total, 1.0))/ctx['mean'][cols][o])
        ranked = tok[o][np.argsort(-x)]
        n = len(ranked)
        ids = arrays['nf_ids']
        ids[c, :3] = (HUMAN, PAD, DISSOCIATED)
        ids[c, 3:n+3] = ranked
        return n+3

    # --------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['nf_ids'][rows, :L]).astype(np.int64), device=device)
        return ids, ids.eq(PAD), None

    def gene_mask(self, ids, pad):
        return ~pad & ids.ge(AUX)

    # ----------------------------------------------------------------------------------------------- model
    def build(self, n_classes, seed):
        from safetensors.torch import load_file
        cfg = json.loads((self.weights/'config.json').read_text())
        assert cfg['learnable_pe'] and cfg['batch_first'], cfg
        torch.manual_seed(seed)
        model = NicheformerClassifier(cfg, n_classes)
        src = load_file(self.weights/'model.safetensors')
        # not used: the template layer nicheformer.encoder_layer.* (a copy kept by upstream), the position-index buffer
        # nicheformer.pos and the masked-language-model head classifier_head.*
        state = {k[len('nicheformer.'):]: v for k, v in src.items()
                 if k.startswith('nicheformer.') and not k.startswith('nicheformer.encoder_layer.') and k != 'nicheformer.pos'}
        current = model.state_dict()
        need = [k for k in current if not k.startswith('head.')]
        missing = [k for k in need if k not in state or state[k].shape != current[k].shape]
        extra = [k for k in state if k not in current]
        if missing or extra:
            raise RuntimeError(f'Nicheformer weights do not match: missing {missing}, unexpected {extra}')
        model.load_state_dict({**current, **{k: state[k] for k in need}}, strict=True)
        for k in need:
            if not torch.equal(model.state_dict()[k], state[k]):
                raise RuntimeError(f'pretrained parameter was not loaded exactly: {k}')
        report = dict(model='Nicheformer', layers=cfg['nlayers'], heads=cfg['nheads'], hidden=cfg['dim_model'],
                      backbone_tensors_loaded_exactly=len(need),
                      classification_head='new linear on the mean final gene-token state')
        return model, report

    def forward(self, module, ids, pad, vals):
        return module(ids, pad)

    def layers(self, module):
        return module.encoder.layers

    def stub(self, module, x):
        return _Stub(self.layers(module)[0], x)

    def emb_keys(self):
        return ('embeddings.weight', 'positional_embedding.weight')

    def layer_prefix(self):
        return 'encoder.layers.'

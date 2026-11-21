"""UCE, Universal Cell Embeddings (Rosen et al. 2024), 4-layer model: a transformer encoder (PyTorch
nn.TransformerEncoder, post-normalisation, sinusoidal positions) over gene tokens given by fixed ESM2 protein
embeddings, ordered by chromosome and genomic position.  Gene tokens carry no expression value; expression enters
through how often a gene is sampled into the cell sentence.

Weights directory: species_offsets.pkl, species_chrom.csv, protein_embeddings/ and uce-100m/{config.json,
pytorch_model.bin} of the official release (Hugging Face minwoosun/uce-100m, minwoosun/uce-misc).  The model is
re-implemented from upstream snap-stanford/UCE model.py; every backbone tensor is loaded and compared exactly.  The
protein-embedding table is fixed (upstream does not train it): only its human rows are kept, as a buffer outside the
state dict (cached in <weights>/scdissect_human_tokens.pt on first use), so checkpoints hold the trained parameters only.
Encoding (upstream eval_data.py): 1024 genes drawn with replacement from the kept genes with p ~ log1p(counts)
(random generator seeded with (2026, cell index)), grouped by chromosome in random chromosome order, sorted by genomic
start within a chromosome, each chromosome opened by its chromosome token and closed by token 2, CLS first.
Readout: final CLS state (upstream passes it through its embedding decoder), new linear classifier.
One change from upstream: padding is masked with a boolean key mask (upstream adds the float 1 - mask to the attention
logits, so padding keys get +1 instead of being removed).  Cells differ in length only by their number of chromosomes."""
import json
import math
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .base import register
from .scgpt import ScGPT, _Stub

PAD, CHROM_CLOSE, CLS = 0, 2, 3
CHROM_OFFSET = 143574                       # upstream CHROM_TOKEN_OFFSET
SAMPLES, PAD_LENGTH = 1024, 1536
SIZE = 'uce-100m'


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'builtins' and name in ('dict', 'list', 'tuple', 'str', 'int', 'float'):
            return getattr(__import__('builtins'), name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def sinusoid(max_len, d):
    position = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2)*(-math.log(10000.0)/d))
    pe = torch.zeros(max_len, d)
    pe[:, 0::2] = torch.sin(position*div)
    pe[:, 1::2] = torch.cos(position*div)
    return pe


class UCEClassifier(nn.Module):
    def __init__(self, cfg, n_classes, table, lookup, pe):
        super().__init__()
        d = cfg['d_model']
        self.d_model = d
        self.register_buffer('table', table, persistent=False)       # L2-normalised protein embeddings (fixed)
        self.register_buffer('lookup', lookup, persistent=False)     # upstream token id -> row of table
        self.register_buffer('pe', pe, persistent=False)                # the checkpoint's sinusoidal positions
        self.encoder = nn.Sequential(nn.Linear(cfg['token_dim'], d), nn.GELU(), nn.LayerNorm(d))
        layer = nn.TransformerEncoderLayer(d, cfg['nhead'], cfg['d_hid'], cfg['dropout'], batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(layer, cfg['nlayers'], enable_nested_tensor=False)
        self.dropout = nn.Dropout(cfg['dropout'])
        self.head = nn.Linear(d, n_classes)

    def forward(self, ids, pad):
        src = self.table[self.lookup[ids]]
        x = self.dropout(self.encoder(src)*math.sqrt(self.d_model)+self.pe[:ids.shape[1]][None])
        h = self.transformer_encoder(x, src_key_padding_mask=pad)
        return self.head(h[:, 0]), h[:, 0]


@register
class UCE(ScGPT):
    name = 'uce'
    prefix = 'uc'
    value_arrays = ()
    special_positions = 1
    readout = 'final CLS token'
    head_prefixes = ('head.',)
    final_prefixes = ()
    batch = dict(train_micro=8, eval=32, measure=8, intervene=16, trace=8, reference=16)

    def __init__(self, weights=None):
        super().__init__(weights)
        self._genes = None

    @property
    def pad_id(self):
        return PAD

    @property
    def cls_id(self):
        return CLS

    def _human(self):
        """-> (protein-embedding row of every human gene symbol, chromosome code and start of every gene symbol)"""
        if self._genes is None:
            d = self.weights
            with open(d/'species_offsets.pkl', 'rb') as f:
                offset = _SafeUnpickler(f).load()['human']
            emb = torch.load(d/'protein_embeddings'/'Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt',
                             map_location='cpu', weights_only=True)
            index = {g.upper(): i+offset for i, g in enumerate(emb)}
            chrom = pd.read_csv(d/'species_chrom.csv')
            chrom['spec_chrom'] = pd.Categorical(chrom['species']+'_'+chrom['chromosome'])
            spec = chrom[chrom['species'] == 'human'].drop_duplicates('gene_symbol')
            pos = {str(g).upper(): (int(c), int(s)) for g, c, s in
                   zip(spec['gene_symbol'], spec['spec_chrom'].cat.codes, spec['start'])}
            self._genes = (offset, len(emb), index, pos)
        return self._genes

    # ---------------------------------------------------------------------------------------------- genes
    def gene_mapper(self):
        _, _, index, pos = self._human()

        def f(var_id, symbol):
            g = str(symbol).upper()
            return g if g in index and g in pos else None
        return f

    def panel_context(self, keys):
        _, _, index, pos = self._human()
        return dict(tok=np.array([index[k] for k in keys], dtype=np.int64),
                    chrom=np.array([pos[k][0] for k in keys], dtype=np.int64),
                    start=np.array([pos[k][1] for k in keys], dtype=np.int64))

    def allocate(self, N, maxlen):
        return {'uc_ids': ((N, PAD_LENGTH), np.int32, PAD)}

    def encode(self, arrays, c, cols, vals, total, ctx):
        rng = np.random.default_rng(np.random.SeedSequence([2026, c]))
        w = np.log1p(vals)
        choice = rng.choice(len(cols), size=SAMPLES, p=w/w.sum(), replace=True)
        chroms, starts, tok = ctx['chrom'][cols], ctx['start'][cols], ctx['tok'][cols]
        choice = choice[np.argsort(chroms[choice], kind='stable')]
        new_chrom = chroms[choice]
        uq = np.unique(new_chrom)
        rng.shuffle(uq)
        out = arrays['uc_ids']
        out[c, 0] = CLS
        i = 1
        for ch in uq:
            out[c, i] = int(ch)+CHROM_OFFSET
            i += 1
            loc = np.where(new_chrom == ch)[0]
            add = choice[loc[np.argsort(starts[choice[loc]], kind='stable')]]
            out[c, i:i+len(add)] = tok[add]
            i += len(add)
            out[c, i] = CHROM_CLOSE
            i += 1
        return i

    # --------------------------------------------------------------------------------------------- batches
    def batch_tensors(self, arrays, rows, device):
        rows = np.asarray(rows)
        L = int(arrays['length'][rows].max())
        ids = torch.as_tensor(np.asarray(arrays['uc_ids'][rows, :L]).astype(np.int64), device=device)
        return ids, ids.eq(PAD), None

    def gene_mask(self, ids, pad):
        return ~pad & ids.gt(CLS) & ids.lt(CHROM_OFFSET)         # protein-embedding tokens (special: 0-3, chromosomes)

    # ----------------------------------------------------------------------------------------------- model
    def _tokens(self, state):
        """fixed token table restricted to the special, human-gene and human-chromosome rows, L2-normalised"""
        cache = self.weights/'scdissect_human_tokens.pt'
        offset, n, _, pos = self._human()
        if cache.exists():
            t = torch.load(cache, map_location='cpu', weights_only=True)
            return t['table'], t['lookup']
        full = state['pe_embedding.weight']
        codes = sorted({c for c, _ in pos.values()})
        rows = torch.as_tensor([0, 1, 2, 3]+list(range(offset, offset+n))+[c+CHROM_OFFSET for c in codes])
        lookup = torch.zeros(full.shape[0], dtype=torch.long)
        lookup[rows] = torch.arange(len(rows))
        table = F.normalize(full[rows].float(), dim=1)
        tmp = cache.with_suffix(f'.tmp{np.random.randint(1 << 30)}')
        torch.save({'table': table, 'lookup': lookup, 'rows': rows}, tmp)
        tmp.replace(cache)
        return table, lookup

    def build(self, n_classes, seed):
        cfg = json.loads((self.weights/SIZE/'config.json').read_text())
        state = torch.load(self.weights/SIZE/'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
        table, lookup = self._tokens(state)
        torch.manual_seed(seed)
        model = UCEClassifier(cfg, n_classes, table, lookup, state['pos_encoder.pe'][:, 0].float().clone())
        current = model.state_dict()
        need = [k for k in current if not k.startswith('head.')]
        missing = [k for k in need if k not in state or state[k].shape != current[k].shape]
        if missing:
            raise RuntimeError(f'UCE weights incomplete: {missing}')
        unused = sorted({k.split('.')[0] for k in state if k not in current})
        if set(unused) - {'pos_encoder', 'decoder', 'binary_decoder', 'gene_embedding_layer', 'pe_embedding'}:
            raise RuntimeError(f'unexpected UCE tensors: {unused}')
        model.load_state_dict({**current, **{k: state[k] for k in need}}, strict=True)
        for k in need:
            if not torch.equal(model.state_dict()[k], state[k]):
                raise RuntimeError(f'pretrained parameter was not loaded exactly: {k}')
        dev = float((model.pe-sinusoid(PAD_LENGTH, cfg['d_model'])).abs().max())
        if dev > 1e-3:
            raise RuntimeError(f'checkpoint positions are not the upstream sinusoid (max deviation {dev})')
        report = dict(model='UCE-100M', layers=cfg['nlayers'], heads=cfg['nhead'], hidden=cfg['d_model'],
                      backbone_tensors_loaded_exactly=len(need), fixed_token_rows=int(table.shape[0]), position_deviation=dev,
                      classification_head='new linear on the final CLS token')
        return model, report

    def forward(self, module, ids, pad, vals):
        return module(ids, pad)

    def layers(self, module):
        return module.transformer_encoder.layers

    def stub(self, module, x):
        return _Stub(self.layers(module)[0], x)

    def emb_keys(self):
        return tuple(f'encoder.{i}.{t}' for i in (0, 2) for t in ('weight', 'bias'))

    def layer_prefix(self):
        return 'transformer_encoder.layers.'

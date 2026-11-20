"""A loaded model: adapter + torch module + its state (pretrained or fine-tuned) and classes.

    pre = sd.load('geneformer', data=ds)                    # pretrained backbone, new classifier
    ft  = sd.load('geneformer', checkpoint='runs/gf/seed42')  # fine-tuned run directory (best_model.pt + result.json)
"""
from pathlib import Path

import numpy as np
import torch

from . import adapters as A
from ._utils import environment, read_json, sha256


class Model:
    def __init__(self, adapter, module, n_classes, state, device, report=None, result=None, seed=42):
        self.adapter, self.module, self.n_classes = adapter, module, n_classes
        self.state = state                      # 'pretrained' or 'seed<k>' / a run name
        self.device, self.report, self.result, self.seed = device, report or {}, result, seed
        self.control = None                     # hooks.Control after hooks.install

    def __repr__(self):
        return f'Model({self.adapter.name}, {self.state}, {self.n_classes} classes)'

    @property
    def name(self):
        return self.adapter.name

    @property
    def finetuned(self):
        return self.state != 'pretrained'

    # convenience accessors used throughout the analyses
    def attention(self):
        return self.adapter.attention(self.module)

    def layers(self):
        return self.adapter.layers(self.module)

    @property
    def n_layers(self):
        return len(self.attention())

    @property
    def n_heads(self):
        return self.adapter.heads(self.attention()[0])[0]

    @property
    def hidden(self):
        return self.adapter.out_proj(self.attention()[0])[0].shape[-1]

    def batch(self, data, rows):
        return self.adapter.batch_tensors(data.arrays(self.adapter), rows, self.device)

    def gene_mask(self, ids, pad):
        return self.adapter.gene_mask(ids, pad)

    def forward(self, ids, pad, vals):
        return self.adapter.forward(self.module, ids, pad, vals)

    @torch.no_grad()
    def predict(self, data, rows, fp32=True, batch_size=None):
        """logits (N, classes) for the given cells, in the given order (length-sorted batches internally)"""
        self.module.eval()
        rows = np.asarray(rows)
        arr = data.arrays(self.adapter)
        bs = batch_size or self.adapter.batch['eval']
        order = np.argsort(arr['length'][rows], kind='stable')
        srt = rows[order]
        out = []
        for s in range(0, len(srt), bs):
            ids, pad, vals = self.batch(data, srt[s:s+bs])
            if fp32:
                logits = self.forward(ids, pad, vals)[0]
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = self.forward(ids, pad, vals)[0]
            out.append(logits.float().cpu().numpy())
        res = np.empty((len(rows), out[0].shape[1]), dtype=np.float32)
        res[order] = np.concatenate(out)
        return res

    def state_copy(self):
        return {k: v.detach().clone() for k, v in self.module.state_dict().items()}


def load(name, data=None, n_classes=None, checkpoint=None, weights=None, seed=42, device=None, state=None):
    """Load a model.

    name         registered model name ('geneformer', 'scgpt', 'scfoundation', or your own adapter)
    checkpoint   fine-tuned run directory (best_model.pt + result.json, as written by sd.finetune); omit for the
                 pretrained backbone with a new classifier (n_classes from data or n_classes)
    weights      pretrained weights directory (default $SCDISSECT_WEIGHTS/<name>)
    state        label of the model state in result files (default 'pretrained' or 'seed<seed>' of the run)"""
    ad = A.get(name, weights)
    device = environment(device)
    if checkpoint is None:
        if n_classes is None:
            if data is None:
                raise ValueError('give data= or n_classes= for a pretrained model')
            n_classes = len(data.classes)
        module, report = ad.build(n_classes, seed)
        return Model(ad, module.to(device).eval(), n_classes, state or 'pretrained', device, report, seed=seed)
    d = Path(checkpoint)
    result = read_json(d/'result.json')
    if 'checkpoint_sha256' in result and sha256(d/'best_model.pt') != result['checkpoint_sha256']:
        raise RuntimeError(f'{d}/best_model.pt does not match the checksum in result.json')
    seed = int(result.get('seed', seed))
    n = result['classes'] if isinstance(result['classes'], int) else len(result['classes'])
    module, report = ad.build(n, seed)
    module.load_state_dict(torch.load(d/'best_model.pt', map_location='cpu', weights_only=True), strict=True)
    return Model(ad, module.to(device).eval(), n, state or f'seed{seed}', device, report, result, seed)

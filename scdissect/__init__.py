"""scdissect: dissecting multi-head attention in fine-tuned single-cell foundation models.

    import scdissect as sd
    ds  = sd.Dataset.build(adata, 'data/pancreas', label='cell_type', split_by='study', test_groups=['Lawlor'])
    pre = sd.load('geneformer', data=ds)
    ft  = sd.finetune(pre, ds, seed=42, out='runs/gf/seed42')
    summary, cells = sd.measure.convergence(ft, ds)            # Section 3.1 of the paper
    ...
Command line: scdissect run config.yaml (see examples/config.yaml)."""
__version__ = '0.1.0'

from . import adapters
from .adapters import Adapter, register, registered
from .data import Dataset
from .model import Model, load
from .hooks import control, install
from . import hooks, measure, exchange, reference, ablate, inputs, trace, redirect, compare, results, summarize, report
from .check import check_adapter
from .finetune import finetune
from .results import Results, import_legacy

__all__ = ['Adapter', 'register', 'registered', 'Dataset', 'Model', 'load', 'finetune', 'control', 'install', 'hooks',
           'measure', 'exchange', 'reference', 'ablate', 'inputs', 'trace', 'redirect', 'compare', 'results', 'Results',
           'import_legacy', 'adapters', 'summarize', 'report', 'check_adapter', '__version__']

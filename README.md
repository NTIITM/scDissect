# scdissect

**Dissecting multi-head attention in fine-tuned single-cell foundation models.**

scdissect measures, intervenes on and compares the attention of single-cell foundation models fine-tuned for cell-type
annotation. Each analysis is one function that takes a model and an annotated dataset. The analyses follow Sections 3.1
to 3.6 of the accompanying paper:

| Section | Question | Module |
|---|---|---|
| 3.1 | Do the outputs of attention heads converge on cell type after fine-tuning? | `sd.measure` |
| 3.2 | Where does the convergence come from: the layer input, Q/K or V/O? | `sd.exchange` |
| 3.3 | How much do predictions depend on single layers, single heads, groups of heads and parameter groups? | `sd.ablate` |
| 3.4 | On misclassified cells, where does the wrong type come from? | `sd.trace`, `sd.inputs` |
| 3.5 | Can redirecting attention alone recover misclassified cells? | `sd.redirect` |
| 3.6 | Do different models agree on predictions, errors and attended genes? | `sd.compare` |

Geneformer, scGPT, scFoundation, tGPT, Nicheformer and UCE are built in. They cover encoder and decoder (causal)
architectures, post- and pre-normalisation, BERT, PyTorch and GPT-2 implementations of attention, and three kinds of gene
input: rank-ordered tokens, tokens with expression values, and expression-weighted samples of protein-embedding tokens. Any transformer model can be
added by writing one adapter class (see [Adding a model](docs/adding_a_model.md)).

## Installation

```bash
pip install "scdissect[all] @ git+https://github.com/NTIITM/scDissect.git"
# or from a clone: git clone https://github.com/NTIITM/scDissect.git && cd scDissect && pip install -e ".[all]"
scdissect download geneformer           # Hugging Face; set HF_ENDPOINT to use a mirror
scdissect download scfoundation
scdissect download tgpt
scdissect download nicheformer
scdissect download uce                  # the 4-layer UCE (uce-100m)
scdissect download scgpt --source /path/to/scGPT_human    # the official whole-human checkpoint (Google Drive)
```

Weights are fetched from the official sources and checked against the SHA-256 checksums of the versions used in the
paper; they are stored in `$SCDISSECT_WEIGHTS` (default `~/.scdissect/weights`). Python 3.9 or later and PyTorch 2.1
or later are required; a GPU is needed for the built-in models.

## Quick start: Python

```python
import anndata, scdissect as sd

adata = anndata.read_h5ad('pancreas.h5ad')               # raw counts
ds = sd.Dataset.build(adata, 'data/pancreas', label='cell_type',
                      split_by='study', test_groups=['Lawlor'],   # cross-source test set
                      covariates=['study'])

pre = sd.load('geneformer', data=ds)                     # pretrained backbone + new classifier
ft = sd.finetune(pre, ds, seed=42, out='runs/geneformer/seed42')  # the paper's protocol (lr 1e-5)

summary, per_cell = sd.measure.convergence(ft, ds)          # 3.1: per layer cell-type share, head similarity ...
effects = sd.exchange.decompose(pre, ft, ds)                # 3.2: layer input vs Q/K vs V/O
ref, _ = sd.reference.fit(ft, ds)                           # training-cell reference used by 3.3-3.6
att, _ = sd.ablate.attention(ft, ds, ref)                   # 3.3: uniform attention, single heads
errors, _ = sd.trace.errors(ft, ds, ref, att)               # 3.4: head votes, inheritance
redirected, _ = sd.redirect.tilt(ft, ds, ref, att)          # 3.5: attention redirected towards the true type
```

Low-level access to attention, for your own experiments:

```python
with sd.control(ft) as ctl:
    ids, pad, vals = ft.batch(ds, ds['test'][:16])
    ctl.set_batch(pad, ft.gene_mask(ids, pad))
    ctl.uniform = {10}                         # layer 11 attends uniformly to the cell's genes
    ctl.record = set(range(ft.n_layers))       # record received attention in every layer
    logits, rep = ft.forward(ids, pad, vals)
received = ctl.rec[17]['received']             # (cells, heads, positions)

with sd.hooks.zero_heads(ft, [(17, 3)]):       # remove head 3 of layer 18
    logits, rep = ft.forward(ids, pad, vals)
```

To add a model to a dataset that is already encoded, keep the gene panel and run `ds.add_model('tgpt')`. Use
`sd.Dataset.mirror(src, dst)` first when the source directory should stay untouched.

## Quick start: one command

```bash
scdissect run config.yaml          # every analysis, every model, every seed; resumable, one worker per GPU
scdissect status config.yaml
scdissect report results/pancreas  # summary tables and figures -> results/pancreas/report.html
```

A configuration lists the datasets, models, seeds and analyses ([examples/config.yaml](examples/config.yaml)). Results
are written per dataset:

```
results/pancreas/
  runs/<model>/seed<k>/                  fine-tuned checkpoints, logits, training history
  reference/<model>/<state>.npz          training-cell reference
  test/<model>/<state>/<analysis>.npz    per-cell results;  .json: summary, checks, versions
  test/compare/*.csv                     cross-model tables (3.6)
  test/summary/*.csv                     per-section statistics
  report.html
```

`state` is `pretrained` or `seed<k>`. Every analysis checks its own assumptions while it runs. For example, the
explicit attention must reproduce the native forward pass, and the head outputs must add up to the attention output.
An analysis stops when a check fails.

## Typical uses

* **Checking predictions of an annotation model.** `sd.compare` lists cells that all fine-tuned models misclassify
  into the same type (`shared_profile.csv.gz`). Such errors concentrate between related types and are candidates for
  expert review.
* **Interpreting attention-derived genes.** `sd.compare.attention_patterns` and `marker_recovery` show whether a
  gene ranked high by one model's attention is also ranked high by other models. A gene that only one model ranks high
  should be interpreted with caution.
* **Evaluating a new foundation model.** Write an adapter, run `scdissect check-adapter`, then run the same analyses
  and compare the new model with the built-in models.

## Reproducing the paper

`reproduce/` regenerates the paper's statistics from the result store. `tests/paper_equivalence.py` compares the toolkit
with the original analysis code on the same cells: the encoded inputs, the predictions and every analysis output.
See [docs/reproduce.md](docs/reproduce.md).

## Licence

MIT for scdissect. `scdissect/third_party` contains unmodified model code under its own licence: scGPT (MIT) and
scFoundation (Apache-2.0). Model weights are not distributed; they follow the licences of their providers.

## Citation

Luo H, Zhang X, Liu L, Wu D, Zhang D, Wang J, Yu G. Mechanistic dissection of attention routing and error propagation
in fine-tuned single-cell foundation models. *Bioinformatics* (under review).

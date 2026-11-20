# API reference

All analyses take a `Model` (from `sd.load` or `sd.finetune`) and a `Dataset`. Each returns a pair: per-cell arrays (a
dict of numpy arrays, saved as `.npz`) and a summary (a dict, saved as `.json`). The exception is `measure.convergence`
and `measure.divergence`, which return `(summary, arrays)`. `split` selects the evaluation cells (`'test'` by default),
and `cells=N` runs on a random subset of N cells.

## Data and models

| Call | Returns |
|---|---|
| `Dataset.build(adata, out, label, split=… \| split_by=…, test_groups=…, covariates=…, models=…)` | encoded dataset directory (see `scdissect/data.py`) |
| `Dataset(path)` | open a dataset; `.labels`, `.classes`, `['train']`, `.arrays(model)`, `.covariate()`, `.panel_expression()` |
| `load(name, data=…)` / `load(name, checkpoint=run_dir)` | pretrained model with a new classifier / fine-tuned model |
| `finetune(pre, data, seed, out, protocol=None)` | fine-tuned `Model`; writes `best_model.pt`, `result.json`, logits |
| `Model.predict(data, rows)` | logits, FP32 |

## Analyses

| Section | Call | Per-cell arrays | Summary |
|---|---|---|---|
| 3.1 | `measure.convergence(model, data)` | `cells`, `write_ratio`, `erank` (cells × layers) | per layer: `head_cka`, `label_r2` (cell-type share), `group_beyond` (covariate share beyond type), `tokens_beyond`, `write_ratio`, `erank`; `checks` |
| 3.1 | `measure.divergence(model, data)` | `jsd` (cells × layers) | per layer mean pairwise JSD between heads |
| 3.2 | `exchange.decompose(pre, ft, data)` | — | per layer: CKA and cell-type share for the 8 combinations of input × Q/K × V/O; main effects `input`, `qk`, `vo`, `interaction`, `total` |
| 3.2 | `exchange.hybrid(pre, ft, data, group)` | — | per configuration and layer: head similarity and cell-type share of whole-model hybrids (`comp`, `split`, `depth`) |
| ref | `reference.fit(model, data)` | linear readout, markers, typical attention patterns, head probes, training representations | training accuracy of readout and probes |
| 3.3 | `ablate.attention(model, data, ref, layers=True)` | `<readout>_base`, `_uniform_all`, `_uniform_layer` (layers × cells), `_head` (layers × heads × cells), `_margin`, `_second` | accuracy, checks |
| 3.3 | `ablate.head_groups(ft, data, ref, att)` | predictions with each set of ten heads removed | the sets |
| 3.3 | `ablate.revert(ft, pre, data)` | predictions with parameter groups reverted | macro F1 per group |
| 3.4 | `inputs.fit(data)` | `score_<method>` for six input-only classifiers | test accuracy |
| 3.4 | `trace.errors(model, data, ref, att)` | `votes` (cells × late layers × heads), `agreement`, `similarity` (cells × layers × classes), `knn` | — |
| 3.4 | `trace.summarize(tr, finetuned, pre_tr, inp, att)` | — | `vote_B`, `vote_A`, `inherited_share`, `vote_B_inherited`, input favour histogram, bias by layer |
| 3.5 | `redirect.tilt(model, data, ref, att)` | predictions under the tilt to A, the placebo C and the own class, for all heads and the top-10 heads; manipulation check | rates |
| 3.5 | `redirect.summarize(rd, groups)` | — | `true_rate`, `placebo_rate`, `specific` per group; collateral damage |
| 3.6 | `compare.run(results, data, split, models)` | — | `agreement.csv`, `pairwise_agreement.csv`, `error_fate.csv`, `shared_votes.csv`, `representations.csv`, `attention_patterns.csv`, `marker_recovery.csv`, `shared_profile.csv.gz`, `redirect_shared.csv` |

`readout` is `lin` (the linear readout of the reference) or `own` (the trained classifier; fine-tuned models only).

## Definitions and defaults (as in the paper)

* **Head output.** The gene-query mean of a head's attention rows, applied to V and to that head's slice of W_O.
* **Late layers.** The last third of the layers.
* **Model error (3.6).** The majority vote of the seeds differs from the label. When all seeds differ, the first seed's
  prediction counts.
* **Shared error.** All models are wrong and predict the same type B.
* **Tilt.** Every query's score to gene key k increases by α(log(T_k+ε) − log(a_k+ε)), with α = 1 and ε = 10⁻³.
* **Same-layer control.** Each head of a set is replaced by another head of the same layer. There are 20 draws.
* **Minimum cell counts.** Error fate needs at least 5 cells per group. Head votes on shared or one-model errors need
  at least 10. The confidence-controlled head effect needs at least 20 cells per quintile.
* **Markers.** The 50 genes with the largest difference in detection frequency between a type and the other types.
  They are computed from the training cells, not taken from a curated list.

## Low-level

* `hooks.install(model)` / `control(model)` switch interventions on and off:
  * `uniform`: uniform attention.
  * `tilt`: redirect attention towards a target pattern.
  * `record` and `heads`: store the received attention and the head outputs.
* `hooks.Inputs(model)` records layer inputs.
* `hooks.suffix(model, l, x)` runs the network from a cached input.
* `hooks.zero_heads(model, [(layer, head)])` removes heads.
* `hooks.mixed_state(base, other, parts, selected)` swaps parameter groups.
* `check_adapter(name, data)` verifies an adapter.

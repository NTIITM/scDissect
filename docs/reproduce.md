# Reproducing the paper

The paper's results were computed with the analysis code in `unified_20261109`. scdissect is a reorganisation of that
code, and the reorganisation did not change any algorithm. Two kinds of checks support this.

**Equivalence on the same cells.** `tests/paper_equivalence.py` runs the original scripts and the toolkit on the same
cells and compares every output:

```bash
export PAPER_CODE=.../unified_20261109  PAPER_STORE=.../store  SCRATCH=/tmp/scdissect_eq
python tests/paper_equivalence.py data tsBladder                  # encoded inputs, rebuilt from the AnnData source
python tests/paper_equivalence.py logits geneformer MS_donor 42   # fine-tuned predictions
python tests/paper_equivalence.py analyses scgpt MS_donor seed42  # Sections 3.1-3.5 on a subset of cells
python tests/paper_equivalence.py inputs MS_donor                 # input-only classifiers
```

**Statistics from the full results.** `reproduce/paper_statistics.py` imports the paper's result store into the
scdissect layout, with `scdissect import-paper`. It then recomputes the summary tables with `scdissect.summarize` and
`scdissect.compare`, and compares the key statistics with the values reported in the paper.

Rerunning everything from scratch takes several hundred GPU-hours: 17 datasets, three models, three seeds and all
analyses. Use `scdissect run` with the datasets of interest. Fine-tuning on a GPU is not bit-wise deterministic, so a
rerun reproduces the statistics but not every individual prediction.

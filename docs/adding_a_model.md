# Adding a model

scdissect reaches a model only through an **adapter**: a subclass of `scdissect.Adapter` that tells the analyses how
to encode cells, run the model and find the attention modules. Once the adapter is registered, every analysis and the
`scdissect run` pipeline work with the model unchanged.

A complete, runnable example is [`examples/toy_adapter.py`](../examples/toy_adapter.py). It is a small transformer
built on `torch.nn.TransformerEncoder`, and the CPU test suite runs on it.

## What to implement

| Method | Contract |
|---|---|
| `gene_mapper()` | `f(var_id, symbol)`. Returns the model's key for a dataset gene, or `None` if the model does not know the gene |
| `panel_context(keys)`, `allocate(N, maxlen)`, `encode(arrays, c, cols, vals, total, ctx)` | Encode cell `c` from its kept panel columns, raw counts and panel total. Returns the number of positions used |
| `batch_tensors(arrays, rows, device)` | Returns `(ids, pad, vals)`. `pad` is True at padding |
| `gene_mask(ids, pad)` | True at gene positions. Special tokens and padding are False |
| `build(n_classes, seed)` | Loads the pretrained backbone and adds a new classifier initialised with `torch.manual_seed(seed)` |
| `forward(module, ids, pad, vals)` | Returns `(logits, readout representation)` |
| `layers(module)`, `attention(module)` | The mutable list of transformer layers, and their attention modules |
| `heads(att)`, `qk(att, x)`, `v(att, x)`, `out_linear(att)` | Head count and size. Q, K and V as `(B, H, L, dh)`. The output projection |
| `hook_input(att, fn)`, `hook_output(att, fn)` | Call `fn` with the FP32 layer input, or with the output of the output projection |
| `patch(att, attend)` | Replace the module's forward. Use `attend(x)`'s context `(B, H, L, dh)` when it is not `None` |
| `stub(module, x)` | A module that stands in for a layer and returns the cached hidden states `x` |
| `parts(module)` | Parameter groups `emb`, `qk<i>`, `v<i>`, `o<i>`, `ln<i>`, `mlp<i>` as (state-dict key, row slice) |

Models built on `torch.nn.MultiheadAttention` can copy the attention methods of the toy adapter unchanged. Models
built on Hugging Face BERT can copy them from `scdissect/adapters/geneformer.py`.

## Register and verify

```python
from scdissect import Adapter, register

@register
class MyModel(Adapter):
    name = 'mymodel'
    prefix = 'mm'          # file prefix of the encoded arrays
    ...
```

```bash
scdissect build-data cells.h5ad data/cells --label cell_type --split split --models mymodel geneformer
scdissect check-adapter mymodel data/cells
```

`check-adapter` runs the following checks on real cells:

- The explicit attention reproduces the native forward pass.
- In every layer, the head outputs add up to the attention output.
- Running the network from a cached layer input reproduces the representation.
- The parameter groups cover every parameter upstream of the readout.
- Removing heads and swapping parameters leave the model unchanged afterwards.
- Uniform attention changes the output.

All analyses rely on these properties.

To use the model with `scdissect run`, list the file under `plugins:` in the configuration.

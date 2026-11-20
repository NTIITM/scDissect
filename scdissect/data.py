"""Datasets: one directory per dataset with the encoded inputs of every model, labels, splits and the panel expression.

Dataset.build(adata, out, ...) creates the directory from an AnnData object with raw counts; Dataset(out) opens it.
The gene panel is the set of genes that every selected model can represent (genes mapping to the same model gene are
dropped), so all models see the same genes.  Cells with more than max_positions - 2 expressed panel genes keep the most
highly expressed ones (ties: lower panel index).  The layout is that of the paper's data directories, so those open
directly with Dataset(path)."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import adapters as A
from ._utils import read_json, sha256, write_json

SPLITS = ('train', 'val', 'test', 'test_iid')


class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = read_json(self.path/'manifest.json')
        self.labels = np.load(self.path/'labels.npy')
        self.splits = {s: np.load(self.path/f'{s}.npy') for s in SPLITS if (self.path/f'{s}.npy').exists()}
        self.classes = list(self.manifest['classes'])
        self._arrays = {}

    def __repr__(self):
        sizes = ', '.join(f'{k}={len(v)}' for k, v in self.splits.items())
        return f'Dataset({self.name!r}, {len(self.labels)} cells, {len(self.classes)} classes, {sizes})'

    @property
    def name(self):
        return self.manifest.get('dataset', self.path.name)

    def __getitem__(self, split):
        return self.splits[split]

    @property
    def train_classes(self):
        return np.unique(self.labels[self.splits['train']])

    def arrays(self, adapter):
        """memory-mapped encoded inputs of one model plus 'length' (used positions per cell)"""
        ad = A.get(adapter)
        if ad.prefix not in self._arrays:
            out = {}
            for k in (f'{ad.prefix}_ids',)+tuple(ad.value_arrays):
                out[k] = np.load(self.path/f'{k}.npy', mmap_mode='r')
            out['length'] = np.load(self.path/f'{ad.prefix}_ids_len.npy')
            self._arrays[ad.prefix] = out
        return self._arrays[ad.prefix]

    def covariate(self, name=None):
        """per-cell technical covariate (donor, study, batch ...); None if the dataset has none"""
        if name is not None and (self.path/'covariates'/f'{name}.npy').exists():
            return np.load(self.path/'covariates'/f'{name}.npy', allow_pickle=False)
        p = self.path/'group_ids.npy'
        return np.load(p) if p.exists() and name is None else None

    def panel_expression(self):
        """raw counts of all panel genes (cells x genes, CSR), before the position cap"""
        from scipy import sparse
        return sparse.load_npz(self.path/'panel_expression.npz')

    def panel_genes(self):
        return list(self.manifest.get('panel_symbols', []))

    def panel_tokens(self, adapter):
        """token of every panel column for one model (-1 where absent), or None for datasets built before this was stored"""
        p = self.path/f'{A.get(adapter).prefix}_panel_tokens.npy'
        return np.load(p) if p.exists() else None

    def add_model(self, model, weights=None, verbose=True):
        """encode this dataset for one more model without changing the panel: genes the model lacks are left out of its
        input only (two panel genes mapping to the same model gene are both left out).  Writes into this directory."""
        ad = A.get(model, weights)
        x = self.panel_expression().tocsr()
        x.sort_indices()
        symbols = self.manifest['panel_symbols']
        ids = self.manifest.get('panel_ids', symbols)
        f = ad.gene_mapper()
        keys = [f(i, s) for i, s in zip(ids, symbols)]
        seen = defaultdict(list)
        for j, k in enumerate(keys):
            if k is not None:
                seen[k].append(j)
        ok = np.array(sorted(j for v in seen.values() if len(v) == 1 for j in v), dtype=np.int64)
        sub_ctx = ad.panel_context([keys[j] for j in ok])
        G = x.shape[1]
        ctx = {}
        for k, v in sub_ctx.items():                    # expand to all panel columns (unused entries are never read)
            v = np.asarray(v)
            full = np.zeros((G,)+v.shape[1:], dtype=v.dtype)
            full[ok] = v
            ctx[k] = full
        usable = np.zeros(G, bool)
        usable[ok] = True
        N, maxlen = x.shape[0], int(self.manifest.get('max_positions', 1024))
        ngenes = maxlen-2
        totals = np.load(self.path/'panel_totals.npy')
        mm = {}
        for f_ in [f'{k}.npy' for k in ad.allocate(1, 1)]+[f'{ad.prefix}_ids_len.npy', f'{ad.prefix}_panel_tokens.npy']:
            if (self.path/f_).is_symlink():
                (self.path/f_).unlink()                   # never write through a link into the source dataset
        for k, (shape, dt, fill) in ad.allocate(N, maxlen).items():
            mm[k] = np.lib.format.open_memmap(self.path/f'{k}.npy', mode='w+', dtype=dt, shape=shape)
            mm[k][:] = fill
        lengths = np.zeros(N, dtype=np.int64)
        for c in range(N):
            lo, hi = x.indptr[c], x.indptr[c+1]
            cols, vals = x.indices[lo:hi], np.asarray(x.data[lo:hi], dtype=np.float64)
            keep = usable[cols]
            cols, vals = cols[keep], vals[keep]
            if len(cols) > ngenes:
                order = np.lexsort((cols, -vals))[:ngenes]
                sel = np.sort(order)
                cols, vals = cols[sel], vals[sel]
            if len(cols) == 0:
                raise ValueError(f'cell {c} expresses no gene known to {ad.name}')
            lengths[c] = ad.encode(mm, c, cols, vals, totals[c], ctx)
        for k in mm:
            mm[k].flush()
        np.save(self.path/f'{ad.prefix}_ids_len.npy', lengths)
        tok = ad.panel_tokens(ctx)
        tok = np.where(usable, tok, -1)
        np.save(self.path/f'{ad.prefix}_panel_tokens.npy', tok)
        self.manifest.setdefault('added_models', {})[ad.name] = dict(panel_genes_known=int(usable.sum()), panel_genes=int(G))
        write_json(self.path/'manifest.json', self.manifest)
        self._arrays.pop(ad.prefix, None)
        if verbose:
            print(f'{self.name}: added {ad.name} ({int(usable.sum())}/{G} panel genes known to the model)', flush=True)
        return self

    @classmethod
    def mirror(cls, source, out):
        """a writable copy of a dataset directory made of symbolic links (e.g. to add a model to a read-only dataset)"""
        import os
        source, out = Path(source).resolve(), Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for p in source.iterdir():
            dst = out/p.name
            if p.name == 'manifest.json':
                if not dst.exists():
                    dst.write_text(p.read_text())
            elif not dst.exists():
                os.symlink(p, dst)
        return cls(out)

    # ------------------------------------------------------------------------------------------------ build
    @classmethod
    def build(cls, adata, out, label, split=None, split_by=None, test_groups=None, iid_groups=None, val_fraction=0.1,
              covariates=(), gene_symbols=None, gene_ids=None, counts_layer=None, models=('geneformer', 'scgpt', 'scfoundation'),
              weights=None, classes=None, max_positions=1024, seed=0, name=None, verbose=True):
        """Encode an AnnData object for the given models.

        adata         cells x genes with raw counts in .X (or in .layers[counts_layer])
        label         .obs column with the cell type
        split         .obs column with values train / val / test (/ test_iid), or {split: integer row indices}
        split_by      alternatively: .obs column (e.g. 'study' or 'donor'); cells whose value is in test_groups form the
                      test set (cross-source), cells in iid_groups an optional test_iid set; the remaining cells are split
                      into train / val (val_fraction, stratified by label, random generator seeded with seed)
        covariates    .obs columns stored for the technical-variation measures (the first is the default covariate)
        gene_symbols  .var column with gene symbols (default: var_names); gene_ids: .var column with Ensembl ids
        weights       {model: weights directory} for models whose weights are not in the default location
        classes       order of the label categories (default: sorted)"""
        from scipy import sparse
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        weights = weights or {}
        ads = [A.get(m, weights.get(m) if isinstance(m, str) else None) for m in models]
        # ---- labels and splits
        lab = adata.obs[label].astype(str).to_numpy()
        classes = list(classes) if classes is not None else sorted(np.unique(lab).tolist())
        cpos = {c: i for i, c in enumerate(classes)}
        labels = np.array([cpos.get(c, -1) for c in lab], dtype=np.int64)
        splits = _splits(adata, labels, split, split_by, test_groups, iid_groups, val_fraction, seed)
        # ---- counts and gene mapping
        x = adata.layers[counts_layer] if counts_layer else adata.X
        x = sparse.csr_matrix(x, dtype=np.float64)
        x.eliminate_zeros()
        if not (np.isfinite(x.data).all() and (x.data >= 0).all()):
            raise ValueError('expression must be non-negative raw counts')
        if not np.allclose(x.data, np.rint(x.data)):
            raise ValueError('expression is not integer counts; pass counts_layer= with raw counts')
        symbols = (adata.var[gene_symbols] if gene_symbols else adata.var_names).astype(str).to_numpy()
        var_ids = (adata.var[gene_ids] if gene_ids else adata.var_names).astype(str).to_numpy()
        maps = {ad.name: [f(v, s) for v, s in zip(var_ids, symbols)] for ad in ads for f in (ad.gene_mapper(),)}
        mapped = [i for i in range(adata.n_vars) if all(maps[k][i] is not None for k in maps)]
        collide = set()
        for k in maps:
            seen = defaultdict(list)
            for i in mapped:
                seen[maps[k][i]].append(i)
            collide |= {i for v in seen.values() if len(v) > 1 for i in v}
        panel = np.array([i for i in mapped if i not in collide], dtype=np.int64)
        x = x[:, panel].tocsr()
        x.sort_indices()
        N, G = x.shape
        totals = np.asarray(x.sum(1)).ravel()
        n_expr = np.diff(x.indptr)
        if (n_expr == 0).any():
            raise ValueError(f'{int((n_expr == 0).sum())} cells express no panel gene; remove them first')
        # ---- encode
        ngenes = max_positions-2
        ctx = {ad.name: ad.panel_context([maps[ad.name][i] for i in panel]) for ad in ads}
        mm = {}
        for ad in ads:
            for k, (shape, dt, fill) in ad.allocate(N, max_positions).items():
                mm[k] = np.lib.format.open_memmap(out/f'{k}.npy', mode='w+', dtype=dt, shape=shape)
                mm[k][:] = fill
        lengths = {ad.name: np.zeros(N, dtype=np.int64) for ad in ads}
        for c in range(N):
            lo, hi = x.indptr[c], x.indptr[c+1]
            cols, vals = x.indices[lo:hi], x.data[lo:hi]
            if len(cols) > ngenes:
                order = np.lexsort((cols, -vals))[:ngenes]            # highest expression, ties: lower panel index
                keep = np.sort(order)
                cols, vals = cols[keep], vals[keep]
            for ad in ads:
                lengths[ad.name][c] = ad.encode(mm, c, cols, vals, totals[c], ctx[ad.name])
            if verbose and c and c % 20000 == 0:
                print(f'encoded {c}/{N} cells', flush=True)
        for k in mm:
            mm[k].flush()
        for ad in ads:
            np.save(out/f'{ad.prefix}_ids_len.npy', lengths[ad.name])
            np.save(out/f'{ad.prefix}_panel_tokens.npy', ad.panel_tokens(ctx[ad.name]))
        np.save(out/'labels.npy', labels)
        for s, rows in splits.items():
            np.save(out/f'{s}.npy', np.asarray(rows, dtype=np.int64))
        covs = [covariates] if isinstance(covariates, str) else list(covariates)
        if covs:
            (out/'covariates').mkdir(exist_ok=True)
            for cv in covs:
                np.save(out/'covariates'/f'{cv}.npy', np.asarray(adata.obs[cv].astype(str).to_numpy(), dtype=str))
            np.save(out/'group_ids.npy', np.asarray(adata.obs[covs[0]].astype(str).to_numpy(), dtype=str))
        np.save(out/'cell_names.npy', np.asarray(adata.obs_names.astype(str).to_numpy(), dtype=str))
        np.save(out/'n_expressed.npy', n_expr)
        np.save(out/'panel_totals.npy', totals)
        sparse.save_npz(out/'panel_expression.npz', x)
        q = lambda v: np.quantile(v, [0, .25, .5, .75, .9, 1]).tolist()
        write_json(out/'manifest.json', dict(
            dataset=name or out.name, classes=classes, cells=int(N), split_cells={s: int(len(r)) for s, r in splits.items()},
            models=[ad.name for ad in ads], source_genes=int(adata.n_vars), mapped_all_models=len(mapped),
            dropped_collisions=len(collide), panel_genes=int(G), unmapped={k: int(sum(v is None for v in maps[k])) for k in maps},
            panel_symbols=[str(symbols[i]) for i in panel], panel_ids=[str(var_ids[i]) for i in panel], max_positions=max_positions, max_genes=ngenes,
            truncated_fraction={s: float((n_expr[r] > ngenes).mean()) for s, r in splits.items()},
            expressed_gene_quantiles={s: q(n_expr[r]) for s, r in splits.items()}, covariates=covs, label_column=label,
            split=split if isinstance(split, str) else ('split_by:'+str(split_by) if split_by else 'given indices'),
            unlabelled_cells=int((labels < 0).sum())))
        if verbose:
            print(f'{out.name}: {N} cells, panel {G} genes (mapped {len(mapped)}, collisions {len(collide)})', flush=True)
        return cls(out)


def _splits(adata, labels, split, split_by, test_groups, iid_groups, val_fraction, seed):
    N = len(labels)
    if isinstance(split, dict):
        return {k: np.asarray(v, dtype=np.int64) for k, v in split.items()}
    if split is not None:
        col = adata.obs[split].astype(str).to_numpy()
        out = {s: np.flatnonzero(col == s) for s in SPLITS if (col == s).any()}
        missing = {'train', 'val', 'test'}-set(out)
        if missing:
            raise ValueError(f'split column {split!r} lacks {sorted(missing)}')
        return out
    if split_by is None or test_groups is None:
        raise ValueError('give split= (column or indices) or split_by= with test_groups=')
    grp = adata.obs[split_by].astype(str).to_numpy()
    test = np.isin(grp, [str(g) for g in np.atleast_1d(test_groups)])
    iid = np.isin(grp, [str(g) for g in np.atleast_1d(iid_groups)]) if iid_groups is not None else np.zeros(N, bool)
    rest = np.flatnonzero(~test & ~iid)
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(labels[rest]):
        r = rest[labels[rest] == c]
        val.extend(rng.choice(r, int(round(len(r)*val_fraction)), replace=False).tolist())
    val = np.sort(np.array(val, dtype=np.int64))
    out = {'train': np.setdiff1d(rest, val), 'val': val, 'test': np.flatnonzero(test)}
    if iid.any():
        out['test_iid'] = np.flatnonzero(iid)
    return out


def describe(data):
    """short dictionary for reports"""
    m = data.manifest
    return dict(dataset=data.name, cells=m.get('cells'), classes=len(data.classes), panel_genes=m.get('panel_genes'),
                splits={k: int(len(v)) for k, v in data.splits.items()})


def fingerprint(data):
    return sha256(Path(data.path)/'manifest.json')

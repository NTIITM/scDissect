"""Equivalence of scdissect with the code that produced the paper's results (unified_20261109).  Run on the machine that
holds the paper's store.  Each check runs the original script (in a scratch copy of the store, quick 'smoke' subsets)
and the toolkit on the same cells, and compares the outputs.

usage: python tests/paper_equivalence.py CHECK [args]     CHECK in data | logits | analyses | inputs
  data DATASET                     rebuild the encoded inputs of an extended dataset from its AnnData source
  logits ARCH DATASET SEED [N]     fine-tuned predictions vs the stored test logits
  analyses ARCH DATASET STATE [N]  Sections 3.1-3.5 on N cells (original scripts in smoke mode)
  inputs DATASET [SPLIT]           input-only classifiers vs the stored results
Environment: PAPER_CODE (unified_20261109 directory), PAPER_STORE (its store), SCRATCH (writable directory)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scdissect as sd                                                         # noqa: E402

CODE = Path(os.environ.get('PAPER_CODE', '/home/common1/hwluo/project/MH-CAL/models/unified_20261109'))
STORE = Path(os.environ.get('PAPER_STORE', '/mnt/nfs/hwluo/MH-CAL/unified_20261109'))
SCRATCH = Path(os.environ.get('SCRATCH', '/mnt/nfs/hwluo/tmp/scdissect_eq'))
PY = os.environ.get('PAPER_PYTHON', sys.executable)
REPORT = {}


def close(name, a, b, tol=1e-5, rel=True):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, (name, a.shape, b.shape)
    d = np.nanmax(np.abs(a-b)) if a.size else 0.0
    scale = max(np.nanmax(np.abs(b)), 1e-12) if rel and b.size else 1.0
    ok = bool(d/scale <= tol) and bool((np.isnan(a) == np.isnan(b)).all())
    REPORT[name] = dict(max_abs_diff=float(d), rel=float(d/scale), ok=ok)
    print(f'{"OK " if ok else "BAD"} {name}: max |diff| {d:.3g} (rel {d/scale:.3g})', flush=True)
    return ok


def equal(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = a.shape == b.shape and bool((a == b).all())
    frac = float((a == b).mean()) if a.shape == b.shape else 0.0
    REPORT[name] = dict(equal=ok, agreement=frac)
    print(f'{"OK " if ok else "BAD"} {name}: identical {ok} (agreement {frac:.6f})', flush=True)
    return ok


def scratch_store():
    """writable store mirror: data and runs linked, outputs written here"""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for k in ('data', 'runs'):
        if not (SCRATCH/k).exists():
            os.symlink(STORE/k, SCRATCH/k)
    (SCRATCH/'ext').mkdir(exist_ok=True)
    for k in ('data', 'runs'):
        pass
    return SCRATCH


def legacy(script, *args, env=None):
    e = dict(os.environ, MHCAL_STORE=str(scratch_store()), **(env or {}))
    t0 = time.time()
    r = subprocess.run([PY, script, *args], cwd=CODE, env=e, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise RuntimeError(f'{script} failed')
    print(f'   legacy {script} {" ".join(args)} {time.time()-t0:.0f}s', flush=True)


# ------------------------------------------------------------------------------------------------------- checks
def check_data(dataset):
    import anndata
    nd = CODE.parent/'loss_search_20261031'/'nd_assets'
    with np.load(nd/'scgpt'/dataset/'prepared.npz', allow_pickle=False) as f:
        ref = {k: f[k] for k in ('cell_names', 'labels', 'train', 'val', 'test', 'test_iid')}
    rman = json.loads((nd/'scgpt'/dataset/'manifest.json').read_text())
    if isinstance(rman['classes'], str):
        import ast
        rman['classes'] = ast.literal_eval(rman['classes'])
    a = anndata.read_h5ad(nd/f'{dataset}.h5ad')
    a = a[a.obs_names.get_indexer(ref['cell_names'])].copy()
    out = SCRATCH/'data_rebuilt'/dataset
    t0 = time.time()
    ds = sd.Dataset.build(a, out, label='label', split={s: ref[s] for s in ('train', 'val', 'test', 'test_iid')},
                          classes=rman['classes'], gene_symbols='gene_name' if 'gene_name' in a.var else None, gene_ids='ensembl',
                          name=dataset, verbose=False)
    print(f'   built in {time.time()-t0:.0f}s', flush=True)
    old = STORE/'data'/dataset
    equal('data/labels', ds.labels, np.load(old/'labels.npy'))
    for k in ('gf_ids', 'sg_ids', 'sg_vals', 'sf_ids', 'sf_vals', 'gf_ids_len', 'sg_ids_len', 'sf_ids_len', 'n_expressed', 'panel_totals'):
        equal(f'data/{k}', np.load(out/f'{k}.npy'), np.load(old/f'{k}.npy'))
    old_m = json.loads((old/'manifest.json').read_text())
    equal('data/panel_symbols', np.array(ds.manifest['panel_symbols']), np.array(old_m['panel_symbols']))


def check_logits(arch, dataset, seed, n=256):
    data = sd.Dataset(STORE/'data'/dataset)
    m = sd.load(arch, checkpoint=STORE/'runs'/arch/dataset/f'seed{seed}')
    test = data['test']
    stored = np.load(STORE/'runs'/arch/dataset/f'seed{seed}'/'test_logits.npy')
    full_order = np.argsort(data.arrays(m.adapter)['length'][test], kind='stable')
    bs = m.adapter.batch['eval']
    pick = full_order[:n - n % bs]                    # whole leading batches: identical padding to the stored run
    got = m.predict(data, test[pick])
    close(f'logits/{arch}/{dataset}/seed{seed}', got, stored[pick], tol=1e-5)
    equal(f'predictions/{arch}/{dataset}/seed{seed}', got.argmax(1), stored[pick].argmax(1))


def check_analyses(arch, dataset, state, n=48):
    n = int(n)
    data = sd.Dataset(STORE/'data'/dataset)
    seed = int(state[4:]) if state != 'pretrained' else None
    model = sd.load(arch, data=data) if seed is None else sd.load(arch, checkpoint=STORE/'runs'/arch/dataset/f'seed{seed}')
    S = scratch_store()
    tag = dataset
    # ---- 3.1 convergence and divergence
    legacy('part1.py', arch, dataset, state, env=dict(P1_SMOKE=str(n)))
    old = json.loads((S/'part1_smoke'/f'{arch}_{tag}_{state}.json').read_text())
    oldz = np.load(S/'part1_smoke'/f'{arch}_{tag}_{state}.npz')
    summ, cells = sd.measure.convergence(model, data, cells=n, verbose=False)
    equal('3.1/cells', cells['cells'], oldz['cells'])
    for k in ('head_cka', 'label_r2', 'tokens_beyond', 'group_beyond', 'write_ratio', 'erank'):
        a = [l[k] for l in summ['layers']]
        b = [l[k] for l in old['layers']]
        if b[0] is not None:
            close(f'3.1/{k}', a, b, tol=1e-4)
    close('3.1/write_ratio_cells', cells['write_ratio'], oldz['write_ratio'])
    legacy('part1_jsd.py', arch, dataset, state, env=dict(P1_SMOKE=str(n)))
    oj = np.load(S/'part1_smoke'/f'jsd_{arch}_{tag}_{state}.npz')
    _, dj = sd.measure.divergence(model, data, cells=n, reference_erank=cells['erank'], verbose=False)
    close('3.1/jsd_cells', dj['jsd'], oj['jsd'], tol=1e-5)
    # ---- 3.2 exchange and hybrid (fine-tuned states)
    if seed is not None:
        pre = sd.load(arch, data=data)
        legacy('part2_exchange.py', arch, dataset, str(seed), env=dict(P2_SMOKE=str(n)))
        old = json.loads((S/'part2_smoke'/f'exchange_{arch}_{tag}_seed{seed}.json').read_text())
        new = sd.exchange.decompose(pre, model, data, cells=n, verbose=False)
        for k in ('input', 'qk', 'vo', 'total'):
            close(f'3.2/exchange_{k}', [l[k] for l in new['layers']], [l[k] for l in old['layers']], tol=1e-4)
            close(f'3.2/exchange_r2_{k}', [l['label_r2_effects'][k] for l in new['layers']], [l['label_r2_effects'][k] for l in old['layers']], tol=1e-4)
        legacy('part2_hybrid.py', arch, dataset, str(seed), 'comp', env=dict(P2_SMOKE=str(n)))
        old = json.loads((S/'part2_smoke'/f'hybrid_comp_{arch}_{tag}_seed{seed}.json').read_text())
        new = sd.exchange.hybrid(pre, model, data, 'comp', cells=n, verbose=False)
        close('3.2/hybrid_comp_cka', [new['configs'][c] for c in sorted(old['configs'])], [old['configs'][c] for c in sorted(old['configs'])], tol=1e-4)
        close('3.2/hybrid_comp_r2', [new['configs_r2'][c] for c in sorted(old['configs'])], [old['configs_r2'][c] for c in sorted(old['configs'])], tol=1e-4)
        del pre
    # ---- reference (training cells)
    legacy('prep35.py', arch, dataset, state, env=dict(P35_SMOKE=str(4*n)))
    oldr = np.load(S/'p35_smoke'/f'prep_{arch}_{dataset}_{state}.npz')
    ref, _ = sd.reference.fit(model, data, cells=4*n, verbose=False)
    for k in ('classes', 'late', 'markers', 'gene_lookup', 'known', 'train_rows'):
        equal(f'ref/{k}', ref[k], oldr[k])
    for k in ('typical', 'lin_coef', 'lin_intercept', 'probe_W', 'probe_b', 'head_train_mean', 'train_reps', 'marker_enrichment'):
        close(f'ref/{k}', ref[k], oldr[k], tol=1e-3 if k.startswith(('lin', 'probe')) else 1e-4)
    ref = {k: oldr[k] for k in oldr.files}           # downstream checks use the identical reference
    # ---- 3.3 attention interventions, head groups, revert
    legacy('part3.py', arch, dataset, state, env=dict(P35_SMOKE=str(n)))
    old3 = np.load(S/'p35_smoke'/f'part3_{arch}_{tag}_{state}.npz')
    att, _ = sd.ablate.attention(model, data, ref, cells=n, verbose=False)
    for k in old3.files:
        if k == 'lin_margin' or k == 'own_margin':
            close(f'3.3/{k}', att[k], old3[k], tol=1e-4)
        else:
            equal(f'3.3/{k}', att[k], old3[k])
    att = {k: old3[k] for k in old3.files}
    if seed is not None:
        legacy('part3_group.py', arch, dataset, str(seed), env=dict(P35_SMOKE=str(n)))
        oldg = np.load(S/'p35_smoke'/f'group_{arch}_{tag}_{state}.npz')
        grp, _ = sd.ablate.head_groups(model, data, ref, att, verbose=False)
        equal('3.3/group_sets', grp['sets'], oldg['sets'])
        equal('3.3/group_own', np.stack([grp[f'own_{s}'] for s in grp['set_names']]), np.stack([oldg[f'own_{s}'] for s in oldg['set_names']]))
        legacy('part3_revert.py', arch, dataset, str(seed), env=dict(P35_SMOKE=str(n)))
        oldv = np.load(S/'p35_smoke'/f'revert_{arch}_{tag}_{state}.npz')
        pre = sd.load(arch, data=data)
        rv, _ = sd.ablate.revert(model, pre, data, cells=n, verbose=False)
        for k in oldv.files:
            equal(f'3.3/revert_{k}', rv[k], oldv[k])
        del pre
    # ---- 3.4 errors
    legacy('part4.py', arch, dataset, state, env=dict(P35_SMOKE=str(n)))
    old4 = np.load(S/'p35_smoke'/f'part4_{arch}_{tag}_{state}.npz')
    tr, _ = sd.trace.errors(model, data, ref, att, verbose=False)
    for k in ('votes', 'knn', 'lin_base')+(('own_base',) if seed is not None else ()):
        equal(f'3.4/{k}', tr[k], old4[k])
    close('3.4/agreement', tr['agreement'], old4['agreement'], tol=1e-4)
    close('3.4/similarity', tr['similarity'].astype(np.float32), old4['similarity'].astype(np.float32), tol=2e-3, rel=False)
    # ---- 3.5 redirection
    legacy('part5.py', arch, dataset, state, env=dict(P35_SMOKE=str(n)))
    old5 = np.load(S/'p35_smoke'/f'part5_{arch}_{tag}_{state}.npz')
    rd, _ = sd.redirect.tilt(model, data, ref, att, cells=n, verbose=False)
    for k in old5.files:
        if k.startswith('manip'):
            close(f'3.5/{k}', rd[k], old5[k], tol=1e-4)
        else:
            equal(f'3.5/{k}', rd[k], old5[k])


def check_inputs(dataset, split='test'):
    data = sd.Dataset(STORE/'data'/dataset)
    ext = (STORE/'ext'/'p35'/f'input_{dataset}__{split}.npz').exists()
    old = np.load(STORE/('ext' if ext else '.')/'p35'/(f'input_{dataset}__{split}.npz' if ext else f'input_{dataset}.npz'))
    new, _ = sd.inputs.fit(data, split, verbose=False)
    for k in ('rows', 'labels', 'classes', 'markers'):
        equal(f'inputs/{k}', new[k], old[k])
    for m in sd.inputs.METHODS:
        close(f'inputs/score_{m}', new[f'score_{m}'], old[f'score_{m}'], tol=1e-4)


if __name__ == '__main__':
    check, args = sys.argv[1], sys.argv[2:]
    sd._utils.environment()
    {'data': check_data, 'logits': check_logits, 'analyses': check_analyses, 'inputs': check_inputs}[check](*[
        int(a) if a.isdigit() else a for a in args])
    out = SCRATCH/'reports'/f'{check}_{"_".join(args)}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(REPORT, indent=1))
    bad = [k for k, v in REPORT.items() if not v.get('ok', v.get('equal'))]
    print(f'{len(REPORT)-len(bad)}/{len(REPORT)} checks passed', '; failed: '+', '.join(bad) if bad else '')
    sys.exit(1 if bad else 0)

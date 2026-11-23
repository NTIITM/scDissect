"""Run the whole analysis from one YAML configuration, on one or several GPUs, resumable.

    scdissect run config.yaml            # all missing results; one worker per GPU in compute.gpus
    scdissect status config.yaml

Configuration (see examples/config.yaml):
    out: results                         # result root; one sub-directory per dataset
    datasets:
      - name: pancreas
        data: data/pancreas              # a Dataset directory, or build it from an AnnData file:
        h5ad: pancreas.h5ad              #   with label, split / split_by + test_groups, covariates, gene_symbols, ...
        label: cell_type
        split_by: study
        test_groups: [Lawlor]
    models: [geneformer, scgpt, scfoundation]
    weights: {}                          # optional {model: weights directory}
    plugins: []                          # optional .py files or modules that register extra model adapters
    seeds: [42, 43, 44]
    splits: [test]                       # add test_iid when the dataset has one (a dataset may set its own splits)
    analyses: [measure, divergence, exchange, hybrid, ablate, groups, revert, trace, redirect, compare]
    options: {layers: true, hybrid_groups: [comp, split, depth], cells: null}
    compute: {gpus: [0]}

Every job writes its result and then a .json that marks it complete, so an interrupted run continues where it stopped.
Each job runs in its own process; workers claim jobs with lock files, so several machines can share one result root."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from ._utils import read_json, write_json
from .results import Results

ANALYSES = ('measure', 'divergence', 'exchange', 'hybrid', 'ablate', 'groups', 'revert', 'trace', 'redirect', 'compare')
PRIORITY = ('prepare', 'train', 'reference', 'inputs', 'attention', 'trace', 'redirect', 'compare', 'convergence', 'exchange',
            'groups', 'revert', 'divergence', 'hybrid')     # workers take the core analyses of every dataset first
GPU_KINDS = {'train', 'reference', 'convergence', 'divergence', 'exchange', 'hybrid', 'attention', 'groups', 'revert', 'trace', 'redirect'}


# ------------------------------------------------------------------------------------------------------ config
def load_config(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    base = Path(path).resolve().parent
    cfg.setdefault('models', ['geneformer', 'scgpt', 'scfoundation'])
    cfg.setdefault('seeds', [42, 43, 44])
    cfg.setdefault('splits', ['test'])
    cfg.setdefault('analyses', list(ANALYSES))
    cfg.setdefault('options', {})
    cfg['options'].setdefault('layers', True)
    cfg['options'].setdefault('hybrid_groups', ['comp', 'split', 'depth'])
    cfg.setdefault('compute', {})
    cfg['compute'].setdefault('gpus', [0])
    cfg.setdefault('weights', {})
    cfg['plugins'] = [str((base/p).resolve()) if p.endswith('.py') else p for p in cfg.get('plugins', [])]
    load_plugins(cfg['plugins'])
    cfg['out'] = str((base/cfg.get('out', 'results')).resolve())
    if 'datasets' not in cfg:
        cfg['datasets'] = [{k: cfg[k] for k in ('name', 'data', 'h5ad', 'label', 'split', 'split_by', 'test_groups', 'iid_groups',
                                                'covariates', 'gene_symbols', 'gene_ids', 'counts_layer') if k in cfg}]
    for d in cfg['datasets']:
        d.setdefault('name', Path(d.get('data') or d['h5ad']).stem)
        for k in ('data', 'h5ad'):
            if d.get(k):
                d[k] = str((base/d[k]).resolve())
        d.setdefault('data', str(Path(cfg['out'])/d['name']/'data'))
    bad = set(cfg['analyses'])-set(ANALYSES)
    if bad:
        raise ValueError(f'unknown analyses {sorted(bad)}; choose from {ANALYSES}')
    return cfg


def load_plugins(plugins):
    """import modules or .py files that register additional model adapters (config key 'plugins')"""
    import importlib
    import importlib.util
    for p in plugins:
        if p.endswith('.py'):
            name = 'scdissect_plugin_'+Path(p).stem
            if name in sys.modules:
                continue
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        else:
            importlib.import_module(p)


# -------------------------------------------------------------------------------------------------------- jobs
def job_id(j):
    return '__'.join(str(j[k]) for k in ('kind', 'dataset', 'split', 'model', 'state', 'group') if j.get(k) is not None)


def jobs(cfg):
    """all jobs with their dependencies, in a sensible execution order"""
    A = set(cfg['analyses'])
    states = ['pretrained']+[f'seed{s}' for s in cfg['seeds']]
    seeds = [f'seed{s}' for s in cfg['seeds']]
    out = []

    def add(kind, ds, deps=(), **kw):
        j = dict(kind=kind, dataset=ds, **kw)
        j['id'] = job_id(j)
        j['deps'] = [job_id(d) for d in deps]
        out.append(j)
        return j

    for d in cfg['datasets']:
        ds = d['name']
        prep = add('prepare', ds) if d.get('h5ad') and not (Path(d['data'])/'manifest.json').exists() else None
        P = [prep] if prep else []
        train = {}
        for m in cfg['models']:
            for s in seeds:
                train[(m, s)] = add('train', ds, P, model=m, state=s)
        need_ref = A & {'ablate', 'groups', 'trace', 'redirect', 'compare'}
        ref = {}
        for m in cfg['models']:
            for st in states:
                dep = P+([train[(m, st)]] if st != 'pretrained' else [])
                if need_ref:
                    ref[(m, st)] = add('reference', ds, dep, model=m, state=st)
        for sp in d.get('splits', cfg['splits']):
            inp = add('inputs', ds, P, split=sp) if A & {'trace', 'redirect', 'compare'} else None
            att_all, tr_all, rd_all = [], [], []
            for m in cfg['models']:
                for st in states:
                    dep = P+([train[(m, st)]] if st != 'pretrained' else [])
                    if 'measure' in A or 'divergence' in A:
                        c = add('convergence', ds, dep, split=sp, model=m, state=st)
                        if 'divergence' in A:
                            add('divergence', ds, [c], split=sp, model=m, state=st)
                    if st != 'pretrained':
                        if 'exchange' in A:
                            add('exchange', ds, dep, split=sp, model=m, state=st)
                        if 'hybrid' in A:
                            for g in cfg['options']['hybrid_groups']:
                                add('hybrid', ds, dep, split=sp, model=m, state=st, group=g)
                    if need_ref:
                        att = add('attention', ds, [ref[(m, st)]], split=sp, model=m, state=st)
                        att_all.append(att)
                        if st != 'pretrained' and 'groups' in A and cfg['options']['layers']:
                            add('groups', ds, [att], split=sp, model=m, state=st)
                        if st != 'pretrained' and 'revert' in A:
                            add('revert', ds, [att], split=sp, model=m, state=st)
                        if A & {'trace', 'compare'}:
                            tr_all.append(add('trace', ds, [att], split=sp, model=m, state=st))
                        if A & {'redirect', 'compare'}:
                            rd_all.append(add('redirect', ds, [att], split=sp, model=m, state=st))
            if 'compare' in A and len(cfg['models']) > 1:
                add('compare', ds, att_all+tr_all+rd_all+list(ref.values())+([inp] if inp else []), split=sp)
    return out


def output_marker(cfg, j):
    R = Results(Path(cfg['out'])/j['dataset'])
    k = j['kind']
    if k == 'prepare':
        return Path(_dataset_cfg(cfg, j['dataset'])['data'])/'manifest.json'
    if k == 'train':
        return R.run_dir(j['model'], int(j['state'][4:]))/'result.json'
    if k == 'reference':
        return R.path('reference', j['model'], j['state'], suffix='.json')
    if k == 'inputs':
        return R.path('inputs', split=j['split'], suffix='.json')
    if k == 'compare':
        return R.root/j['split']/'compare'/'DONE.json'
    kind = f'hybrid_{j["group"]}' if k == 'hybrid' else k
    return R.path(kind, j['model'], j['state'], j['split'], '.json')


def _dataset_cfg(cfg, name):
    return next(d for d in cfg['datasets'] if d['name'] == name)


# ------------------------------------------------------------------------------------------------- one job
def run_job(cfg, j):
    """execute one job in this process"""
    import numpy as np
    from . import ablate, compare, exchange, inputs, measure, redirect, reference, trace
    from .data import Dataset
    from .finetune import finetune
    from .model import load
    dcfg = _dataset_cfg(cfg, j['dataset'])
    k = j['kind']
    if k in GPU_KINDS and os.environ.get('CUDA_VISIBLE_DEVICES', '') not in ('', '-1'):
        import torch
        if not torch.cuda.is_available():          # e.g. a failed GPU breaks CUDA for the whole machine: do not fall back to CPU
            raise RuntimeError(f'job assigned to GPU {os.environ["CUDA_VISIBLE_DEVICES"]} but CUDA is not available')
    if k == 'prepare':
        import anndata
        ad = anndata.read_h5ad(dcfg['h5ad'])
        kw = {key: dcfg[key] for key in ('split', 'split_by', 'test_groups', 'iid_groups', 'covariates', 'gene_symbols', 'gene_ids',
                                         'counts_layer', 'val_fraction', 'classes') if key in dcfg}
        Dataset.build(ad, dcfg['data'], dcfg['label'], models=cfg['models'], weights=cfg['weights'], name=j['dataset'], **kw)
        return
    data = Dataset(dcfg['data'])
    R = Results(Path(cfg['out'])/j['dataset'])
    m, st, sp = j.get('model'), j.get('state'), j.get('split', 'test')
    w = cfg['weights'].get(m) if m else None
    cells = cfg['options'].get('cells')

    def model(state):
        if state == 'pretrained':
            return load(m, data=data, weights=w)
        return load(m, checkpoint=R.run_dir(m, int(state[4:])), weights=w)
    if k == 'train':
        seed = int(st[4:])
        pre = load(m, data=data, weights=w, seed=seed)
        finetune(pre, data, seed, R.run_dir(m, seed), protocol=cfg.get('protocol'))
        return
    if k == 'inputs':
        R.save('inputs', *inputs.fit(data, sp), split=sp)
        return
    if k == 'compare':
        _compare(cfg, data, R, sp)
        return
    mod = model(st)
    if k == 'reference':
        R.save('reference', *reference.fit(mod, data), model=m, state=st)
    elif k == 'convergence':
        R.save('convergence', *reversed(measure.convergence(mod, data, sp, cells=cells)), model=m, state=st, split=sp)
    elif k == 'divergence':
        conv = R.arrays('convergence', m, st, sp)
        R.save('divergence', *reversed(measure.divergence(mod, data, sp, cells=cells, reference_erank=conv['erank'] if conv else None)),
               model=m, state=st, split=sp)
    elif k == 'exchange':
        R.save('exchange', None, exchange.decompose(model('pretrained'), mod, data, sp, cells=cells), model=m, state=st, split=sp)
    elif k == 'hybrid':
        g = j['group']
        part = R.path(f'hybrid_{g}', m, st, sp, '.partial.json')
        done = read_json(part) if part.exists() else None
        res = exchange.hybrid(model('pretrained'), mod, data, g, sp, cells=cells, done=done, on_config=lambda d: write_json(part, d))
        R.save(f'hybrid_{g}', None, res, model=m, state=st, split=sp)
        part.unlink(missing_ok=True)
    else:
        ref = R.arrays('reference', m, st)
        if k == 'attention':
            R.save('attention', *ablate.attention(mod, data, ref, sp, layers=cfg['options']['layers'], cells=cells), model=m, state=st, split=sp)
            return
        att = R.arrays('attention', m, st, sp)
        if k == 'groups':
            R.save('groups', *ablate.head_groups(mod, data, ref, att, sp), model=m, state=st, split=sp)
        elif k == 'revert':
            R.save('revert', *ablate.revert(mod, model('pretrained'), data, sp, att=att if cells is None else None, cells=cells),
                   model=m, state=st, split=sp)
        elif k == 'trace':
            R.save('trace', *trace.errors(mod, data, ref, att, sp), model=m, state=st, split=sp)
        elif k == 'redirect':
            R.save('redirect', *redirect.tilt(mod, data, ref, att, sp), model=m, state=st, split=sp)
        else:
            raise ValueError(k)


def _compare(cfg, data, R, sp):
    from . import compare as C
    C.run(R, data, sp, cfg['models'], cfg['seeds'], cfg['weights'])


# ----------------------------------------------------------------------------------------------- scheduling
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            info = json.loads(path.read_text())
            if info.get('host') == socket.gethostname() and not _alive(info.get('pid')):
                path.unlink()                         # stale lock of a dead process on this machine
                return _lock(path)
        except Exception:
            pass
        return False
    with os.fdopen(fd, 'w') as f:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid(), time=time.time()), f)
    return True


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def worker(cfg_path, gpu=None, poll=30):
    cfg = load_config(cfg_path)
    root = Path(cfg['out'])
    J = jobs(cfg)
    by_id = {j['id']: j for j in J}
    order = {k: i for i, k in enumerate(PRIORITY)}
    J = sorted(J, key=lambda j: order.get(j['kind'], len(order)))     # stable: datasets keep their order within a kind
    while True:
        progressed, waiting = False, False
        for j in J:
            if output_marker(cfg, j).exists() or (root/'.failed'/f'{j["id"]}.txt').exists():
                continue
            if not all(output_marker(cfg, by_id[d]).exists() for d in j['deps']):
                waiting = True
                continue
            lock = root/'.locks'/f'{j["id"]}.lock'
            if not _lock(lock):
                waiting = True
                continue
            log = root/'logs'/f'{j["id"]}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            pkg_root = str(Path(__file__).resolve().parent.parent)
            env['PYTHONPATH'] = pkg_root+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            if gpu is not None and j['kind'] in GPU_KINDS:
                env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            t0 = time.time()
            print(f'[gpu {gpu}] start {j["id"]}', flush=True)
            with open(log, 'w') as f:
                rc = subprocess.call([sys.executable, '-m', 'scdissect.pipeline', 'job', str(cfg_path), json.dumps(j)],
                                     stdout=f, stderr=subprocess.STDOUT, env=env)
            if rc != 0 or not output_marker(cfg, j).exists():
                (root/'.failed').mkdir(parents=True, exist_ok=True)
                (root/'.failed'/f'{j["id"]}.txt').write_text(f'return code {rc}; log {log}\n')
                print(f'[gpu {gpu}] FAILED {j["id"]} (rc {rc}), see {log}', flush=True)
            else:
                print(f'[gpu {gpu}] done {j["id"]} {time.time()-t0:.0f}s', flush=True)
            lock.unlink(missing_ok=True)
            progressed = True
            break                                  # re-scan from the top: dependencies may have become available
        if not progressed:
            if not waiting:
                return
            if not any((root/'.locks').glob('*.lock')) and not _runnable(cfg, J, by_id):
                return                             # remaining jobs depend on failed jobs
            time.sleep(poll)


def _runnable(cfg, J, by_id):
    root = Path(cfg['out'])
    for j in J:
        if output_marker(cfg, j).exists() or (root/'.failed'/f'{j["id"]}.txt').exists():
            continue
        if all(output_marker(cfg, by_id[d]).exists() for d in j['deps']):
            return True
    return False


def run(cfg_path, gpus=None, retry_failed=False):
    cfg = load_config(cfg_path)
    root = Path(cfg['out'])
    root.mkdir(parents=True, exist_ok=True)
    write_json(root/'config.json', cfg)
    if retry_failed:
        for p in (root/'.failed').glob('*.txt'):
            p.unlink()
    gpus = gpus if gpus is not None else cfg['compute']['gpus']
    if len(gpus) <= 1:
        worker(cfg_path, gpus[0] if gpus else None)
    else:
        procs = [subprocess.Popen([sys.executable, '-m', 'scdissect.pipeline', 'worker', str(cfg_path), str(g)]) for g in gpus]
        for p in procs:
            p.wait()
    return status(cfg_path, quiet=False)


def status(cfg_path, quiet=True):
    cfg = load_config(cfg_path)
    root = Path(cfg['out'])
    J = jobs(cfg)
    done = [j for j in J if output_marker(cfg, j).exists()]
    failed = [j for j in J if (root/'.failed'/f'{j["id"]}.txt').exists() and j not in done]
    running = [p.stem for p in (root/'.locks').glob('*.lock')] if (root/'.locks').exists() else []
    s = dict(total=len(J), done=len(done), failed=[j['id'] for j in failed], running=running, pending=len(J)-len(done)-len(failed))
    if not quiet:
        print(f"{s['done']}/{s['total']} jobs done, {len(running)} running, {len(failed)} failed, {s['pending']} pending")
        for f in s['failed']:
            print('  failed:', f, '->', root/'logs'/f'{f}.log')
    return s


if __name__ == '__main__':
    if sys.argv[1] == 'job':
        cfg = load_config(sys.argv[2])
        from ._utils import environment
        environment()
        run_job(cfg, json.loads(sys.argv[3]))
    elif sys.argv[1] == 'worker':
        worker(sys.argv[2], sys.argv[3])

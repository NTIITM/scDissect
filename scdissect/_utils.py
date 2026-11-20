"""Small shared helpers: hashing, atomic JSON, seeding and the numerical environment of all analyses."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_default)+'\n')
    tmp.replace(path)


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_npz(path, **arrays):
    """np.savez to a temporary name, then rename (no half-written result files)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem+'.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment(device=None):
    """FP32 matrix products without TF32, native multi-head attention without the fused fast path.
    All analyses of the paper ran under these settings."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(False)
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    frac = os.environ.get('SCDISSECT_GPU_FRACTION')
    if frac and device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(float(frac), device.index or 0)
    return device


def versions():
    import platform
    out = {'python': platform.python_version(), 'numpy': np.__version__}
    for mod in ('torch', 'transformers', 'sklearn', 'scipy', 'anndata'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:          # optional dependency missing
            out[mod] = None
    from . import __version__
    out['scdissect'] = __version__
    return out


def length_sorted(lengths, rows):
    """rows sorted by input length (stable), as all batched analyses process them"""
    rows = np.asarray(rows)
    return rows[np.argsort(np.asarray(lengths)[rows], kind='stable')]

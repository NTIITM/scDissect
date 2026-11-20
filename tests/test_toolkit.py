"""CPU test suite on synthetic data with the toy adapters of examples/toy_adapter.py (about two minutes).

    pytest tests/test_toolkit.py"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'examples'))
import scdissect as sd                                      # noqa: E402
import toy_adapter                                          # noqa: E402,F401  (registers toy, toy_b)


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    ad = toy_adapter.synthetic_anndata()
    return sd.Dataset.build(ad, tmp_path_factory.mktemp('data')/'toy', label='cell_type', split='split', covariates=['batch'],
                            models=('toy', 'toy_b'), max_positions=128, verbose=False)


def test_dataset(data):
    assert set(data.splits) == {'train', 'val', 'test'}
    arr = data.arrays('toy')
    assert arr['toy_ids'].shape == (len(data.labels), 128)
    assert (arr['length'] <= 128).all() and data.manifest['panel_genes'] == 200
    assert data.covariate() is not None


@pytest.mark.parametrize('name', ['toy', 'toy_b'])
def test_check_adapter(data, name):
    res = sd.check_adapter(name, data, device='cpu', verbose=False)
    assert res['passed'], res


def test_analyses_api(data, tmp_path):
    pre = sd.load('toy', data=data, device='cpu')
    ft = sd.finetune(pre, data, 42, tmp_path/'run', protocol=dict(lr=1e-3, epochs=3), verbose=False)
    assert ft.finetuned and (tmp_path/'run'/'result.json').exists()
    again = sd.load('toy', checkpoint=tmp_path/'run', device='cpu')
    np.testing.assert_array_equal(again.predict(data, data['test']), ft.predict(data, data['test']))
    s, cells = sd.measure.convergence(ft, data, verbose=False)
    s2, _ = sd.measure.convergence(ft, data, verbose=False)
    assert s['layers'] == s2['layers']
    assert len(s['layers']) == 2 and s['checks']['batched_vs_single'] < 1e-4
    ex = sd.exchange.decompose(pre, ft, data, verbose=False)
    for l in ex['layers']:
        assert abs(l['input']+l['qk']+l['vo']+l['interaction']-l['total']) < 1e-9
    ref, _ = sd.reference.fit(ft, data, verbose=False)
    att, info = sd.ablate.attention(ft, data, ref, verbose=False)
    assert info['checks']['custom_max'] < 1e-4 and att['own_head'].shape[:2] == (2, 4)
    tr, _ = sd.trace.errors(ft, data, ref, att, verbose=False)
    assert tr['votes'].shape[1:] == (len(ref['late']), 4)
    rd, info = sd.redirect.tilt(ft, data, ref, att, verbose=False)
    assert info['manip_after'] >= info['manip_before'] - 1e-6        # the tilt moves attention towards the target
    with sd.control(ft) as ctl:
        ids, pad, vals = ft.batch(data, data['test'][:4])
        ctl.set_batch(pad, ft.gene_mask(ids, pad))
        ctl.uniform = {0, 1}
        ft.forward(ids, pad, vals)


def test_pipeline_report(data, tmp_path):
    cfg = tmp_path/'config.yaml'
    cfg.write_text(f"""
out: {tmp_path/'results'}
plugins: [{ROOT/'examples'/'toy_adapter.py'}]
datasets:
  - name: toy
    data: {data.path}
models: [toy, toy_b]
seeds: [42, 43, 44]
splits: [test]
protocol: {{lr: 0.001, epochs: 3}}
options: {{hybrid_groups: [comp]}}
compute: {{gpus: []}}
""")
    from scdissect.pipeline import run
    s = run(cfg)
    assert not s['failed'], s
    assert s['done'] == s['total']
    out = sd.report.build(tmp_path/'results'/'toy')
    assert out.exists()
    comp = tmp_path/'results'/'toy'/'test'/'compare'
    for f in ('agreement.csv', 'error_fate.csv', 'representations.csv', 'attention_patterns.csv', 'shared_profile.csv.gz'):
        assert (comp/f).exists(), f

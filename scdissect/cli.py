"""Command line: scdissect <command> ...

  run CONFIG [--gpus 0,1] [--retry-failed]   run every missing analysis of the configuration (resumable)
  status CONFIG                               jobs done / running / failed
  report RESULT_DIR                           summary tables + HTML report of one dataset
  build-data H5AD OUT --label COL (--split COL | --split-by COL --test-groups A B) [...]
  download MODEL [--source DIR]               fetch or link pretrained weights and verify their checksums
  check-adapter MODEL DATA_DIR                verify a model adapter on real cells
  import-paper STORE DATASET OUT              link the paper's result store into the scdissect layout
  models                                      registered models"""
import argparse
import json
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog='scdissect', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('config')
    r.add_argument('--gpus', default=None, help='comma-separated GPU indices (default: compute.gpus of the config)')
    r.add_argument('--retry-failed', action='store_true')
    s = sub.add_parser('status')
    s.add_argument('config')
    rp = sub.add_parser('report')
    rp.add_argument('result_dir')
    rp.add_argument('--splits', nargs='*')
    b = sub.add_parser('build-data')
    b.add_argument('h5ad')
    b.add_argument('out')
    b.add_argument('--label', required=True)
    b.add_argument('--split')
    b.add_argument('--split-by')
    b.add_argument('--test-groups', nargs='*')
    b.add_argument('--iid-groups', nargs='*')
    b.add_argument('--covariates', nargs='*', default=[])
    b.add_argument('--gene-symbols')
    b.add_argument('--gene-ids')
    b.add_argument('--counts-layer')
    b.add_argument('--models', nargs='*', default=['geneformer', 'scgpt', 'scfoundation'])
    d = sub.add_parser('download')
    d.add_argument('model')
    d.add_argument('--source')
    d.add_argument('--target')
    c = sub.add_parser('check-adapter')
    c.add_argument('model')
    c.add_argument('data_dir')
    c.add_argument('--weights')
    i = sub.add_parser('import-paper')
    i.add_argument('store')
    i.add_argument('dataset')
    i.add_argument('out')
    sub.add_parser('models')
    a = p.parse_args(argv)

    if a.cmd == 'run':
        from .pipeline import run
        gpus = [int(g) for g in a.gpus.split(',')] if a.gpus else None
        s = run(a.config, gpus, a.retry_failed)
        sys.exit(1 if s['failed'] else 0)
    if a.cmd == 'status':
        from .pipeline import status
        status(a.config, quiet=False)
    elif a.cmd == 'report':
        from .report import build
        print(build(a.result_dir, a.splits))
    elif a.cmd == 'build-data':
        import anndata
        from .data import Dataset
        ad = anndata.read_h5ad(a.h5ad)
        ds = Dataset.build(ad, a.out, a.label, split=a.split, split_by=a.split_by, test_groups=a.test_groups, iid_groups=a.iid_groups,
                           covariates=a.covariates, gene_symbols=a.gene_symbols, gene_ids=a.gene_ids, counts_layer=a.counts_layer,
                           models=a.models)
        print(ds)
    elif a.cmd == 'download':
        from .download import download
        print(json.dumps(download(a.model, a.source, a.target), indent=1))
    elif a.cmd == 'check-adapter':
        from .check import check_adapter
        from .data import Dataset
        res = check_adapter(a.model, Dataset(a.data_dir), a.weights)
        print('PASSED' if res['passed'] else 'FAILED', json.dumps(res['description']))
        sys.exit(0 if res['passed'] else 1)
    elif a.cmd == 'import-paper':
        from .results import import_legacy
        print(import_legacy(a.store, a.dataset, a.out), 'files linked')
    elif a.cmd == 'models':
        from .adapters import registered
        print('\n'.join(registered()))


if __name__ == '__main__':
    main()

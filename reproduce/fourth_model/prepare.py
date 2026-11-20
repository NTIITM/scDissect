"""Fourth model (tGPT) on the paper's 17 datasets: mirror each dataset directory, add the tGPT encoding (same gene
panel as the other models), link the paper's results of the three original models into the result root, and write two
configurations:  tgpt.yaml (all analyses for tGPT) and compare4.yaml (Section 3.6 across all four models).

usage: python reproduce/fourth_model/prepare.py STORE WORK [--gpus 1,2,3]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import scdissect as sd                                                     # noqa: E402

ORIGINAL = ('MS_donor', 'hBone', 'hPancreas_study')
EXT = ('tsLung', 'tsLung_r', 'tsBoneMarrow', 'tsBoneMarrow_r', 'tsMuscle', 'tsMuscle_r', 'tsBladder', 'tsBladder_r',
       'scaAB', 'scaCEL', 'scaDropseq', 'scaInDrops', 'scaSS2', 'cd4Batch')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('store')
    ap.add_argument('work')
    ap.add_argument('--gpus', default='1')
    a = ap.parse_args()
    store, work = Path(a.store), Path(a.work)
    entries = []
    for d in ORIGINAL+EXT:
        ds = sd.Dataset.mirror(store/'data'/d, work/'data'/d)
        if ds.panel_tokens('tgpt') is None:
            ds.add_model('tgpt')
        sd.import_legacy(store, d, work/'results')
        splits = ['test', 'test_iid'] if d in EXT else ['test']
        entries.append(f"  - {{name: {d}, data: {work/'data'/d}, splits: [{', '.join(splits)}]}}")
    gpus = '['+a.gpus+']'
    common = f"out: {work/'results'}\ndatasets:\n"+'\n'.join(entries)+f"\nseeds: [42, 43, 44]\ncompute: {{gpus: {gpus}}}\n"
    (work/'tgpt.yaml').write_text(common+"models: [tgpt]\n"
                                  "analyses: [measure, divergence, exchange, hybrid, ablate, groups, revert, trace, redirect]\n"
                                  "options: {layers: true, hybrid_groups: [comp, split, depth]}\n")
    (work/'compare4.yaml').write_text(common+"models: [geneformer, scgpt, scfoundation, tgpt]\nanalyses: [compare]\n")
    print('wrote', work/'tgpt.yaml', work/'compare4.yaml')


if __name__ == '__main__':
    main()

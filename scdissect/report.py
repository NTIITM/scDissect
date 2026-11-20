"""HTML report of one dataset: the summary tables of every section with one figure each, in the paper's style.

    scdissect report results/pancreas            -> results/pancreas/report.html (+ figures/*.png, *.pdf)"""
import base64
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd

from . import summarize
from .results import Results

COLOURS = {'geneformer': '#2a78d6', 'scgpt': '#eb6834', 'scfoundation': '#1baf7a'}
NAMES = {'geneformer': 'Geneformer', 'scgpt': 'scGPT', 'scfoundation': 'scFoundation'}
INK, MUTED, GRID = '#1f1f1f', '#6b6a66', '#e6e5e1'
OTHER = ['#6250d6', '#eda100', '#e87ba4', '#008300']


def _colour(m, i=0):
    return COLOURS.get(m, OTHER[i % len(OTHER)])


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.7, 'axes.edgecolor': MUTED, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.labelweight': 'bold',
                         'legend.frameon': False, 'pdf.fonttype': 42})
    return plt


def _ft_mean(df, keys, value):
    """mean over fine-tuned seeds -> 'fine-tuned' state"""
    ft = df[df.state != 'pretrained'].groupby(keys, as_index=False)[value].mean()
    ft['state'] = 'fine-tuned'
    return pd.concat([df[df.state == 'pretrained'][keys+['state', value]], ft])


def fig_measure(t, plt):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, v, lab in zip(axes, ('cell_type_share', 'head_similarity'), ('Cell-type share', 'Head similarity')):
        d = _ft_mean(t, ['model', 'layer', 'depth'], v)
        for i, (m, g) in enumerate(d.groupby('model')):
            for st, ls in (('pretrained', (0, (2, 1.5))), ('fine-tuned', '-')):
                s = g[g.state == st].sort_values('depth')
                ax.plot(s.depth, s[v], color=_colour(m, i), ls=ls, lw=1.4, label=f'{NAMES.get(m, m)}, {st}')
        ax.set_xlabel('Relative depth')
        ax.set_ylabel(lab)
        ax.grid(color=GRID, lw=0.5)
    axes[0].legend(fontsize=6.5, loc='upper left')
    return fig


def fig_exchange(t, plt):
    late = t[t.late].groupby('model')[['cell_type_share_input', 'cell_type_share_qk', 'cell_type_share_vo']].mean()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x = np.arange(len(late))
    for j, (k, lab) in enumerate((('input', 'Layer input'), ('qk', 'Q/K'), ('vo', 'V/O'))):
        ax.bar(x+(j-1)*0.26, late[f'cell_type_share_{k}'], 0.24, color=['#6e1f47', '#b9b7b1', '#de8a74'][j], label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES.get(m, m) for m in late.index])
    ax.set_ylabel('Main effect on cell-type share\n(late layers)')
    ax.axhline(0, color=INK, lw=0.6)
    ax.legend(fontsize=6.5)
    return fig


def fig_ablate(t, plt):
    d = t[t.readout == 'lin'] if 'own' not in set(t.readout) else t
    d = d[(d.state == 'pretrained') & (d.readout == 'lin') | (d.state != 'pretrained') & (d.readout == 'own')]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (m, g) in enumerate(d.groupby('model')):
        ft = g[g.state != 'pretrained']
        pre = g[g.state == 'pretrained']
        if 'uniform_layer_max_drop' in g:
            ax.scatter(np.full(len(ft), i+0.15), ft.uniform_layer_max_drop/ft.uniform_all_drop, color=_colour(m, i), s=18, label=None)
            ax.scatter(np.full(len(pre), i-0.15), pre.uniform_layer_max_drop/pre.uniform_all_drop, color=MUTED, s=18)
    ax.set_xticks(range(d.model.nunique()))
    ax.set_xticklabels([NAMES.get(m, m) for m in sorted(d.model.unique())])
    ax.set_ylabel('Largest single-layer drop\n/ all-layer drop')
    ax.set_title('grey: pretrained, colour: fine-tuned', fontsize=6.5, fontweight='normal')
    ax.grid(axis='y', color=GRID, lw=0.5)
    return fig


def fig_errors(t, plt):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (m, g) in enumerate(t.groupby('model')):
        pre = g[g.state == 'pretrained'].vote_B
        ft = g[g.state != 'pretrained'].vote_B
        ax.plot([i-0.15, i+0.15], [pre.mean(), ft.mean()], color=_colour(m, i), lw=1.2)
        ax.scatter([i-0.15]*len(pre), pre, color=MUTED, s=18, zorder=3)
        ax.scatter([i+0.15]*len(ft), ft, color=_colour(m, i), s=18, zorder=3)
    ax.set_xticks(range(t.model.nunique()))
    ax.set_xticklabels([NAMES.get(m, m) for m in sorted(t.model.unique())])
    ax.set_ylabel('Late-layer head votes for B\non misclassified cells')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', color=GRID, lw=0.5)
    return fig


def fig_redirect(t, plt):
    d = t[(t.heads == 'all') & (t.group == 'all')]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (m, g) in enumerate(d.groupby('model')):
        pre = g[g.state == 'pretrained'].specific
        ft = g[g.state != 'pretrained'].specific
        ax.scatter([i-0.15]*len(pre), pre, color=MUTED, s=18)
        ax.scatter([i+0.15]*len(ft), ft, color=_colour(m, i), s=18)
    ax.set_xticks(range(d.model.nunique()))
    ax.set_xticklabels([NAMES.get(m, m) for m in sorted(d.model.unique())])
    ax.set_ylabel('Specific correction\n(tilt to A minus placebo)')
    ax.axhline(0, color=INK, lw=0.6)
    ax.grid(axis='y', color=GRID, lw=0.5)
    return fig


def fig_compare(agree, fate, plt):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    a = agree.set_index('state')
    axes[0].bar([0, 1], [a.loc['pre', 'agree'], a.loc['ft', 'agree']], color=[MUTED, '#6e1f47'], width=0.6)
    axes[0].bar([3, 4], [a.loc['pre', 'shared_of_err'], a.loc['ft', 'shared_of_err']], color=[MUTED, '#6e1f47'], width=0.6)
    axes[0].set_xticks([0, 1, 3, 4])
    axes[0].set_xticklabels(['Agreement\npre', 'Agreement\nfine-tuned', 'Shared share\npre', 'Shared share\nfine-tuned'], fontsize=6.5)
    axes[0].set_ylim(0, 1)
    for i, r in fate.reset_index(drop=True).iterrows():
        axes[1].plot([0, 1], [r.fixed_only, r.fixed_shared], color=_colour(r.model, i), lw=1.4, marker='o', ms=4, label=NAMES.get(r.model, r.model))
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(['One-model\nerrors', 'Shared\nerrors'])
    axes[1].set_ylabel('Corrected by fine-tuning')
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=6.5)
    return fig


def _png(fig, path):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=160, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    path.write_bytes(buf.getvalue())
    return base64.b64encode(buf.getvalue()).decode()


def build(root, splits=None):
    R = Results(root)
    summarize.write_all(R, splits)
    plt = _style()
    sections = []
    for sp in splits or R.splits():
        S = R.root/sp/'summary'
        C = R.root/sp/'compare'
        figs = R.root/'figures'
        figs.mkdir(exist_ok=True)
        read = lambda p: pd.read_csv(p) if p.exists() else None
        items = [('3.1 Convergence of head outputs', read(S/'measure.csv'), fig_measure),
                 ('3.2 Origin in the layer input', read(S/'exchange.csv'), fig_exchange),
                 ('3.3 Dependence on attention', read(S/'ablate.csv'), fig_ablate),
                 ('3.4 Misclassified cells', read(S/'errors.csv'), fig_errors),
                 ('3.5 Redirecting attention', read(S/'redirect.csv'), fig_redirect)]
        for title, t, f in items:
            if t is None or not len(t):
                continue
            fig = f(t, plt)
            b64 = _png(fig, figs/f'{sp}_{title.split()[0]}.png')
            plt.close(fig)
            sections.append((f'{sp}: {title}', b64, t))
        if (C/'agreement.csv').exists():
            ag, fa = pd.read_csv(C/'agreement.csv'), pd.read_csv(C/'error_fate.csv')
            fig = fig_compare(ag, fa, plt)
            b64 = _png(fig, figs/f'{sp}_3.6.png')
            plt.close(fig)
            sections.append((f'{sp}: 3.6 Agreement between models', b64, ag))
    page = ['<!doctype html><meta charset="utf-8"><title>scdissect report</title><style>body{font:14px system-ui,sans-serif;'
            'max-width:1100px;margin:24px auto;padding:0 16px;color:#1f1f1f}table{border-collapse:collapse;font-size:12px}'
            'td,th{border-bottom:1px solid #e6e5e1;padding:3px 8px;text-align:right}h2{margin-top:36px}'
            '.t{overflow-x:auto;max-height:340px}</style>', f'<h1>scdissect report: {html.escape(R.root.name)}</h1>']
    for title, b64, t in sections:
        page.append(f'<h2>{html.escape(title)}</h2><img src="data:image/png;base64,{b64}" style="max-width:100%">')
        page.append('<div class="t">'+t.round(4).head(200).to_html(index=False)+'</div>')
    out = R.root/'report.html'
    out.write_text('\n'.join(page))
    return out

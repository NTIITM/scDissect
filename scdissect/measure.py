"""Section 3.1: how the outputs of attention heads change, measured on every layer and every gene position.

For a layer with input x and keys over the cell's valid positions:
  P_h = softmax(q_h k_h^T / sqrt(d) + key padding mask)
  head output o_h = (mean over gene queries of P_h) v_h W_O^h          one vector per head and cell
  sum_h o_h + b_O == mean over gene positions of the attention module output   (checked on the first batch)

convergence(model, data) -> per layer:
  head_cka        mean linear CKA between the head outputs of the layer (head similarity)
  label_r2        fraction of head-output variance explained by cell type (mean over heads; "cell-type share")
  group_beyond    extra fraction explained by the dataset covariate (donor / study / batch) beyond cell type
  tokens_beyond   extra fraction explained by log(number of kept genes) beyond cell type
  write_ratio     mean over gene positions of |attention module output| / |attention input|
  erank           effective rank of the heads' attention rows over gene keys (mean over gene queries and cells)
divergence(model, data) -> per layer mean pairwise Jensen-Shannon divergence between the heads' attention rows."""
import math
import time

import numpy as np
import torch

from . import hooks
from ._utils import length_sorted
from .adapters.base import key_mask


# ----------------------------------------------------------------------------------------------- per-layer primitives
def probabilities(q, k, pad, causal=False):
    s = q @ k.transpose(-1, -2)/math.sqrt(q.shape[-1])
    if causal:
        return s.masked_fill(key_mask(pad, True), -torch.inf).softmax(-1)
    return s.masked_fill(pad[:, None, None, :], -torch.inf).softmax(-1)


def head_outputs(ad, att_qk, att_vo, x_qk, x_vo, pad, genes):
    """head outputs (B, H, D) with Q/K from att_qk on x_qk and V/O from att_vo on x_vo; gene-query mean of the rows"""
    q, k = ad.qk(att_qk, x_qk)
    P = probabilities(q, k, pad, ad.causal)                                # (B, H, L, L)
    g = genes.float()
    abar = (P*g[:, None, :, None]).sum(2)/g.sum(1)[:, None, None]           # (B, H, L) mean over gene queries
    v = ad.v(att_vo, x_vo)                                                 # (B, H, L, dh)
    W, _ = ad.out_proj(att_vo)
    ctx = (abar.unsqueeze(-2) @ v).squeeze(-2)                             # (B, H, dh)
    return torch.einsum('bhd,hde->bhe', ctx, W), P


def check_layer(ad, att, x, pad, genes, module_out):
    """max |sum_h o_h + b_O - gene mean of the module output| relative to the output scale"""
    o, _ = head_outputs(ad, att, att, x, x, pad, genes)
    _, b = ad.out_proj(att)
    g = genes.float()[..., None]
    ref = (module_out*g).sum(1)/g.sum(1)
    return float((o.sum(1)+b-ref).abs().max()/ref.abs().max().clamp(min=1e-6))


def write_ratio(ad, att, x, P, genes):
    """per cell: mean over gene positions of |attention module output| / |input|"""
    v = ad.v(att, x)
    W, b = ad.out_proj(att)
    out = torch.einsum('bhld,hde->ble', P @ v, W)+b
    r = out.norm(dim=-1)/x.norm(dim=-1).clamp(min=1e-6)
    g = genes.float()
    return (r*g).sum(1)/g.sum(1)


def effective_rank(P, genes):
    """per cell: mean over gene queries of exp(entropy of the normalised singular values) of the H x K matrix of the
    heads' attention rows over gene keys (rows renormalised over gene keys, then L2-normalised)"""
    out = []
    for b in range(P.shape[0]):
        gi = torch.nonzero(genes[b]).squeeze(1)
        A = P[b][:, gi][:, :, gi]
        A = A/A.sum(-1, keepdim=True).clamp(min=1e-12)
        A = A.permute(1, 0, 2)
        A = (A/A.norm(dim=-1, keepdim=True).clamp(min=1e-12)).double()
        G = A @ A.transpose(-1, -2)
        try:
            ev = torch.linalg.eigvalsh(G)
        except torch.linalg.LinAlgError:          # batched GPU solver can fail on many repeated eigenvalues; LAPACK does not
            ev = torch.linalg.eigvalsh(G.cpu()).to(G.device)
        s = ev.clamp(min=0).sqrt()
        p = s/s.sum(-1, keepdim=True)
        ent = -(p*torch.log(p.clamp(min=1e-300))).sum(-1)
        out.append(float(torch.exp(ent).mean()))
    return out


def _xlogx(p):
    return torch.where(p > 0, p*torch.log2(p.clamp(min=1e-30)), torch.zeros_like(p))


def mean_pair_jsd(A, chunk=64):
    """A (H, Q, K) rows sum to 1 -> mean over head pairs and queries of JSD(A_h[q], A_g[q]) (log base 2)"""
    H = A.shape[0]
    ent = -_xlogx(A).sum(-1)
    i, j = torch.triu_indices(H, H, 1, device=A.device)
    tot = torch.zeros((), dtype=torch.float64, device=A.device)
    for s in range(0, len(i), chunk):
        a, b = i[s:s+chunk], j[s:s+chunk]
        m = 0.5*(A[a]+A[b])
        tot += (-_xlogx(m).sum(-1)-0.5*(ent[a]+ent[b])).clamp(min=0).double().sum()
    return float(tot/(len(i)*A.shape[1]))


# --------------------------------------------------------------------------------------------- cross-cell statistics
def head_cka(X, device):
    """X (N, H, D) -> mean linear CKA over head pairs (and the full H x H matrix)"""
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    X = (X-X.mean(0, keepdim=True)).double()
    N, H, E = X.shape
    Y = X.reshape(N, H*E)
    F2 = torch.zeros(H, H, dtype=torch.float64, device=device)
    for h in range(H):
        F2[h] = ((X[:, h].T @ Y).reshape(E, H, E)**2).sum((0, 2))
    d = torch.sqrt(torch.diagonal(F2))
    M = (F2/(d[:, None]*d[None, :]).clamp(min=1e-30)).cpu().numpy()
    off = ~np.eye(H, dtype=bool)
    del Y, X
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(M[off].mean()), M


def design(labels, extra=None):
    cols = [np.ones((len(labels), 1))]
    u = np.unique(labels)
    cols.append((labels[:, None] == u[None, 1:]).astype(np.float64))
    if extra is not None:
        cols.append(extra)
    return np.concatenate(cols, 1)


def explained(X, Z, device):
    """per head fraction of the (cell-centred) variance of X (N, H, D) explained by the columns of Z (incl. intercept)"""
    X = torch.as_tensor(X, device=device, dtype=torch.float32).double()
    X = X-X.mean(0, keepdim=True)
    Q, _ = torch.linalg.qr(torch.as_tensor(Z, device=device, dtype=torch.float64))
    N, H, E = X.shape
    Y = X.reshape(N, H*E)
    tot = (Y**2).reshape(N, H, E).sum((0, 2))
    res = tot-((Q.T @ Y)**2).reshape(-1, H, E).sum((0, 2))
    return (1-res/tot.clamp(min=1e-30)).cpu().numpy()


def onehot(v):
    u = np.unique(v)
    return (v[:, None] == u[None, 1:]).astype(np.float64)


def eval_cells(model, data, split='test', cells=None, seed=0):
    """evaluation cells sorted by input length; cells = int draws a random subset (for quick runs)"""
    rows = data[split]
    arr = data.arrays(model.adapter)
    if cells:
        rows = np.sort(np.random.default_rng(seed).choice(rows, min(cells, len(rows)), replace=False))
    return length_sorted(arr['length'], rows)


# ------------------------------------------------------------------------------------------------------ analyses
def _layer_pass(model, ids, pad, vals, check=False):
    ad = model.adapter
    _, _, xs, outs = hooks.layer_inputs(model, ids, pad, vals, outputs=check)
    genes = ad.gene_mask(ids, pad)
    res = []
    for i, att in enumerate(model.attention()):
        x = xs[i]
        with torch.no_grad():
            o, P = head_outputs(ad, att, att, x, x, pad, genes)
            err = check_layer(ad, att, x, pad, genes, outs[i]) if check else None
            w = write_ratio(ad, att, x, P, genes)
            er = effective_rank(P, genes)
        res.append((o, w, er, err))
    return res


def convergence(model, data, split='test', covariate=None, cells=None, batch_size=None, verbose=True):
    """Section 3.1 measures for one model state on one evaluation split -> (summary dict, per-cell arrays)"""
    t0 = time.time()
    ad, device = model.adapter, model.device
    bs = batch_size or ad.batch['measure']
    order = eval_cells(model, data, split, cells)
    nl, Hn, E = model.n_layers, model.n_heads, model.hidden
    HO = [np.zeros((len(order), Hn, E), dtype=np.float16) for _ in range(nl)]
    W = np.zeros((len(order), nl))
    R = np.zeros((len(order), nl))
    checks = {}
    for s in range(0, len(order), bs):
        rows = order[s:s+bs]
        ids, pad, vals = model.batch(data, rows)
        res = _layer_pass(model, ids, pad, vals, check=(s == 0))
        for i, (o, w, er, err) in enumerate(res):
            HO[i][s:s+len(rows)] = o.cpu().numpy().astype(np.float16)
            W[s:s+len(rows), i] = w.cpu().numpy()
            R[s:s+len(rows), i] = er
            if err is not None:
                checks[f'decomposition_layer{i+1}'] = err
                assert err < 1e-4, f'head outputs do not reproduce the attention output in layer {i+1}: {err}'
        if s == 0:
            single = _layer_pass(model, *model.batch(data, rows[:1]))
            d = max(float((res[i][0][0]-single[i][0][0]).abs().max()/single[i][0][0].abs().max().clamp(min=1e-6))
                    for i in range(nl))
            checks['batched_vs_single'] = d
            assert d < 1e-4, d
    y = data.labels[order]
    kept = data.arrays(ad)['length'][order]-ad.special_positions
    group = data.covariate(covariate)
    group = group[order] if group is not None else None
    Zl = design(y)
    Zt = design(y, np.log(kept.astype(np.float64))[:, None])
    Zg = design(y, onehot(group)) if group is not None and len(np.unique(group[y >= 0])) > 1 else None
    layers = []
    for i in range(nl):
        X = HO[i].astype(np.float32)
        cka, mat = head_cka(X, device)
        r2 = explained(X, Zl, device)
        tok = explained(X, Zt, device)-r2
        grp = (explained(X, Zg, device)-r2) if Zg is not None else None
        layers.append(dict(layer=i+1, head_cka=cka, head_cka_matrix=mat.round(5).tolist(), label_r2=float(r2.mean()),
                           label_r2_heads=r2.round(5).tolist(), tokens_beyond=float(tok.mean()),
                           group_beyond=None if grp is None else float(grp.mean()),
                           write_ratio=float(W[:, i].mean()), erank=float(R[:, i].mean())))
        if verbose:
            print(model.name, data.name, model.state, 'layer', i+1,
                  {k: round(v, 4) for k, v in layers[-1].items() if isinstance(v, float)}, flush=True)
    summary = dict(model=model.name, dataset=data.name, split=split, state=model.state, cells=int(len(order)),
                   heads=int(Hn), checks=checks, layers=layers, seconds=time.time()-t0)
    return summary, dict(cells=order, write_ratio=W, erank=R)


def divergence(model, data, split='test', cells=None, batch_size=None, reference_erank=None, verbose=True):
    """mean pairwise JSD between heads per layer -> (summary dict, per-cell arrays).  reference_erank: per-cell effective
    ranks from convergence() for the same cells, checked on the first batch"""
    t0 = time.time()
    ad = model.adapter
    bs = batch_size or ad.batch['measure']
    order = eval_cells(model, data, split, cells)
    atts = model.attention()
    nl = len(atts)
    J = np.zeros((len(order), nl))
    checks = {}
    for s in range(0, len(order), bs):
        rows = order[s:s+bs]
        ids, pad, vals = model.batch(data, rows)
        genes = ad.gene_mask(ids, pad)
        _, _, xs, _ = hooks.layer_inputs(model, ids, pad, vals)
        with torch.no_grad():
            for l, att in enumerate(atts):
                q, k = ad.qk(att, xs[l])
                P = probabilities(q, k, pad, ad.causal)
                if s == 0 and reference_erank is not None:
                    er = np.array(effective_rank(P, genes))
                    checks[f'erank_layer{l+1}'] = float(np.abs(er-reference_erank[:len(rows), l]).max())
                    assert checks[f'erank_layer{l+1}'] < 1e-4, checks
                for b in range(len(rows)):
                    gi = torch.nonzero(genes[b]).squeeze(1)
                    A_ = P[b][:, gi][:, :, gi]
                    A_ = A_/A_.sum(-1, keepdim=True).clamp(min=1e-12)
                    J[s+b, l] = mean_pair_jsd(A_)
        if verbose and s//bs % 100 == 0:
            print(model.name, data.name, split, model.state, f'{s+len(rows)}/{len(order)}', f'{time.time()-t0:.0f}s', flush=True)
    checks['erank_checked'] = reference_erank is not None
    summary = dict(model=model.name, dataset=data.name, split=split, state=model.state, cells=int(len(order)), checks=checks,
                   layers=[dict(layer=l+1, jsd=float(J[:, l].mean())) for l in range(nl)], seconds=time.time()-t0)
    return summary, dict(cells=order, jsd=J)

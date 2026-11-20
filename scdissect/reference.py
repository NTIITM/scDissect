"""Reference quantities from the training cells, shared by Sections 3.3-3.6 (one pass over all training cells, FP32).

  linear readout   standardised multinomial logistic regression (C = 1) on the readout representation; used as the
                   readout of pretrained models (which have no trained classifier)
  markers          per training class the 50 genes with the largest (presence frequency in the class - mean presence
                   frequency in the other classes), from the model inputs (not a curated marker list)
  marker attention per head and cell: share of the head's gene-query-mean attention on own-class marker genes divided by
                   the share of those genes among the valid keys; per head the median over cells with >= 1 marker gene
  typical pattern  per layer, head, class and gene: mean attention the gene receives (summed over gene queries,
                   1 = uniform) over training cells of the class that contain the gene; fewer than 3 such cells -> mean
                   over all training cells containing it; known = gene seen in >= 3 training cells
  probes           per late-layer head (last third of the layers): standardised multinomial logistic regression (C = 1)
                   on the gene-query-mean head output; per-head training mean of the head outputs
fit(model, data) -> Reference (a dict of arrays, saved as .npz)."""
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from . import hooks
from ._utils import length_sorted

NMARK = 50


def late_layers(nl):
    """the last third of the layers (at least one)"""
    return list(range(nl-max(1, nl//3), nl))


def gene_index(model, data):
    """compact index of every gene token used in this dataset: lookup (vocab,) -> 0..G-1, -1 elsewhere"""
    ad = model.adapter
    arr = data.arrays(ad)
    ids_all = arr[f'{ad.prefix}_ids']
    length = np.asarray(arr['length'])
    toks, top = [], 0
    for s in range(0, len(length), 8192):
        ids = np.asarray(ids_all[s:s+8192])
        top = max(top, int(ids.max()))
        pad = np.arange(ids.shape[1])[None, :] >= length[s:s+8192, None]
        gm = ad.gene_mask(torch.as_tensor(ids.astype(np.int64)), torch.as_tensor(pad)).numpy()
        toks.append(np.unique(ids[gm]))
    tok = np.unique(np.concatenate(toks))
    look = np.full(top+1, -1, dtype=np.int64)
    look[tok] = np.arange(len(tok))
    return look


def fit_probe(X, y, ncls, device, iters=200):
    """multinomial logistic regression, loss = mean CE + ||W||^2 / (2N)  (sklearn C = 1), standardised X"""
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    mu = X.mean(0)
    sd = X.std(0).clamp(min=1e-6)
    X = (X-mu)/sd
    y = torch.as_tensor(y, device=device)
    W = torch.zeros(X.shape[1], ncls, device=device, requires_grad=True)
    b = torch.zeros(ncls, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn='strong_wolfe', tolerance_grad=1e-6)
    N = len(y)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W+b, y)+(W**2).sum()/(2*N)
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        acc = float(((X @ W+b).argmax(1) == y).float().mean())
    return W.detach().cpu().numpy(), b.detach().cpu().numpy(), mu.cpu().numpy(), sd.cpu().numpy(), acc


def fit(model, data, cells=None, batch_size=None, verbose=True):
    """-> (Reference arrays dict, summary dict)"""
    t0 = time.time()
    ad, device = model.adapter, model.device
    bs = batch_size or ad.batch['reference']
    ctl = hooks.install(model)
    nl, H, E = model.n_layers, model.n_heads, model.hidden
    late = late_layers(nl)
    y_all = data.labels
    train = data['train']
    if cells:
        train = np.random.default_rng(0).choice(train, cells, replace=False)
    rows = length_sorted(data.arrays(ad)['length'], train)
    y = y_all[rows]
    classes = np.unique(y)
    cidx = np.full(int(y_all.max())+1, -1)
    cidx[classes] = np.arange(len(classes))
    Cn = len(classes)
    look = torch.as_tensor(gene_index(model, data), device=device)
    G = int(look.max())+1
    # ---- markers from the model inputs of the training cells
    pres = torch.zeros(Cn, G, device=device)
    ccount = torch.zeros(Cn, device=device)
    for s in range(0, len(rows), 256):
        r = rows[s:s+256]
        ids, pad, vals = model.batch(data, r)
        gm = ad.gene_mask(ids, pad)
        cl = torch.as_tensor(cidx[y_all[r]], device=device)
        onehot = torch.zeros(len(r), G, device=device)
        onehot.scatter_(1, torch.where(gm, look[ids], 0), gm.float())
        pres.index_add_(0, cl, onehot)
        ccount.index_add_(0, cl, torch.ones(len(r), device=device))
    freq = pres/ccount[:, None]
    diff = torch.stack([freq[c]-torch.cat([freq[:c], freq[c+1:]]).mean(0) for c in range(Cn)])
    markers = diff.topk(NMARK, dim=1).indices
    is_marker = torch.zeros(Cn, G, dtype=torch.bool, device=device)
    is_marker.scatter_(1, markers, True)
    # ---- one pass over the training cells
    tsum = torch.zeros(nl, H, Cn*G, device=device)
    tcnt = torch.zeros(Cn*G, device=device)
    reps = np.zeros((len(rows), E), dtype=np.float32)
    heads = {l: np.zeros((len(rows), H, E), dtype=np.float16) for l in late}
    menr = np.full((len(rows), nl, H), np.nan, dtype=np.float32)
    ctl.reset()
    ctl.record = set(range(nl))
    ctl.heads = set(late)
    checked = False
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            r = rows[s:s+bs]
            ids, pad, vals = model.batch(data, r)
            gm = ad.gene_mask(ids, pad)
            ctl.set_batch(pad, gm)
            calls = ctl.calls
            logits, rep = model.forward(ids, pad, vals)
            assert ctl.calls-calls == nl
            if not checked:                                           # custom path == native path
                saved = ctl.record
                ctl.record = set()
                _, ref_rep = model.forward(ids, pad, vals)
                ctl.record = saved
                err = float((rep-ref_rep).abs().max()/ref_rep.abs().max())
                assert err < 1e-4, err
                checked = err
                ctl.set_batch(pad, gm)
                model.forward(ids, pad, vals)
            reps[s:s+len(r)] = rep.float().cpu().numpy()
            cl = torch.as_tensor(cidx[y_all[r]], device=device)
            gi = torch.where(gm, look[ids], 0)
            flat = (cl[:, None]*G+gi)[gm]
            tcnt.index_add_(0, flat, torch.ones(len(flat), device=device))
            own = is_marker[cl].gather(1, gi) & gm
            nown = own.sum(1).float()
            nvalid = (~pad).sum(1).float()
            ng = gm.sum(1).float()
            Arec = torch.stack([ctl.rec[l]['received'] for l in range(nl)])          # (nl, B, H, L)
            tsum.index_add_(2, flat, Arec.permute(0, 2, 1, 3)[:, :, gm])
            share_att = (Arec*own[None, :, None].float()).sum(-1)/ng[None, :, None]
            ratio = (share_att/(nown/nvalid)[None, :, None]).permute(1, 0, 2)
            ratio = torch.where((nown > 0)[:, None, None], ratio, torch.full_like(ratio, float('nan')))
            menr[s:s+len(r)] = ratio.cpu().numpy()
            hs = torch.stack([ctl.rec[l]['heads'] for l in late]).half().cpu().numpy()
            for j, l in enumerate(late):
                heads[l][s:s+len(r)] = hs[j]
    ctl.reset()
    tsum = tsum.view(nl, H, Cn, G)
    tcnt = tcnt.view(Cn, G)
    gcnt = tcnt.sum(0)
    typical = torch.where(tcnt[None, None] >= 3, tsum/tcnt[None, None].clamp(min=1), (tsum.sum(2)/gcnt.clamp(min=1))[:, :, None])
    known = (gcnt >= 3).cpu().numpy()
    del tsum
    lr = LogisticRegression(C=1.0, max_iter=3000)
    mu = reps.mean(0)
    sd = reps.std(0).clip(min=1e-6)
    lr.fit((reps-mu)/sd, y)
    lin_acc = float(lr.score((reps-mu)/sd, y))
    assert np.array_equal(lr.classes_, classes)
    yc = cidx[y]
    probes = {k: [] for k in ('W', 'b', 'mu', 'sd', 'acc')}
    hmean = np.zeros((len(late), H, E), dtype=np.float32)
    for j, l in enumerate(late):
        for h in range(H):
            X = heads[l][:, h].astype(np.float32)
            hmean[j, h] = X.mean(0)
            for k, v in zip(('W', 'b', 'mu', 'sd', 'acc'), fit_probe(X, yc, Cn, device)):
                probes[k].append(v)
        del heads[l]
    ref = dict(classes=classes, late=np.array(late), markers=markers.cpu().numpy(), gene_lookup=look.cpu().numpy(),
               typical=typical.cpu().numpy().astype(np.float16), known=known, lin_mu=mu, lin_sd=sd,
               lin_coef=lr.coef_.astype(np.float32), lin_intercept=lr.intercept_.astype(np.float32),
               probe_W=np.stack(probes['W']).astype(np.float32), probe_b=np.stack(probes['b']), probe_mu=np.stack(probes['mu']),
               probe_sd=np.stack(probes['sd']), probe_acc=np.array(probes['acc']), head_train_mean=hmean,
               train_rows=rows, train_reps=reps.astype(np.float16), marker_enrichment=np.nanmedian(menr, axis=0))
    summary = dict(model=model.name, dataset=data.name, state=model.state, train_cells=int(len(rows)), classes=int(Cn), genes=G,
                   custom_vs_native=checked, lin_train_acc=lin_acc, probe_train_acc_median=float(np.median(probes['acc'])),
                   seconds=time.time()-t0)
    if verbose:
        print(model.name, data.name, model.state, 'reference done', f'{time.time()-t0:.0f}s lin acc {lin_acc:.3f}', flush=True)
    return ref, summary


# ------------------------------------------------------------------------------------------------- readout helpers
class Linear:
    """the linear readout of a Reference; classes = training classes"""
    def __init__(self, ref, device):
        self.mu = torch.as_tensor(ref['lin_mu'], device=device)
        self.sd = torch.as_tensor(ref['lin_sd'], device=device)
        self.W = torch.as_tensor(ref['lin_coef'], device=device)
        self.b = torch.as_tensor(ref['lin_intercept'], device=device)
        self.classes = torch.as_tensor(ref['classes'], device=device)

    def logits(self, rep):
        return ((rep.float()-self.mu)/self.sd) @ self.W.T+self.b

    def predict(self, rep):
        lg = self.logits(rep)
        return self.classes[lg.argmax(1)], margin(lg)


def margin(logits):
    lp = logits.float().log_softmax(1)
    t = lp.topk(2, dim=1).values
    return t[:, 0]-t[:, 1]


def readouts(logits, rep, lin, finetuned):
    """-> {name: (predicted class, margin)}: 'lin' always, 'own' (the trained classifier) for fine-tuned models"""
    out = {'lin': lin.predict(rep)}
    if finetuned:
        out['own'] = (logits.argmax(1), margin(logits))
    return out


def second_classes(logits, rep, lin, finetuned):
    out = {'lin': lin.classes[lin.logits(rep).topk(2, dim=1).indices[:, 1]]}
    if finetuned:
        out['own'] = logits.topk(2, dim=1).indices[:, 1]
    return out

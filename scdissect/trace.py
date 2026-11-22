"""Section 3.4: on misclassified cells (true type A predicted as B), where does B come from?

errors(model, data, ref, att) -> per evaluation cell
  votes        class predicted by every late-layer head probe from the cell's head output (n_late, H)
  agreement    per late layer, mean pairwise cosine between head outputs centred by each head's training mean, averaged
  similarity   per layer, Pearson correlation of log(x + EPS) between the head-mean attention the cell's genes receive and
               every class's typical pattern (mean over heads), over the cell's known genes        (n_layers, classes)
  knn          majority class among the 15 nearest training cells (cosine, readout representation of this state);
               ties -> the class with the larger summed similarity
summarize(pre_trace, ft_trace, inputs) -> per-state statistics of the paper:
  vote_B / vote_A       share of late-layer head votes for the predicted wrong type B / the true type A on errors
  inherited             error whose B is already the kNN majority in the PRETRAINED representation
  input_favour_B        number of input-only methods (0-6) scoring B above A (errors) and second class above A (controls)
  bias_by_layer         similarity to the typical pattern of B minus that of A, per layer"""
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from . import hooks
from .hooks import EPS, pearson
from .inputs import favouring
from .reference import Linear, readouts

KNN = 15


def errors(model, data, ref, att, split='test', batch_size=None, verbose=True):
    """att: output arrays of ablate.attention() for the same model and split (defines the cells and their order)"""
    t0 = time.time()
    ad, device = model.adapter, model.device
    bs = batch_size or ad.batch['trace']
    lin = Linear(ref, device)
    ctl = hooks.install(model)
    ft = model.finetuned
    nl, H = model.n_layers, model.n_heads
    late = [int(l) for l in ref['late']]
    classes = ref['classes']
    Cn = len(classes)
    look = torch.as_tensor(ref['gene_lookup'], device=device)
    known = torch.as_tensor(ref['known'], device=device)
    ltyp_log = torch.log(torch.as_tensor(ref['typical'], device=device).float().mean(1)+EPS)    # (nl, C, G)
    PW, Pb = torch.as_tensor(ref['probe_W'], device=device), torch.as_tensor(ref['probe_b'], device=device)
    Pmu, Psd = torch.as_tensor(ref['probe_mu'], device=device), torch.as_tensor(ref['probe_sd'], device=device)
    hmean = torch.as_tensor(ref['head_train_mean'], device=device)
    train_reps = torch.as_tensor(ref['train_reps'], device=device).float()
    train_reps = train_reps/train_reps.norm(dim=1, keepdim=True).clamp(min=1e-12)
    train_y = torch.as_tensor(data.labels[ref['train_rows']], device=device)
    rows = att['rows']
    N = len(rows)
    votes = np.zeros((N, len(late), H), np.int16)
    agree = np.zeros(N, np.float32)
    sims = np.zeros((N, nl, Cn), np.float16)
    knn = np.zeros(N, np.int16)
    base = {n: np.zeros(N, np.int16) for n in (['lin', 'own'] if ft else ['lin'])}
    ctl.reset()
    ctl.record = set(range(nl))
    ctl.heads = set(late)
    iu = torch.triu_indices(H, H, 1, device=device)
    cls_t = torch.as_tensor(classes, device=device)
    with torch.no_grad():
        for s in range(0, N, bs):
            r = rows[s:s+bs]
            sl = slice(s, s+len(r))
            ids, pad, vals = model.batch(data, r)
            gm = ad.gene_mask(ids, pad)
            ctl.set_batch(pad, gm)
            logits, rep = model.forward(ids, pad, vals)
            for n, (p, _) in readouts(logits, rep, lin, ft).items():
                base[n][sl] = p.cpu().numpy()
            gi = torch.where(gm, look[ids], 0)
            m = gm & known[gi]
            ag = []
            for l in range(nl):
                la = torch.log(ctl.rec[l]['received'].mean(1)+EPS)
                t = ltyp_log[l][:, gi].permute(1, 0, 2)
                sims[sl, l] = pearson(la[:, None].expand_as(t), t, m[:, None].expand_as(t)).cpu().numpy().astype(np.float16)
                if l in late:
                    j = late.index(l)
                    ho = ctl.rec[l]['heads']
                    X = (ho-Pmu[j*H:(j+1)*H][None])/Psd[j*H:(j+1)*H][None]
                    lg = torch.einsum('bhe,hec->bhc', X, PW[j*H:(j+1)*H])+Pb[j*H:(j+1)*H][None]
                    votes[sl, j] = cls_t[lg.argmax(-1)].cpu().numpy()
                    c = ho-hmean[j][None]
                    c = c/c.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    cos = c @ c.transpose(1, 2)
                    ag.append(cos[:, iu[0], iu[1]].mean(1))
            agree[sl] = torch.stack(ag, 1).mean(1).cpu().numpy()
            q = rep.float()/rep.float().norm(dim=1, keepdim=True).clamp(min=1e-12)
            v, ix = (q @ train_reps.T).topk(KNN, dim=1)
            ny = train_y[ix]
            score = torch.zeros(len(r), int(train_y.max())+1, device=device)
            cnt = torch.zeros_like(score)
            cnt.scatter_add_(1, ny, torch.ones_like(v))
            score.scatter_add_(1, ny, v)
            knn[sl] = (cnt*1e3+score).argmax(1).cpu().numpy()
    ctl.reset()
    # the two passes use different batch sizes, so floating-point results differ in the last bits and a near-tied cell
    # can change its predicted class; allow at most 0.2% of the cells (at least 2), and record how many differ
    mismatch = {}
    for n in base:
        mismatch[n] = int((base[n] != att[f'{n}_base']).sum())
        if mismatch[n] > max(2, int(0.002*N)):
            raise AssertionError(f'{n} predictions differ from ablate.attention() on {mismatch[n]} of {N} cells')
    out = dict(rows=rows, labels=data.labels[rows], classes=classes, late=np.array(late), votes=votes, agreement=agree,
               similarity=sims, knn=knn, **{f'{n}_base': v for n, v in base.items()})
    return out, dict(model=model.name, dataset=data.name, split=split, state=model.state, cells=int(N), baseline_mismatch=mismatch,
                seconds=time.time()-t0)


# ---------------------------------------------------------------------------------------------------- summaries
def primary(tr, finetuned):
    """prediction of the model's own readout: trained classifier for fine-tuned states, linear readout otherwise"""
    return tr['own_base'] if finetuned else tr['lin_base']


def stratified_auc(score, pos, cls):
    v, w = [], []
    for c in np.unique(cls):
        m = cls == c
        if pos[m].sum() >= 1 and (~pos[m]).sum() >= 1:
            v.append(roc_auc_score(pos[m], score[m]))
            w.append(m.sum())
    return float(np.average(v, weights=w)) if v else np.nan


def summarize(tr, finetuned, pre_tr=None, inp=None, att=None):
    """statistics of one model state (Fig. 5 and Supplementary Fig. S9 of the paper)
    tr / pre_tr: errors() output of this state / of the pretrained state (for inheritance and pretrained votes)
    inp: inputs.fit() output; att: ablate.attention() output of this state (second class for control cells)"""
    y = tr['labels']
    pred = primary(tr, finetuned)
    err = pred != y
    row = dict(errors=int(err.sum()), cells=int(len(y)))
    v = tr['votes']
    row['vote_B'] = float((v[err] == pred[err][:, None, None]).mean()) if err.any() else np.nan
    row['vote_A'] = float((v[err] == y[err][:, None, None]).mean()) if err.any() else np.nan
    if pre_tr is not None and err.any():
        assert np.array_equal(pre_tr['rows'], tr['rows'])
        row['pre_vote_B'] = float((pre_tr['votes'][err] == pred[err][:, None, None]).mean())
        inh = pre_tr['knn'][err] == pred[err]
        vb = (v[err] == pred[err][:, None, None]).mean((1, 2))
        row['inherited_share'] = float(inh.mean())
        row['vote_B_inherited'] = float(vb[inh].mean()) if inh.any() else np.nan
        row['vote_B_not_inherited'] = float(vb[~inh].mean()) if (~inh).any() else np.nan
    row['agreement_auc'] = stratified_auc(tr['agreement'], err, y)
    sim = tr['similarity'].astype(np.float32)
    cl = tr['classes']
    cpos = {int(c): i for i, c in enumerate(cl)}
    ok = err & np.isin(y, cl) & np.isin(pred, cl)
    bias = None
    if ok.any():
        ia = np.array([cpos[int(c)] for c in y[ok]])
        ib = np.array([cpos[int(c)] for c in pred[ok]])
        s = sim[ok]
        bias = s[np.arange(len(ia)), :, ib]-s[np.arange(len(ia)), :, ia]
        row['bias_layer1'] = float(bias[:, 0].mean())
        row['bias_last'] = float(bias[:, -1].mean())
        row['B_most_similar_last'] = float((s[:, -1].argmax(1) == ib).mean())
    hist = {}
    if inp is not None and err.any():
        icl = inp['classes']
        e = np.where(err & np.isin(y, icl) & np.isin(pred, icl))[0]
        n_err = favouring(inp, tr['rows'][e], y[e], pred[e])
        hist['error'] = n_err
        if att is not None:
            assert np.array_equal(att['rows'], tr['rows'])
            sec = att[('own' if finetuned else 'lin')+'_second']
            cc = np.where(~err & np.isin(y, np.unique(y[e])) & np.isin(sec, icl))[0]
            hist['control'] = favouring(inp, tr['rows'][cc], y[cc], sec[cc])
        for g, n in hist.items():
            h = np.bincount(n[n >= 0], minlength=7)/max((n >= 0).sum(), 1)
            row.update({f'{g}_favour_B_k{k}': float(h[k]) for k in range(7)})
            row[f'{g}_favour_B_4plus'] = float(h[4:].sum())
    return row, (bias.mean(0) if bias is not None else None)

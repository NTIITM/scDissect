"""Fine-tuning for cell-type annotation under the paper's protocol, then FP32 evaluation on all test cells.

Protocol (defaults): all parameters trained, AdamW lr 1e-5, weight decay 0.01 on matrices only, gradient clipping 1.0,
16 cells per step (micro-batches per model), bf16 autocast, up to 8 epochs, early stopping on validation macro F1 with
patience 3 (best epoch kept).  The learning rate is fixed, not tuned, so that all models are compared under one setting.
finetune(model, data, seed, out) writes out/{best_model.pt, result.json, history.json, <split>_logits.npy} and returns
the fine-tuned Model."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from ._utils import seed_all, sha256, versions, write_json
from .model import Model

PROTOCOL = dict(lr=1e-5, weight_decay=0.01, clip=1.0, batch=16, epochs=8, patience=3)


def param_groups(module, weight_decay):
    decay, no_decay = [], []
    for _, p in module.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]


def scores(y, logits, labels):
    p = logits.argmax(1)
    return {'macro_f1': float(f1_score(y, p, labels=labels, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, p)), 'cells': int(len(y))}


def finetune(model, data, seed, out, protocol=None, smoke=False, verbose=True):
    """model: a pretrained Model from sd.load(name, data=data, seed=seed); the classifier must be freshly initialised
    with this seed (sd.load does that).  Returns the fine-tuned Model (best epoch)."""
    cfg = dict(PROTOCOL, **(protocol or {}))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ad, module, device = model.adapter, model.module, model.device
    assert not model.finetuned, 'start from a pretrained model'
    seed_all(seed)
    if model.seed != seed:                         # rebuild so that the classifier initialisation follows this seed
        module, _ = ad.build(model.n_classes, seed)
        module.to(device)
    ad.set_checkpointing(module, True)
    for p in module.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(param_groups(module, cfg['weight_decay']), lr=cfg['lr'], foreach=False)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed+100000)
    y = data.labels
    train, val, test = data['train'], data['val'], data['test']
    if smoke:
        train, val, test = train[:64], val[:32], test[:32]
    seen = np.unique(y[train])
    B, mb = cfg['batch'], ad.batch['train_micro']
    tmp_model = Model(ad, module, model.n_classes, f'seed{seed}', device, model.report, seed=seed)
    best, stale, history, step = -1.0, 0, [], 0
    for epoch in range(1, (1 if smoke else cfg['epochs'])+1):
        module.train()
        order = rng.permutation(train)
        losses = []
        for s in range(0, len(order), B):
            rows = order[s:s+B]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for m in range(0, len(rows), mb):
                sub = rows[m:m+mb]
                ids, pad, vals = tmp_model.batch(data, sub)
                target = torch.as_tensor(y[sub], device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = ad.forward(module, ids, pad, vals)[0]
                loss = F.cross_entropy(logits.float(), target, reduction='sum')/len(rows)
                loss.backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(module.parameters(), cfg['clip'])
            opt.step()
            step += 1
            losses.append(total)
        vlog = tmp_model.predict(data, val, fp32=False)
        v = scores(y[val], vlog, seen)
        improved = v['macro_f1'] > best
        history.append(dict(epoch=epoch, step=step, train_loss=float(np.mean(losses)), val=v, improved=improved, seconds=time.time()-t0))
        if verbose:
            print(history[-1], flush=True)
        if improved:
            best, stale = v['macro_f1'], 0
            tmp = out/'best_model.pt.tmp'
            torch.save({k: t.detach().cpu() for k, t in module.state_dict().items()}, tmp)
            tmp.replace(out/'best_model.pt')
        else:
            stale += 1
            if stale >= cfg['patience']:
                break
        write_json(out/'history.json', history)
    write_json(out/'history.json', history)
    module.load_state_dict(torch.load(out/'best_model.pt', map_location='cpu', weights_only=True), strict=True)
    ad.set_checkpointing(module, False)
    module.eval()
    vlog = tmp_model.predict(data, val)
    tlog = tmp_model.predict(data, test)
    np.save(out/'val_logits.npy', vlog)
    np.save(out/'test_logits.npy', tlog)
    extra = {}
    if 'test_iid' in data.splits:
        ilog = tmp_model.predict(data, data['test_iid'])
        np.save(out/'test_iid_logits.npy', ilog)
        il = np.unique(y[data['test_iid']])
        extra = dict(test_iid=scores(y[data['test_iid']], ilog, il), test_iid_seen_classes=scores(y[data['test_iid']], ilog, np.intersect1d(il, seen)))
    tl = np.unique(y[test])
    result = dict(model=ad.name, arch=ad.name, dataset=data.name, seed=seed, smoke=smoke, classes=model.n_classes, config=cfg,
                  best_epoch=max((h for h in history if h['improved']), key=lambda h: h['epoch'])['epoch'], epochs_run=len(history),
                  val=scores(y[val], vlog, seen), test=scores(y[test], tlog, tl), test_seen_classes=scores(y[test], tlog, np.intersect1d(tl, seen)),
                  **extra, checkpoint_sha256=sha256(out/'best_model.pt'), model_report=model.report, versions=versions(),
                  seconds=time.time()-t0, test_used_for_training=False)
    write_json(out/'result.json', result)
    if verbose:
        print('RESULT', ad.name, data.name, seed, result['test'], flush=True)
    return Model(ad, module, model.n_classes, f'seed{seed}', device, model.report, result, seed)

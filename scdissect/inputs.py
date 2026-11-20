"""Input-only classifiers (Section 3.4): does the input expression itself favour the wrong type?  CPU, model independent.

Input: panel expression of every cell (all panel genes, before the position cap), x = log1p(1e4 * count / panel total),
fitted on all training cells; scores for every evaluation cell and every training class, six methods:
  lr        standardised multinomial logistic regression, C = 1               (log probability)
  mlp       one hidden layer of 256 units, sklearn defaults, random_state 0  (log probability)
  knn       PCA to 50 dimensions (fit on training cells), 15 nearest training cells by cosine (vote share)
  centroid  cosine similarity to the class centroid in the same PCA space
  bulk      Pearson correlation with the class-mean input
  marker    mean x over the class's 50 marker genes (largest presence-frequency difference, training cells)"""
import time

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

METHODS = ('lr', 'mlp', 'knn', 'centroid', 'bulk', 'marker')
NMARK, KNN = 50, 15


def normalised(data):
    x = data.panel_expression().tocsr().astype(np.float64)
    tot = np.asarray(x.sum(1)).ravel()
    x = sparse.diags(1e4/np.maximum(tot, 1e-12)) @ x
    x.data = np.log1p(x.data)
    return x


def fit(data, split='test', verbose=True):
    """-> (arrays: rows, labels, classes, markers, score_<method>; summary)"""
    t0 = time.time()
    x = normalised(data)
    y, train, test = data.labels, data['train'], data[split]
    Xtr, Xte = x[train].toarray(), x[test].toarray()
    ytr = y[train]
    classes = np.unique(ytr)
    Cn = len(classes)
    scores, acc = {}, {}
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(Ztr, ytr)
    scores['lr'] = lr.predict_log_proba(Zte)
    mlp = MLPClassifier(hidden_layer_sizes=(256,), random_state=0).fit(Ztr, ytr)
    scores['mlp'] = np.log(np.clip(mlp.predict_proba(Zte), 1e-12, None))
    pca = PCA(50, random_state=0).fit(Xtr)
    Ptr, Pte = pca.transform(Xtr), pca.transform(Xte)
    _, ix = NearestNeighbors(n_neighbors=KNN, metric='cosine').fit(Ptr).kneighbors(Pte)
    cidx = {c: i for i, c in enumerate(classes)}
    vote = np.zeros((len(test), Cn))
    for i, row in enumerate(ix):
        for j in row:
            vote[i, cidx[ytr[j]]] += 1/KNN
    scores['knn'] = vote
    unit = lambda a: a/np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-12)
    cen = np.stack([Ptr[ytr == c].mean(0) for c in classes])
    scores['centroid'] = unit(Pte) @ unit(cen).T
    mean = np.stack([Xtr[ytr == c].mean(0) for c in classes])
    zc = lambda a: (a-a.mean(1, keepdims=True))/a.std(1, keepdims=True).clip(min=1e-12)
    scores['bulk'] = zc(Xte) @ zc(mean).T/Xte.shape[1]
    pres = np.stack([(Xtr[ytr == c] > 0).mean(0) for c in classes])
    mark = np.stack([np.argsort(-(pres[i]-np.delete(pres, i, 0).mean(0)), kind='stable')[:NMARK] for i in range(Cn)])
    scores['marker'] = np.stack([Xte[:, mark[i]].mean(1) for i in range(Cn)], 1)
    for k, v in scores.items():
        acc[k] = float((classes[v.argmax(1)] == y[test]).mean())
    out = dict(rows=test, labels=y[test], classes=classes, markers=mark, **{f'score_{k}': v.astype(np.float32) for k, v in scores.items()})
    if verbose:
        print(data.name, split, 'input methods', acc, f'{time.time()-t0:.0f}s', flush=True)
    return out, dict(dataset=data.name, split=split, test_cells=int(len(test)), train_cells=int(len(train)), test_accuracy=acc,
                     seconds=time.time()-t0)


def favouring(inp, rows, A, B):
    """number of input methods (0-6) that score class B above class A for the given evaluation rows; -1 where a class
    is not a training class"""
    order = np.argsort(inp['rows'])
    pos = order[np.searchsorted(inp['rows'][order], rows)]
    assert np.array_equal(inp['rows'][pos], rows)
    ipos = {int(c): i for i, c in enumerate(inp['classes'])}
    ok = np.array([int(a) in ipos and int(b) in ipos for a, b in zip(A, B)], dtype=bool)
    ia = np.array([ipos.get(int(a), 0) for a in A], dtype=int)
    ib = np.array([ipos.get(int(b), 0) for b in B], dtype=int)
    n = sum((inp[f'score_{m}'][pos][np.arange(len(rows)), ib] > inp[f'score_{m}'][pos][np.arange(len(rows)), ia]).astype(int)
            for m in METHODS)
    return np.where(ok, n, -1)

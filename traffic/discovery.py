"""Label-free old/new refinement and representative discovery."""
import warnings

import numpy as np
import torch
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances_argmin
from sklearn.mixture import GaussianMixture
from torch import nn
from torch.nn import functional as F


def refine(z, s, threshold, seed):
    z = z.detach()
    old = s >= threshold
    confident = np.abs(s-threshold) >= .03
    history = []
    clf = nn.Sequential(nn.Linear(64,32), nn.ReLU(), nn.Linear(32,2)).to(z.device)
    opt = torch.optim.AdamW(clf.parameters(),lr=.001,weight_decay=.0001)
    for step in range(3):
        rows = np.flatnonzero(confident)
        labels = (~old[rows]).astype(np.int64)
        sizes = np.bincount(labels,minlength=2)
        record = dict(round=step+1, confident=sizes.tolist())
        history.append(record)
        if sizes.min()<5:
            record['fallback']='too few confident examples'
            break
        xx = z[torch.as_tensor(rows,device=z.device)]
        yy = torch.as_tensor(labels,device=z.device)
        weights = 1/torch.tensor(sizes,dtype=torch.float32,device=z.device)
        for epoch in range(5):
            for idx in torch.randperm(len(yy),device=z.device).split(128):
                loss = F.cross_entropy(clf(xx[idx]),yy[idx],weight=weights)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            score = -clf(z).log_softmax(1)[:,0].cpu().numpy().astype(float)
        if not np.isfinite(score).all() or np.ptp(score)<1e-10:
            record['fallback']='constant or invalid score'
            break
        score = ((score-score.min())/np.ptp(score))[:,None]
        gmm = GaussianMixture(2,random_state=seed+step).fit(score)
        if not gmm.converged_:
            record['fallback']='GMM did not converge'
            break
        q = gmm.predict_proba(score)[:,gmm.means_.argmin()]
        candidate = q >= .5
        if min(candidate.sum(),(~candidate).sum())<5:
            record['fallback']='degenerate split'
            break
        old,confident = candidate,(q>=.95)|(q<.05)
        record['old']=int(old.sum())
    return old,history


def cluster(x,seed):
    if len(x)<2:
        return None,None,'fewer than two candidates'
    idx = np.random.default_rng(seed).choice(len(x),min(1000,len(x)),replace=False)
    ap = AffinityPropagation(damping=.85,max_iter=400,random_state=seed)
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('always')
        ap.fit(x[idx])
    if any(issubclass(w.category,ConvergenceWarning) for w in log) or not len(ap.cluster_centers_indices_):
        return None,None,'AP failed to converge'
    centers = x[idx[ap.cluster_centers_indices_]]
    labels = pairwise_distances_argmin(x,centers)
    labels[idx] = ap.labels_
    used,labels = np.unique(labels,return_inverse=True)
    if not len(used) or used.min()<0:
        return None,None,'invalid AP labels'
    return labels, centers[used], None

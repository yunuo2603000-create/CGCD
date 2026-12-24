"""Offline metrics only. There is no label feedback into CGCD."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             precision_recall_fscore_support, f1_score)
from sklearn.preprocessing import normalize

from .data import OLD, CLASSES, write
from .discovery import cluster


def match(y,pred):
    """One-to-one matching. Zero-overlap pairs and surplus clusters remain errors."""
    truth,i = np.unique(y,return_inverse=True)
    ids,j = np.unique(pred,return_inverse=True)
    counts = np.zeros((len(truth),len(ids)),dtype=int)
    np.add.at(counts,(i,j),1)
    a,b = linear_sum_assignment(-counts)
    return {int(ids[c]):int(truth[r]) for r,c in zip(a,b) if counts[r,c]>0}


def mapping(y,pseudo):
    valid = (y>=OLD)&(pseudo>=OLD)
    return match(y[valid],pseudo[valid])


def discovery_metrics(y, pseudo, lookup):
    """Evaluate the actual accepted pseudo-labels, including rejected novel rows in coverage."""
    novel = y >= OLD
    kept = novel & (pseudo >= OLD)
    mapped = np.array([lookup.get(int(k), -1) for k in pseudo])
    hits = int((kept & (mapped == y)).sum())
    return dict(coverage=float(kept.sum()/max(1, novel.sum())),
                correct_fraction=float(hits/max(1, novel.sum())),
                accepted_ari=float(adjusted_rand_score(y[kept],pseudo[kept]))
                if kept.sum() > 1 else None)


def diagnostic(x, truth, seed):
    idx = truth>=OLD
    y = truth[idx]
    x = normalize(x[idx])
    km = KMeans(n_clusters=2,n_init=10,random_state=seed).fit_predict(x)
    ap,_,failure = cluster(x,seed)
    stats = {}
    for name,pred in [('kmeans',km),('ap',ap)]:
        if pred is None:
            stats[name] = {'failure':failure}
            continue
        lookup = match(y,pred)
        mapped = np.array([lookup.get(int(k),-1) for k in pred])
        stats[name] = dict(ARI=float(adjusted_rand_score(y,pred)),
                           NMI=float(normalized_mutual_info_score(y,pred)),
                           accuracy=float(np.mean(mapped==y)),clusters=len(np.unique(pred)))
    return stats


def detection(y,splits):
    truth = y>=OLD
    result = {}
    for name,new in splits.items():
        p,r,f,_ = precision_recall_fscore_support(truth,new,average='binary',zero_division=0)
        result[name] = dict(precision=float(p),recall=float(r),f1=float(f),
                            old_false_positive=float(new[~truth].mean()))
    return result


def test_metrics(y, before, after, lookup):
    old = y<OLD
    pred = np.array([k if k<OLD else lookup.get(int(k),-1) for k in after])
    initial = float(np.mean(before[old]==y[old]))
    current = float(np.mean(pred[old]==y[old]))
    return dict(macro_f1=float(f1_score(y,pred,labels=np.arange(len(CLASSES)),average='macro',
                                        zero_division=0)),
                novel_accuracy=float(np.mean(pred[~old]==y[~old])),old_before=initial,
                old_after=current,old_drop_pp=100*(initial-current),
                unmatched=int((pred==-1).sum()))


def report(out, results):
    rows = []
    for seed,groups in results.items():
        for group,g in groups.items():
            metrics = {k:g[k] for k in ('diagnostic','detection','discovery','test') if k in g}
            if group == 'S':
                metrics.update({k:g['train'][k] for k in
                                ('microclusters','estimated_k','selected_novel','deferred')})
            row = pd.json_normalize(metrics).iloc[0].to_dict() if metrics else {}
            row.update(seed=seed,group=group,clusters=g.get('train',{}).get('clusters'),
                       failure=g.get('train',{}).get('expansion_failure'))
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'paired.csv',index=False)
    numeric = frame.drop(columns=['seed','group']).select_dtypes('number').columns
    frame.groupby('group')[numeric].agg(['count','mean','std']).to_csv(out/'summary.csv')
    if 'S' in frame.group.values:
        write(out/'decision.json',dict(branch='semantic',seeds=sorted(results),
                                       tested=[s for s,g in results.items() if 'test' in g['S']]))
        return
    paired = [s for s,g in results.items() if all('test' in g.get(m,{}) for m in 'BD')]
    decision = dict(paired_seeds=paired,decision='pending',reason='Need three complete paired tests')
    if set(paired)=={42,43,44}:
        keys = ['novel_accuracy','macro_f1','old_drop_pp']
        diff = np.array([[results[s]['D']['test'][k]-results[s]['B']['test'][k] for k in keys]
                         for s in paired])
        wins = int((diff[:,0]>0).sum())
        yes = wins>=2 and diff[:,1].mean()>=0 and diff[:,2].mean()<=0
        decision = dict(paired_seeds=paired,decision='D' if yes else 'B',wins=wins,
                        mean_D_minus_B=dict(zip(keys,diff.mean(0).tolist())),
                        sample_std_D_minus_B=dict(zip(keys,diff.std(0,ddof=1).tolist())))
    write(out/'decision.json',decision)

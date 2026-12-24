"""Discover local modes and merge them without access to target labels."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from .discovery import cluster
from .templates import describe

MIN_SUPPORT = 12


def spherical(x, weights, k, seed):
    start = KMeans(n_clusters=k, random_state=seed, n_init=10)
    centers = normalize(start.fit(x, sample_weight=weights).cluster_centers_)
    for _ in range(50):
        labels = (x @ centers.T).argmax(1)
        if len(np.unique(labels)) != k:
            return None
        means = np.zeros_like(centers)
        np.add.at(means, labels, x * weights[:, None])
        updated = normalize(means)
        if np.allclose(updated, centers):
            return updated
        centers = updated
    return centers


def partition(x, sizes, seed):
    """Select K from microcluster silhouettes and resampling consistency."""
    weights = np.sqrt(sizes)
    best = np.zeros(len(x), dtype=int)
    scores = {}
    best_score = 0.
    rng = np.random.default_rng(seed)
    subsets = [rng.choice(len(x), max(1, int(.85*len(x))), replace=False) for _ in range(4)]
    for k in range(2, min(8, len(x)//2, int(sizes.sum()//MIN_SUPPORT))+1):
        centers = spherical(x, weights, k, seed)
        if centers is None:
            continue
        labels = (x @ centers.T).argmax(1)
        if (np.bincount(labels, minlength=k).min() < 2 or
                np.bincount(labels, weights=sizes).min() < MIN_SUPPORT):
            continue
        silhouette = silhouette_score(x, labels, metric='cosine')
        agreement = []
        for step, idx in enumerate(subsets):
            other = spherical(x[idx], weights[idx], k, seed+step+1)
            agreement.append(0. if other is None else
                             adjusted_rand_score(labels, (x @ other.T).argmax(1)))
        stability = float(np.mean(agreement))
        score = float(silhouette * max(0., stability))
        scores[k] = dict(silhouette=float(silhouette), stability=stability, score=score)
        if silhouette >= .12 and stability >= .5 and score > best_score:
            best, best_score = labels, score
    return best, scores


def merge(numeric, semantic, tokens, vocab, encode_text, seed, model, cache):
    joint = normalize(np.column_stack([normalize(numeric), normalize(semantic)]))
    micro, _, failure = cluster(joint, seed)
    if failure:
        # A failed AP run must not turn every candidate into a new proxy.
        count = min(int(np.sqrt(len(joint))), len(np.unique(joint, axis=0)))
        raw = KMeans(n_clusters=count, n_init=10, random_state=seed).fit_predict(joint)
        micro = np.unique(raw, return_inverse=True)[1]
    descriptions = describe(tokens, micro, vocab, model, cache)
    codes = {token: i for i, token in enumerate(vocab)}
    phrases = np.zeros((len(descriptions), tokens.shape[1]), dtype=np.int64)
    for row, item in zip(phrases, descriptions):
        row[:len(item['terms'])] = [codes[word] for word in item['terms']]
    sizes = np.bincount(micro)
    means = np.zeros((len(sizes), joint.shape[1]), dtype=np.float32)
    np.add.at(means, micro, joint)
    # Cosine similarity of the concatenation: 65% flow centroid, 35% description.
    graph = normalize(np.column_stack([np.sqrt(.65)*normalize(means),
                                       np.sqrt(.35)*normalize(encode_text(phrases))]))
    groups, scores = partition(graph, sizes, seed)
    for item, label in zip(descriptions, groups):
        item['group'] = int(label)
    labels = groups[micro]
    centers = normalize(np.stack([joint[labels == i].mean(0) for i in np.unique(labels)]))
    sim = joint @ centers.T
    own = sim[np.arange(len(joint)), labels]
    if len(centers) > 1:
        sim[np.arange(len(joint)), labels] = -np.inf
        confidence = np.clip((own - sim.max(1)) * 4, 0, 1)
    else:
        confidence = np.clip(own, 0, 1)
    return labels, confidence, micro, dict(microclusters=descriptions, selection=scores,
                                           ap_failure=failure, k=len(centers))

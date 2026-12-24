"""TabPFN + controlled text contrastive alignment and semantic discovery."""
from copy import deepcopy

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

from .data import OLD, write
from .microclusters import MIN_SUPPORT, merge
from .replay import Replay


class SemanticMetric(nn.Module):
    def __init__(self, width, vocabulary):
        super().__init__()
        self.width = width
        self.numeric = nn.Sequential(nn.Linear(width, 192), nn.ReLU(), nn.Linear(192, 64))
        self.words = nn.Embedding(vocabulary, 64, padding_idx=0)
        self.language = nn.Sequential(nn.Linear(64, 96), nn.GELU(), nn.Linear(96, 64))
        self.proxies = nn.Parameter(F.normalize(torch.randn(OLD, 128), dim=1))

    def text(self, tokens):
        pooled = self.words(tokens).sum(1) / tokens.ne(0).sum(1, keepdim=True).clamp_min(1)
        return F.normalize(self.language(pooled), dim=1)

    def forward(self, x):
        numeric = F.normalize(self.numeric(x[:, :self.width]), dim=1)
        semantic = self.text(x[:, self.width:].long())
        return F.normalize(torch.cat([numeric, semantic], dim=1), dim=1)

    def logits(self, z):
        return 12 * F.linear(z, F.normalize(self.proxies, dim=1))


def alignment(z, tokens):
    # Identical templates share positives even when different rows have the same bins.
    a, b = z.chunk(2, dim=1)
    logits = 20 * (a @ b.T)
    same = (tokens[:, None] == tokens[None, :]).all(2)
    target = F.normalize(same.float(), p=1, dim=1)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def warmup(net, x, y, stream):
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    losses = []
    for _ in range(20):
        total = 0.
        for idx in torch.randperm(len(y), device=x.device).split(128):
            sample = torch.randint(len(stream), (len(idx),), device=x.device)
            batch = torch.cat([x[idx], stream[sample]])
            z = net(batch)
            loss = (F.cross_entropy(net.logits(z[:len(idx)]), y[idx])
                    + .4 * alignment(z, batch[:, net.width:]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(y))
    return losses


@torch.no_grad()
def screen(net, x):
    # Preserve information outside the old-class projection for novelty detection.
    def view(batch):
        h = F.normalize(batch[:, :net.width], dim=1)
        return F.normalize(torch.cat([h, net(batch)], dim=1), dim=1).cpu().numpy()

    neighbors = NearestNeighbors(n_neighbors=5, algorithm='brute').fit(view(x['P']))

    def scores(batch):
        distance = neighbors.kneighbors(view(batch))[0].mean(1)
        probs = net.logits(net(batch)).softmax(1)
        return distance, 1 - probs.amax(1).cpu().numpy()

    reference = scores(x['V'])
    observed = scores(x['D1'])

    def ranks(values, ref):
        return np.searchsorted(np.sort(ref), values, side='left') / len(ref)

    def novelty(values):
        return .65*ranks(values[0], reference[0]) + .35*ranks(values[1], reference[1])

    low, high = np.quantile(novelty(reference), [.55, .90])
    score = novelty(observed)
    return score, float(low), float(high)


def incremental(base, stream, pseudo, confidence, pool, y, validation, use_replay):
    net = deepcopy(base).requires_grad_(True)
    novel = torch.unique(pseudo[pseudo >= OLD])
    with torch.no_grad():
        z = base(stream)
        centers = torch.stack([z[pseudo == label].mean(0) for label in novel])
        net.proxies = nn.Parameter(torch.cat([base.proxies, F.normalize(centers, dim=1)]))
        memory = Replay(pool, y, F.normalize(base(pool)[:, 64:], dim=1), stream,
                        base.words.num_embeddings, pool.shape[1]-base.width) if use_replay else None
        teacher = base.logits(base(validation)).argmax(1)
    opt = torch.optim.AdamW(net.parameters(), lr=.0005)
    keep = torch.where(pseudo >= 0)[0]
    history = []
    for _ in range(10):
        total = 0.
        for idx in keep[torch.randperm(len(keep), device=keep.device)].split(96):
            xb, targets, weight = stream[idx], pseudo[idx], confidence[idx]
            if memory is not None:
                replay, labels = memory.sample(F.normalize(z[idx, 64:], dim=1))
                xb = torch.cat([xb, replay])
                targets = torch.cat([targets, labels])
                weight = torch.cat([weight, torch.ones_like(labels, dtype=weight.dtype)])
            features = net(xb)
            logits = net.logits(features)
            ce = F.cross_entropy(logits, targets, reduction='none')
            loss = (ce * weight).sum()/weight.sum()
            old = targets < OLD
            if old.any():
                prior = base(xb[old])
                loss = loss + (1 - F.cosine_similarity(features[old], prior)).mean()
                loss = loss + F.kl_div(logits[old, :OLD].log_softmax(1),
                                       base.logits(prior).softmax(1), reduction='batchmean')
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        with torch.no_grad():
            pred = net.logits(net(validation)).argmax(1)
            history.append(dict(loss=total/len(keep), retention=float((pred==teacher).float().mean())))
    info = dict(epochs=history, buffer_size=0 if memory is None else len(memory.y),
                kl=None if memory is None else memory.kl)
    return net.eval(), info, memory


def fit_semantic(features, labels, templates, seed, device, out, model=None, replay=True,
                 descriptor_cache=None):
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    x = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in features.items()}
    y = torch.as_tensor(labels['P'], dtype=torch.long, device=device)
    if y.min() < 0 or y.max() >= OLD:
        raise ValueError('Expected old classes only')
    vocab = templates.vocab
    slots = len(templates.categories) + len(templates.edges)
    base = SemanticMetric(x['P'].shape[1]-slots, len(vocab)).to(device)
    stream = x['D1']
    losses = warmup(base, x['P'], y, stream)
    base.eval().requires_grad_(False)
    z = base(stream)
    score, low, high = screen(base, x)
    candidates = score > high
    old = score < low
    pseudo = np.full(len(stream), -1, dtype=np.int64)
    confidence = np.zeros(len(stream), dtype=np.float32)
    probs = base.logits(z).softmax(1).cpu().numpy()
    pseudo[old] = probs[old].argmax(1)
    confidence[old] = probs[old].max(1)
    micro = np.full(len(stream), -1, dtype=np.int64)
    info = dict(k=0, microclusters=[], selection={})
    tokens = features['D1'][:, -slots:].astype(np.int64)

    def encode_text(phrases):
        return base.text(torch.as_tensor(phrases, device=device)).cpu().numpy()

    if candidates.sum() >= MIN_SUPPORT:
        numeric = normalize(features['D1'][candidates, :base.width])
        joint = z.cpu().numpy()[candidates]
        groups, margin, micro[candidates], info = merge(
            np.column_stack([numeric, normalize(joint[:, :64])]), joint[:, 64:],
            tokens[candidates], vocab, encode_text, seed, model, descriptor_cache or out/'descriptors')
        accepted = np.flatnonzero(candidates)
        aliases = {}
        for group in np.unique(groups):
            rows = (groups == group) & (margin >= .10)
            if rows.sum() >= MIN_SUPPORT:
                aliases[int(group)] = OLD + len(aliases)
                pseudo[accepted[rows]] = aliases[int(group)]
                confidence[accepted[rows]] = margin[rows]
        info['group_to_proxy'] = aliases
    info['model'] = model['model'] if isinstance(model, dict) else model
    write(out/'microclusters.json', info)
    write(out/'templates.json', dict(vocab=vocab, categories=templates.categories,
                                     edges=templates.edges, examples=[
                                         ' '.join(vocab[j] for j in row) for row in tokens[:3]]))
    count = len(np.unique(pseudo[pseudo >= OLD]))
    log = dict(initial_loss=losses, thresholds=[low, high], candidates=int(candidates.sum()),
               microclusters=len(info['microclusters']), estimated_k=info['k'], clusters=count,
               selected_novel=int((pseudo >= OLD).sum()), deferred=int((pseudo < 0).sum()),
               model=info['model'], replay=replay)
    updated = base
    memory = None
    if count:
        updated, log['update'], memory = incremental(
            base, stream, torch.as_tensor(pseudo, device=device),
            torch.as_tensor(confidence, device=device), x['P'], y, x['V'], replay)
    else:
        log['skipped'] = 'Insufficient reliable novel support'
    state = dict(initial=base.state_dict(), updated=updated.state_dict(), seed=seed,
                 width=base.width, thresholds=[low, high], vocabulary=len(vocab))
    if memory is not None:
        state['replay'] = dict(features=memory.x, labels=memory.y, indices=memory.indices)
    torch.save(state, out/'model.pt')
    np.savez(out/'discovery.npz', z=z.cpu().numpy(), score=score, old=old, pseudo=pseudo,
             micro=micro, confidence=confidence, candidates=candidates)
    return base, updated, z.cpu().numpy(), pseudo, {'candidate': candidates, 'accepted': pseudo>=OLD}, log

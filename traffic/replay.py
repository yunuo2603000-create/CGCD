"""Feature-level semantic-guided replay, adapted from CLEAR equations 8-12."""
import torch
from torch.nn import functional as F


class Replay:
    def __init__(self, features, labels, semantics, current, vocab_size, slots, capacity=1000):
        # A uniform initial reservoir of actual old exemplars, with no class quotas.
        index = torch.randperm(len(labels), device=labels.device)[:capacity]
        self.indices = index
        self.x = features[index]
        self.y = labels[index]
        self.semantic = semantics[index]
        frequencies = self.y.bincount().float() / len(self.y)
        rarity = 1 - frequencies[self.y]

        def distribution(batch):
            counts = batch[:, -slots:].long().flatten().bincount(minlength=vocab_size)
            return F.normalize(counts.float()+1, p=1, dim=0)

        old, recent = distribution(features), distribution(current)
        # KL contribution per token, assigned back to the exemplars that contain it.
        contribution = recent * (recent / old).log()
        drift = contribution.abs()[self.x[:, -slots:].long()].sum(1)
        self.kl = float(contribution.sum())
        self.priority = rarity + min(1., self.kl) * drift / drift.max().clamp_min(1e-8)

    def sample(self, query):
        # 60% incoming, 40% replay. Draw one relevant exemplar for each sampled query.
        count = max(1, round(len(query)*2/3))
        query = query[torch.randperm(len(query), device=query.device)[:count]]
        scores = 5 * (query @ self.semantic.T) + self.priority
        chosen = torch.multinomial(scores.softmax(1), num_samples=1).flatten()
        return self.x[chosen], self.y[chosen]

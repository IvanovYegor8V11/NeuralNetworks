"""A small, dense t-SNE implementation for the landmark visualization task."""

import torch
from torch import nn


class TSNE(nn.Module):
    """Learn a low-dimensional embedding by minimizing KL(P || Q).

    ``pij`` is the symmetric joint-probability matrix computed from the
    high-dimensional features. Keeping the full matrix makes the objective
    straightforward and works well for the few hundred clips/frames used here.
    """

    def __init__(self, n_points, n_dim=2, seed=1234):
        super().__init__()
        if n_points < 2:
            raise ValueError("t-SNE needs at least two samples")
        self.n_points = n_points
        self.n_dim = n_dim
        self.logits = nn.Embedding(n_points, n_dim)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            self.logits.weight.normal_(mean=0.0, std=1e-4, generator=generator)

    def forward(self, pij, exaggeration=1.0):
        y = self.logits.weight
        distances2 = torch.cdist(y, y, p=2).square()

        # Exaggerate attraction only. The log normalizer supplies repulsion.
        weights = (1 + distances2).reciprocal()
        normalizer = weights.sum() - weights.diagonal().sum()
        attraction = (pij * distances2.log1p()).sum()
        return torch.special.xlogy(pij, pij).sum() + exaggeration * attraction + normalizer.log()

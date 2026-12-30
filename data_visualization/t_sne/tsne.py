import torch
from torch import nn


class TSNE(nn.Module):
    """Exact 2D t-SNE. Each row is a trainable point, not a class score."""

    def __init__(self, n_points, n_dim=2, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.coordinates = nn.Parameter(torch.randn(n_points, n_dim, generator=generator) * 1e-4)

    def similarities(self):
        y = self.coordinates
        norms = y.square().sum(dim=1, keepdim=True)
        distances = torch.addmm(norms + norms.T, y, y.T, alpha=-2)
        distances.fill_diagonal_(float("inf"))
        weights = (1 + distances.clamp_min(0)).reciprocal()
        return weights / weights.sum()

    def forward(self, p):
        q = self.similarities()
        # P and Q have a zero diagonal. Its KL contribution is zero.
        return torch.nn.functional.kl_div(q.clamp_min(1e-30).log(), p, reduction="sum")

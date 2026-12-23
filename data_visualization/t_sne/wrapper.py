"""Optimization loop for the PyTorch t-SNE model."""

import numpy as np
import torch


class Wrapper:
    def __init__(
        self,
        model,
        cuda=None,
        epochs=1000,
        learning_rate=200.0,
        early_exaggeration=12.0,
        early_exaggeration_epochs=100,
    ):
        # ``cuda`` is kept for compatibility with the original lab scaffold.
        if cuda is None:
            cuda = torch.cuda.is_available()
        device_name = "cuda" if cuda and torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.early_exaggeration = early_exaggeration
        self.early_exaggeration_epochs = early_exaggeration_epochs
        self.model = model.to(self.device)
        self.history = []

    def fit(self, pij):
        """Return training objectives, ending with KL for the saved embedding."""
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if isinstance(pij, np.ndarray):
            pij = torch.from_numpy(pij)
        pij = pij.to(device=self.device, dtype=torch.float32)
        if pij.ndim != 2 or pij.shape != (self.model.n_points, self.model.n_points):
            raise ValueError("pij must be an N x N joint-probability matrix")

        optimizer = torch.optim.SGD(
            [self.model.logits.weight], lr=self.learning_rate, momentum=0.8
        )
        self.model.train()
        self.history = []
        for epoch in range(self.epochs):
            exaggeration = (
                self.early_exaggeration
                if epoch < self.early_exaggeration_epochs
                else 1.0
            )
            optimizer.zero_grad(set_to_none=True)
            loss = self.model(pij, exaggeration=exaggeration)
            loss.backward()
            optimizer.step()
            self.history.append(float(loss.detach().cpu()))

        with torch.no_grad():
            self.history[-1] = self.model(pij).item()
        return self.history

    def get_embedding(self):
        return self.model.logits.weight.detach().cpu().numpy()

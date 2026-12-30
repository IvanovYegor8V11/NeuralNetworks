import torch


class Wrapper:
    def __init__(self, model, epochs=500, learning_rate=200):
        self.model = model
        self.epochs = epochs
        self.optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.8)

    def fit(self, probabilities):
        y = self.model.coordinates
        p = torch.as_tensor(probabilities, device=y.device, dtype=y.dtype)
        history = []
        # The denominator of Q includes every ordered pair, so use full batches.
        for epoch in range(self.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.model(p)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                y.sub_(y.mean(dim=0))
            history.append(loss.item())
        with torch.no_grad():
            history.append(self.model(p).item())
        if not torch.isfinite(y).all() or not torch.isfinite(loss):
            raise FloatingPointError("Non-finite t-SNE optimization result")
        return y.detach().cpu().numpy().copy(), history

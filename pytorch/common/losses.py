import torch.nn as nn


def ccc_loss(pred, target):
    """Mean of 1 - CCC over output columns (arXiv:1704.08619, eqs. 3, 5)."""
    if pred.ndim != 2 or pred.shape != target.shape or not len(pred):
        raise ValueError("CCC expects matching nonempty [batch, outputs] tensors")
    # Accumulate population moments in at least float32 under autocast.
    if pred.element_size() < 4:
        pred = pred.float()
    target = target.to(pred)
    x = pred - pred.mean(0)
    y = target - target.mean(0)
    covariance = (x*y).mean(0)
    denom = x.square().mean(0) + y.square().mean(0) + (pred-target).mean(0).square()
    return 1 - (2*covariance / denom.clamp_min(1e-12)).mean()


class TotalLoss(nn.Module):
    def __init__(self, loss_param, num_samples_per_classes, cuda_id):
        super().__init__()
        self.loss_param = loss_param
        self.loss_types = list(loss_param.keys())

    def forward(
        self, logits, targets, emb=None, emb_norm=None, step=None, summary_writer=None
    ):
        total_loss = 0

        if "MSE" in self.loss_types:
            total_loss += self.loss_param["MSE"]["w"] * nn.MSELoss()(logits, targets)

        if "CCC" in self.loss_types:
            total_loss += self.loss_param["CCC"]["w"] * ccc_loss(logits, targets)

        return total_loss

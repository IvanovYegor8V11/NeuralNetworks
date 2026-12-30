"""Nine paired speech experiments on the official OMG train/valid split."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pytorch.AEmotionNet.models.stp_net import STPNet
from pytorch.common.losses import ccc_loss
from pytorch.VEmotionNet.classification import classification_metrics
from pytorch.VEmotionNet.experiments import metrics, save_csv

ROOT = Path("results/lab6")
WEIGHTS = Path("results/resnet18-f37072fd.pth")
SEED = 1234
BATCH = 32


def settings(run):
    arch = (run - 1) // 2 if run <= 6 else run - 7
    return dict(run=run, arch="ResNet18" if arch else "STPNet",
                pretrained=arch == 2, pooling="mean_var" if run <= 6 else "mean",
                objective="MSE" if run in (1, 3, 5) else "CCC",
                lr=.0001 if arch == 2 else .001, seed=SEED, batch=BATCH)


def network(cfg, initialize=True):
    return STPNet(resnet=cfg["arch"] == "ResNet18", variance=cfg["pooling"] == "mean_var",
                  weights=WEIGHTS if initialize and cfg["pretrained"] else None)


class Speech:
    def __init__(self, split, norm=None):
        with np.load(ROOT / f"{split}.npz") as data:
            self.names = data["names"]
            self.y = data["target"]
            self.lengths = data["lengths"]
            mel = torch.from_numpy(data["mel"]).cuda()
        if norm is None:
            std, mean = torch.std_mean(mel)
            norm = (mean.item(), std.item())
        self.norm = norm
        self.mel = mel.sub_(norm[0]).div_(norm[1])
        self.target = torch.from_numpy(self.y).cuda()
        self.sizes = torch.from_numpy(self.lengths).cuda()
        self.starts = self.sizes.cumsum(0) - self.sizes

    def batches(self, rng=None):
        # Shuffle within length buckets, then shuffle batches. Never crop a clip.
        ids = np.argsort(self.lengths)
        if rng is not None:
            for i in range(0, len(ids), 128):
                rng.shuffle(ids[i:i+128])
        groups = list(np.array_split(ids, int(np.ceil(len(ids) / BATCH))))
        if rng is not None:
            rng.shuffle(groups)
        for group in groups:
            width = (int(self.lengths[group].max()) + 63) // 64 * 64
            idx = torch.from_numpy(group.copy()).cuda()
            lengths = self.sizes[idx]
            t = torch.arange(width, device="cuda")
            offsets = self.starts[idx, None] + t.masked_fill(t >= lengths[:, None], 0)
            x = self.mel[offsets].transpose(1, 2)
            yield idx, x, lengths


@torch.no_grad()
def predict(net, valid):
    net.eval()
    out = torch.empty_like(valid.target)
    for ids, x, lengths in valid.batches():
        out[ids] = net(x, lengths)
    return out.cpu().numpy()


def evaluate(y, p):
    return {**metrics(y, p), **classification_metrics(y, p, "valid")}


def train(cfg, trainset, valid, *, output=ROOT, early_stop=True, epochs=10):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = network(cfg).to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    criterion = ccc_loss if cfg["objective"] == "CCC" else nn.MSELoss()
    prefix = output / f"run{cfg['run']}"
    history = []
    best = -np.inf
    print(cfg, flush=True)
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        total = torch.zeros((), device="cuda")
        for idx, x, lengths in trainset.batches(rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x, lengths)
                loss = criterion(p.float(), trainset.target[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        pred = predict(model, valid)
        scores = evaluate(valid.y, pred)
        score = scores["mean_ccc"]
        train_loss = total.item() / len(trainset.y)
        if not np.isfinite(train_loss):
            raise ValueError("Nonfinite loss")
        history.append(dict(epoch=epoch, train_loss=train_loss,
                            valid_loss=scores["loss"] if cfg["objective"] == "MSE" else 1-score,
                            **scores))
        save_csv(prefix.with_suffix(".csv"), history)
        print(f"{epoch}: train={train_loss:.4f} CCC={score:.4f} {time.monotonic()-start:.1f}s", flush=True)
        if score > best:
            best, last = score, epoch
            meta = dict(**cfg, epoch=epoch, norm=trainset.norm)
            torch.save(dict(**meta, model=model.state_dict()), prefix.with_suffix(".pth"))
            np.savez(prefix.with_suffix(".npz"), names=valid.names, lengths=valid.lengths,
                     target=valid.y, pred=pred, **meta)
        elif early_stop and epoch - last >= 3:
            break
    prefix.with_suffix(".done").write_text(str(last))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    group = parser.add_mutually_exclusive_group()
    for epochs in (10, 20):
        group.add_argument(f"--stp{epochs}", dest="stp_epochs", action="store_const", const=epochs,
                           help=f"Train only STPNet for {epochs} full epochs in results/lab6/stp{epochs}")
    args = parser.parse_args()
    output = ROOT / f"stp{args.stp_epochs}" if args.stp_epochs else ROOT
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    trainset = Speech("train")
    valid = Speech("valid", trainset.norm)
    if set(trainset.names) & set(valid.names):
        raise ValueError("Overlapping train/valid clips")
    rows = []
    runs = (1, 2, 7) if args.stp_epochs else range(1, 10)
    for run in runs:
        cfg = settings(run)
        done = output / f"run{run}.done"
        if not (args.resume and done.exists()):
            done.unlink(missing_ok=True)
            train(cfg, trainset, valid, output=output, early_stop=not args.stp_epochs,
                  epochs=args.stp_epochs or 10)
        with np.load(output / f"run{run}.npz") as data:
            rows.append(dict(**cfg, epoch=int(data["epoch"]), **evaluate(valid.y, data["pred"])))
        save_csv(output / "metrics.csv", rows)


if __name__ == "__main__":
    main()

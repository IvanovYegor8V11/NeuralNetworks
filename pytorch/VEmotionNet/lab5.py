"""Train the nine OMG video regressors. Run from the repository root."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml
from torchvision.models.video import r3d_18

from pytorch.common.losses import ccc_loss
from pytorch.VEmotionNet.frames import load
from pytorch.VEmotionNet.experiments import metrics, save_csv
from pytorch.VEmotionNet.classification import classification_metrics

ROOT = Path("results/lab5/video")
WEIGHTS = ROOT.parent / "r3d_18-b3b3357e.pth"
PLAN = [(16, s) for s in (1, 2, 4, 8)] + [(n, 2) for n in (4, 8, 32)]
SIZE, SEED = 80, 42


def network(run):
    if run >= 8:
        net = r3d_18(weights=None)
        if run == 9:
            if (
                not hashlib.sha256(WEIGHTS.read_bytes())
                .hexdigest()
                .startswith("b3b3357e")
            ):
                raise ValueError("Invalid Kinetics-400 weights")
            net.load_state_dict(
                torch.load(WEIGHTS, map_location="cpu", weights_only=True)
            )
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    blocks = []
    channels = 3
    for width in (32, 64, 128, 256):
        stride = (1, 2, 2) if channels == 3 else 1
        blocks.extend(
            [
                nn.Conv3d(channels, width, 3, stride, 1, bias=False),
                nn.BatchNorm3d(width),
                nn.ReLU(inplace=True),
            ]
        )
        if width < 256:
            blocks.append(nn.MaxPool3d((1, 2, 2) if width == 32 else 2))
        channels = width
    return nn.Sequential(
        *blocks, nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 2)
    )


def windows(lengths, depth, step, position):
    """Start at a relative position, compress short clips without wraparound."""
    span = np.minimum(lengths - 1, (depth - 1) * step)
    start = np.floor((lengths - span) * position).astype(int)
    offsets = np.rint(span[:, None] * np.linspace(0, 1, depth)).astype(int)
    return (lengths.cumsum() - lengths + start)[:, None] + offsets


def dataset(cfg, split):
    images, va, ids, names = load(cfg, split)
    lengths = np.bincount(ids)
    numbers = np.array([int(Path(p).stem) for p in names])
    order = np.lexsort((numbers, ids))
    starts = lengths.cumsum() - lengths
    truth = va[starts]
    if not np.allclose(truth[ids], va):
        raise ValueError("Expected constant OMG labels within each clip")
    return (
        torch.from_numpy(images),
        torch.from_numpy(truth).cuda(),
        lengths,
        order,
        names[starts],
    )


def train(run, depth, step, data, *, early_stop=True, epochs=10, custom=False):
    print("run", run, "depth", depth, "step", step, flush=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    # In the step sweep, run is only an experiment ID, including run 8.
    model_id = 1 if custom else run
    net = network(model_id).to("cuda", memory_format=torch.channels_last_3d)
    lr = 0.0001 if model_id == 9 else 0.001
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True)
    batch = 16 if model_id >= 8 else 32
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device="cuda")
    std = torch.tensor([0.22803, 0.22145, 0.216989], device="cuda")
    history = []
    best, last = -np.inf, 0
    prefix = ROOT / f"run{run}"
    for epoch in range(1, epochs + 1):
        for split in ("train", "valid"):
            training = split == "train"
            net.train(training)
            images, target, lengths, order, names = data[split]
            pos = rng.random(len(lengths)) if training else 0.5
            idx = order[windows(lengths, depth, step, pos)]
            ids = rng.permutation(len(idx)) if training else np.arange(len(idx))
            preds = []
            total = torch.zeros((), device="cuda")
            with torch.set_grad_enabled(training):
                for i in range(0, len(ids), batch):
                    group = ids[i : i + batch]
                    x = images[idx[group]].cuda(non_blocking=True)
                    x = ((x.float() / 255 - mean) / std).permute(0, 4, 1, 2, 3)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = net(x).float()
                    if training:
                        loss = ccc_loss(pred, target[group])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        total += loss.detach() * len(group)
                    else:
                        preds.append(pred)
            if training:
                cost = total.item() / len(ids)
        y, p = target.cpu().numpy(), torch.cat(preds).cpu().numpy()
        scores = metrics(y, p)
        score = scores["mean_ccc"]
        print(run, epoch, "train %.5f valid CCC %.5f" % (cost, score), flush=True)
        history.append(
            dict(epoch=epoch, train_ccc_loss=cost, valid_ccc_loss=1 - score, **scores)
        )
        save_csv(prefix.with_suffix(".csv"), history)
        if score > best:
            best, last = score, epoch
            meta = dict(
                run=run,
                depth=depth,
                step=step,
                epoch=epoch,
                lr=lr,
                batch=batch,
                size=SIZE,
                seed=SEED,
                arch="3D-CNN" if model_id < 8 else "R3D-18",
                pretrained=model_id == 9,
            )
            torch.save(dict(model=net.state_dict(), **meta), prefix.with_suffix(".pth"))
            np.savez(
                prefix.with_suffix(".npz"),
                target=y,
                pred=p,
                names=names,
                lengths=lengths,
                indices=idx,
                **meta,
            )
        elif early_stop and epoch - last >= 3:
            break


def summarize(runs):
    rows = []
    for run in runs:
        with np.load(ROOT / f"run{run}.npz") as d:
            meta = {
                k: d[k].item()
                for k in (
                    "run",
                    "depth",
                    "step",
                    "epoch",
                    "lr",
                    "batch",
                    "size",
                    "seed",
                    "arch",
                    "pretrained",
                )
            }
            for subset, mask in (
                ("all", d["lengths"] > 0),
                ("long", d["lengths"] >= 121),
            ):
                y, p = d["target"][mask], d["pred"][mask]
                rows.append(
                    dict(
                        **meta,
                        subset=subset,
                        n=len(y),
                        **metrics(y, p),
                        **classification_metrics(y, p, "valid"),
                    )
                )
    save_csv(ROOT / "metrics.csv", rows)
    return rows


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed10", action="store_true",
                        help="Train the seven custom CNNs for 10 full epochs in video10")
    parser.add_argument("--resume", action="store_true", help="Skip completed runs")
    args = parser.parse_args()
    if args.fixed10:
        ROOT = ROOT.with_name("video10")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(
        Path(__file__).with_name("config.yml").read_text(encoding="utf-8")
    )
    cfg["lab4"].update(output=str(ROOT.parent), epochs=None)
    cfg["preproc"]["data_frame"]["width"] = SIZE
    torch.set_num_threads(6)
    data = {s: dataset(cfg, s) for s in ("train", "valid")}
    for run in range(1, len(PLAN) + 1 if args.fixed10 else 10):
        marker = ROOT / f"run{run}.done"
        if not (args.resume and marker.exists()):
            marker.unlink(missing_ok=True)
            if run <= 7:
                depth, step = PLAN[run - 1]
            else:
                winner = max(
                    (r for r in rows if r["run"] <= 4 and r["subset"] == "all"),
                    key=lambda r: r["mean_ccc"],
                )
                depth, step = 16, winner["step"]
            train(run, depth, step, data, early_stop=not args.fixed10)
            marker.touch()
        rows = summarize(range(1, run + 1))


if __name__ == "__main__":
    main()

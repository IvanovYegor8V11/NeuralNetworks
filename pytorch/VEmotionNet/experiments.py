"""Lab 4. Train all six regressors on identical clip-balanced epoch samples."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.losses import TotalLoss
from pytorch.VEmotionNet.classification import classification_metrics, omg_coordinates
from pytorch.VEmotionNet.frames import load
from pytorch.VEmotionNet.models.pretrained_net import CNNNet


def metrics(y, pred):
    y, pred = y.astype(float), pred.astype(float)
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    diff = pred-y
    cov = ((y-y.mean(0))*(pred-pred.mean(0))).mean(0)
    mse = (diff**2).mean(0)
    # Zero for undefined correlations (e.g. constant baseline).
    rho = cov / np.maximum(y.std(0)*pred.std(0), 1e-12)
    ccc = 2*cov / np.maximum(y.var(0)+pred.var(0)+diff.mean(0)**2, 1e-12)
    values = dict(mse=mse, rmse=np.sqrt(mse), mae=np.abs(diff).mean(0),
                  pearson=rho, ccc=ccc, acc01=(np.abs(diff)<.1).mean(0))
    return dict(mean_ccc=ccc.mean(), loss=mse.mean(),
                **{f"{k}_{axis}": val[i] for k,val in values.items()
                   for i,axis in enumerate(("v","a"))})


def evaluation_metrics(target, pred, split):
    # Keep NPZ labels in their source coordinates for reproducible re-evaluation.
    return {**metrics(omg_coordinates(target, split), pred),
            **classification_metrics(target, pred, split)}


def averages(x, clips):
    return np.column_stack([np.bincount(clips, weights=v)/np.bincount(clips)
                            for v in x.T])


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def processor(size, aug):
    return TorchImageProcessor((size,size), color="RGB", crop_size=size,
        pad=8 if aug else 0, use_random_crop=aug, use_mirroring=aug,
        use_random_gray=aug, use_cutout=aug,
        mean=[255*m for m in (.485,.456,.406)], scale=[1/(255*s) for s in (.229,.224,.225)])


@torch.no_grad()
def predict(net, images, prep, batch, device):
    net.eval()
    out = []
    for x in images.split(batch):
        x = prep.batch(x.to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
            out.append(net(x).float())
    return torch.cat(out).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab4", action="store_true")
    parser.add_argument("--config", default=Path(__file__).with_name("config.yml"))
    parser.add_argument("--runs", nargs="+", type=int, choices=range(1,7), default=range(1,7))
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--fixed20", action="store_true",
                        help="Run 20 complete OMG holdout epochs in a separate directory")
    parser.add_argument("--omg-holdout", action="store_true",
                        help="Reserve whole OMG source groups for a separate Lab 4 test")
    parser.add_argument("--loss", type=str.upper, choices=("MSE", "CCC"), default="MSE")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    p = cfg["lab4"]
    if args.fixed20:
        if not args.omg_holdout:
            parser.error("--fixed20 requires --omg-holdout")
        p.update(epochs=20, patience=None)
    root = Path(p["output"])
    if args.omg_holdout:
        from pytorch.VEmotionNet.omg_holdout import prepare
        root = root / ("omg_holdout20" if args.fixed20 else "omg_holdout")
        cfg = prepare(cfg, root)
    if args.loss == "CCC":
        root = root / "ccc"
    cfg["losses"] = {args.loss: {"w": 1.0}}
    criterion = TotalLoss(cfg["losses"], None, None)
    root.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    print(torch.__version__, torch.cuda.get_device_name() if device.type=="cuda" else device)
    size = cfg["preproc"]["data_frame"]["width"]
    epochs, batch = p["epochs"], p["batch"]
    data = {}
    for split in ("train", "valid", "test"):
        images, y, clips, names = load(cfg, split)
        data[split] = torch.from_numpy(images), y, clips, names
    x, y, groups, _ = data["train"]
    target = torch.from_numpy(y).to(device)
    valid, truth, _, _ = data["valid"]
    if device.type == "cuda" and torch.cuda.mem_get_info()[0] > 5 * 1024**3:
        valid = valid.to(device)
    clean = processor(size, False)
    rows = []

    def report(run, split, pred):
        _, actual, clips, names = data[split]
        np.savez(root/f"{run}_{split}.npz", pred=pred, target=actual, clips=clips, names=names)
        for level in ("frame", "clip"):
            a,b = (actual,pred) if level=="frame" else (averages(actual,clips), averages(pred,clips))
            scale = "omg_test" if args.omg_holdout and split == "test" else split
            rows.append(dict(run=run, split=split, level=level, **evaluation_metrics(a,b,scale)))
        print(run, split, "frame CCC", round(rows[-2]["mean_ccc"],5))

    for split in ("valid","test"):
        report(0, split, np.broadcast_to(y.mean(0), data[split][1].shape))
    for run in args.runs:
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])
        arch = "simple" if run <= 2 else "resnet18"
        pretrained = run >= 5
        aug = run%2 == 0
        prep = processor(size, aug)
        net = CNNNet(architecture=arch, pretrain_weight=p["weights"] if pretrained else None)
        net.to(device, memory_format=torch.channels_last)
        path = root/f"run{run}.pth"
        if not args.evaluate:
            start = time.perf_counter()
            lr = p["fine_tune_lr"] if pretrained else p["lr"]
            optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
            history, best, best_epoch = [], -float("inf"), 0
            # One randomly ordered temporal stratum per clip, without replacement.
            order = rng.random((groups[-1]+1, epochs)).argsort(axis=1)
            order += np.arange(len(order))[:,None]*epochs
            for epoch in range(1,epochs+1):
                idx = torch.from_numpy(rng.permutation(order[:,epoch-1]))
                net.train()
                total = torch.zeros((),device=device)
                for ids in idx.split(batch):
                    images = prep.batch(x[ids].to(device))
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
                        loss = criterion(net(images), target[ids.to(device)])
                    loss.backward()
                    optimizer.step()
                    total += loss.detach()*len(ids)
                val = metrics(truth, predict(net, valid, clean, batch*2, device))
                valid_loss = 1-val["mean_ccc"] if args.loss == "CCC" else val["loss"]
                history.append(dict(epoch=epoch, train_loss=total.item()/len(idx),
                                    valid_loss=valid_loss, **val))
                save_csv(root/f"run{run}.csv", history)
                print(run, epoch, args.loss, "loss %.5f/%.5f CCC %.5f %.1fs" %
                      (history[-1]["train_loss"], valid_loss, val["mean_ccc"], time.perf_counter()-start),flush=True)
                if val["mean_ccc"] > best:
                    best, best_epoch = val["mean_ccc"], epoch
                    torch.save(dict(model=net.state_dict(), epoch=epoch, config=cfg,
                                    architecture=arch, augmented=aug, pretrained=pretrained), path)
                elif p["patience"] is not None and epoch-best_epoch >= p["patience"]:
                    break
            info = dict(seconds=time.perf_counter()-start, best_epoch=best_epoch,
                        epochs=len(history), parameters=sum(t.numel() for t in net.parameters()),
                        arch=arch, augmented=aug, pretrained=pretrained, lr=lr, objective=args.loss)
            (root/f"run{run}.json").write_text(json.dumps(info,indent=2))
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
        for split in ("valid","test"):
            images = valid if split == "valid" else data[split][0]
            report(run, split, predict(net, images, clean, batch*2, device))
        save_csv(root/("metrics.csv" if len(args.runs)==6 or args.omg_holdout else "partial.csv"),rows)


if __name__ == "__main__":
    main()

import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from models.pretrained_net import CNNNet
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.image_processor import TorchImageProcessor

ROOT = Path(__file__).resolve().parents[2]


def load_split(root, split, processor):
    samples = AVDBParser(
        str(root / "crop"), str(root / f"{split}_data_with_landmarks.txt"),
        ungroup=True, normalize=False,
    ).get_data()
    with ThreadPoolExecutor(6) as pool:
        images = list(pool.map(processor.load, (s.img_rel_path for s in samples)))
    labels = torch.tensor([[s.valence, s.arousal] for s in samples]) / 10
    print(split, len(images), flush=True)
    return images, labels


def batch_tensor(images, processor):
    return torch.from_numpy(np.stack([processor.transform(x) for x in images])).permute(0, 3, 1, 2)


def run(config):
    with open(config, encoding="utf-8-sig") as file:
        cfg = yaml.safe_load(file)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    size = cfg["size"]
    options = dict(image_size=dict(width=size, height=size), is_color=False,
                   mean=127.5, scale=1/127.5, crop_size=size)
    augment = TorchImageProcessor(**options, pad=cfg["pad"], use_random_crop=True,
                                 use_mirroring=True)
    plain = TorchImageProcessor(**options, use_center_crop=True)
    root = ROOT / cfg["dataset"]
    images, targets = load_split(root, "train", plain)
    test, truth = load_split(root, "test", plain)
    baseline = (truth - targets.mean(0)).square().mean().item()
    print(f"Train mean baseline, test MSE: {baseline:.6f}")
    test = batch_tensor(test, plain)
    batch = cfg["batch"]
    scores = []
    for seed in cfg["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = CNNNet(channels=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        history = []
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total = 0
            for ids in torch.randperm(len(images)).split(batch):
                inputs = batch_tensor((images[i] for i in ids.tolist()), augment)
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(inputs), targets[ids])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            history.append(total / len(images))
            print(seed, epoch, history[-1], flush=True)
        torch.save(model.state_dict(), out / f"seed{seed}.pth")
        np.savetxt(out / f"loss{seed}.csv", history, header="train_mse", comments="")
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x) for x in test.split(batch)])
        error = pred - truth
        scores.append([error.square().mean().item(), *error.square().mean(0).sqrt().tolist(),
                       *error.abs().mean(0).tolist()])
        print(f"Seed {seed}, test MSE: {scores[-1][0]:.6f}")
        np.savetxt(out / f"pred{seed}.csv", torch.cat([truth, pred], 1).numpy(),
                   delimiter=",", header="valence,arousal,pred_v,pred_a", comments="")
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "mse", "rmse_v", "rmse_a", "mae_v", "mae_a"])
        writer.writerows([seed, *row] for seed, row in zip(cfg["seeds"], scores))
        writer.writerow(["mean", *np.mean(scores, axis=0)])
        writer.writerow(["std", *np.std(scores, axis=0)])

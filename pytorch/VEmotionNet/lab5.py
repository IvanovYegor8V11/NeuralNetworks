import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


class VideoCNN(nn.Sequential):
    def __init__(self):
        layers = []
        channels = 1
        for width in (8, 16, 32):
            layers.extend([
                nn.Conv3d(channels, width, 3, stride=(1, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(width),
                nn.ReLU(),
            ])
            channels = width
        super().__init__(*layers, nn.AdaptiveAvgPool3d((1, 2, 2)), nn.Flatten(),
                         nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(32, 2), nn.Tanh())


def load_split(root, split, size):
    paths, labels, index = [], [], {}
    with (root / f"{split}_data_with_landmarks.txt").open(encoding="utf-8-sig") as file:
        for line in file:
            name, v, a, _ = line.split(maxsplit=3)
            path = Path(name)
            index[path.parent, int(path.stem)] = len(paths)
            paths.append(root / "crop" / path)
            labels.append([float(v), float(a)])

    def read(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(path)
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(6) as pool:
        frames = np.stack(list(pool.map(read, paths)))
    return torch.from_numpy(frames).float() / 127.5 - 1, torch.tensor(labels) / 10, index


def windows(index, depth, steps):
    if depth < 3 or depth % 2 == 0 or min(steps) < 1:
        raise ValueError("Expected odd depth >= 3 and positive steps")
    offsets = range(-(depth // 2), depth // 2 + 1)
    # Keep identical target frames across all requested sampling intervals.
    rows = {step: [] for step in steps}
    for clip, center in index:
        try:
            group = {step: [index[clip, center + i * step] for i in offsets]
                     for step in steps}
        except KeyError:
            continue
        for step in steps:
            rows[step].append(group[step])
    if not rows[steps[0]]:
        raise ValueError("No complete windows")
    return {step: torch.tensor(data) for step, data in rows.items()}


def train(seed, frames, labels, ids, cfg, out):
    torch.manual_seed(seed)
    model = VideoCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    losses = []
    for epoch in range(cfg["epochs"]):
        total = 0
        for batch in torch.randperm(len(ids)).split(cfg["train_batcher"]["batch"]):
            sequence = ids[batch]
            x = frames[sequence].unsqueeze(1)
            flip = torch.rand(len(batch)) < 0.5
            x[flip] = x[flip].flip(-1)
            y = labels[sequence[:, sequence.size(1) // 2]]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(ids))
        print(seed, epoch + 1, losses[-1], flush=True)
    torch.save(model.state_dict(), out / f"seed{seed}.pth")
    np.savetxt(out / f"loss{seed}.csv", losses, header="train_mse", comments="")
    return model.eval()


def run(config):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    frame = cfg["preproc"]["data_frame"]
    depth = frame["depth"]
    step = cfg["sampler"]["step_size_for_samples"]
    steps = cfg["sampler"]["test_steps"]
    root = ROOT / cfg["dataset"]
    frames, labels, index = load_split(root, "train", frame["size"])
    test, targets, test_index = load_split(root, "test", frame["size"])
    ids = windows(index, depth, [step])[step]
    tests = windows(test_index, depth, steps)
    truth = targets[tests[steps[0]][:, depth // 2]]
    baseline = labels[ids[:, depth // 2]].mean(0)
    print("Train/test windows:", len(ids), len(truth), "baseline MSE:",
          (truth - baseline).square().mean().item(), flush=True)
    scores = {s: [] for s in steps}
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "test_step", "mse", "rmse_v", "rmse_a", "mae_v", "mae_a"])
        for seed in cfg["seeds"]:
            model = train(seed, frames, labels, ids, cfg, out)
            for s, sequences in tests.items():
                with torch.no_grad():
                    pred = torch.cat([model(test[b].unsqueeze(1)) for b in
                                      sequences.split(cfg["train_batcher"]["batch"])])
                error = pred - truth
                row = [error.square().mean().item(), *error.square().mean(0).sqrt().tolist(),
                       *error.abs().mean(0).tolist()]
                scores[s].append(row)
                writer.writerow([seed, s, *row])
                np.savetxt(out / f"pred{seed}_step{s}.csv", torch.cat([truth, pred], 1).numpy(),
                           delimiter=",", header="valence,arousal,pred_v,pred_a", comments="")
            file.flush()
        for s in steps:
            writer.writerow(["mean", s, *np.mean(scores[s], axis=0)])
            writer.writerow(["std", s, *np.std(scores[s], axis=0)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".yml"))
    run(parser.parse_args().config)

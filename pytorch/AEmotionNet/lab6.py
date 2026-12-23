import argparse
import csv
import wave
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

if __package__:
    from .models.stp_net import STPNet
else:
    from models.stp_net import STPNet

ROOT = Path(__file__).resolve().parents[2]
WINDOW = torch.hann_window(512)


def spectrum(path):
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError(path)
        signal = torch.from_numpy(np.frombuffer(f.readframes(f.getnframes()), '<i2').astype('f')) / 32768
    power = torch.stft(signal, 512, hop_length=320, window=WINDOW,
                       return_complex=True, pad_mode='constant').abs().square()
    bands = power[:256].reshape(64, 4, -1).mean(1)
    return (torch.log(bands + 1e-6).T + 6) / 5


def dataset(root, split):
    folder = root / ('omg_' + split + 'Videos')
    labels = {}
    with (folder / (split.lower() + '_data_with_landmarks.txt')).open() as f:
        for line in f:
            frame, arousal, valence, _ = line.split(maxsplit=3)
            key = frame.replace(chr(92), '/').rsplit('/', 1)[0]
            target = (float(valence), float(arousal))
            if labels.setdefault(key, target) != target:
                raise ValueError(key)
    rows = []
    for key, target in labels.items():
        path = folder / 'wave' / (key + '.wav')
        if path.exists():
            rows.append((spectrum(path), torch.tensor(target), key))
    print(split, len(rows), 'of', len(labels), flush=True)
    return sorted(rows, key=lambda row: len(row[0]))


def batch(rows):
    x, y, keys = zip(*rows)
    return pad_sequence(x, batch_first=True).transpose(1, 2), torch.tensor(list(map(len, x))), torch.stack(y), keys


def save(path, header, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def run(cfg, train, valid, seed, out):
    torch.manual_seed(seed)
    model = STPNet()
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    history = []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        total = 0
        for x, lengths, y, _ in train:
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x, lengths), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        model.eval()
        predictions = []
        with torch.no_grad():
            for x, lengths, y, keys in valid:
                pred = model(x, lengths)
                predictions.extend(zip(keys, torch.cat([y, pred], 1).tolist()))
        values = np.array([v for _, v in predictions])
        error = values[:, :2] - values[:, 2:]
        mse = np.mean(error ** 2, axis=0)
        history.append([epoch, total / len(train.dataset), mse.mean()])
        print(seed, *history[-1], flush=True)
    torch.save(model.state_dict(), out / f'seed{seed}.pth')
    save(out / f'loss{seed}.csv', 'epoch train_mse valid_mse', history)
    save(out / f'pred{seed}.csv', 'clip valence arousal pred_v pred_a',
         ([key, *v] for key, v in predictions))
    return [mse.mean(), *mse, *np.abs(error).mean(0)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path(__file__).with_suffix('.yml'))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(4)
    out = ROOT / cfg['output']
    out.mkdir(exist_ok=True, parents=True)
    train, valid = [DataLoader(dataset(ROOT / cfg['dataset'], split), batch_size=cfg['batch'],
                               shuffle=split == 'Train', collate_fn=batch)
                    for split in ('Train', 'Valid')]
    scores = [run(cfg, train, valid, seed, out) for seed in cfg['seeds']]
    rows = [[seed, *s] for seed, s in zip(cfg['seeds'], scores)]
    rows.extend([['mean', *np.mean(scores, 0)], ['std', *np.std(scores, 0)]])
    save(out / 'summary.csv', 'seed mse mse_v mse_a mae_v mae_a', rows)


if __name__ == '__main__':
    main()

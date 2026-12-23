from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from voice_feature_extraction import OpenSMILE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results/lab3"
SMILE = DATA / "opensmile-2.3.0"
SEEDS = (42, 10, 123)


def get_data(dataset, split):
    base = DATA / dataset
    if dataset == "OMGEmotionChallenge":
        base /= f"omg_{split.capitalize()}Videos"
    clips = {}
    with (base / f"{split}_data_with_landmarks.txt").open(encoding="utf-8-sig") as f:
        for line in f:
            frame, _, _, label, *_ = line.split(maxsplit=4)
            clip = Path(frame).parent
            if dataset == "Ryerson":
                wav = base / "Audio" / clip.parent / ("03" + clip.stem[2:] + ".wav")
            else:
                wav = base / "wave" / (str(clip) + ".wav")
            if clips.setdefault(wav, int(label)) != int(label):
                raise ValueError(f"Inconsistent labels: {wav}")
    print(dataset, split, len(clips), "missing", sum(not w.exists() for w in clips))
    return clips


def calc_features(clips, config, cache):
    paths = list(clips)
    if cache.exists():
        with np.load(cache) as data:
            if np.array_equal(data["paths"], np.asarray(paths, dtype=str)):
                return data["features"]
    smile = OpenSMILE(SMILE, SMILE / f"config/gemaps/{config}v01a.conf")
    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = []
        for i, row in enumerate(pool.map(smile.process, paths), 1):
            rows.append(row)
            if i % 500 == 0:
                print(cache.stem, i)
    features = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError(cache)
    np.savez(cache, paths=np.asarray(paths, dtype=str), features=features)
    return features


def experiments():
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset, holdout in (("Ryerson", "test"), ("OMGEmotionChallenge", "valid")):
        train = get_data(dataset, "train")
        test = get_data(dataset, holdout)
        if train.keys() & test.keys():
            raise ValueError("Overlapping train and test clips")
        for config in ("GeMAPS", "eGeMAPS"):
            name = f"{dataset}_{config}"
            x = calc_features(train, config, OUT / f"{name}_train.npz")
            xt = calc_features(test, config, OUT / f"{name}_{holdout}.npz")
            yield name, x, xt, list(train.values()), list(test.values())



def classification(name, x, xt, y, yt, report):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from accuracy import Accuracy

    scores = []
    for seed in SEEDS:
        model = ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=4)
        model.fit(x, y)
        pred = model.predict(xt)
        prefix = OUT / f"{name}_seed{seed}"
        Accuracy(yt, str(prefix)).by_clips(pred)
        prefix.with_suffix(".txt").write_text(
            classification_report(yt, pred, digits=4, zero_division=0), encoding="utf8"
        )
        scores.append([accuracy_score(yt, pred), f1_score(yt, pred, average="macro")])
    for run, (acc, f1) in zip(
        (*SEEDS, "mean", "std"), [*scores, np.mean(scores, axis=0), np.std(scores, axis=0)]
    ):
        print(name, x.shape[1], len(y), len(yt), run, f"{acc:.6f}", f"{f1:.6f}",
              sep=",", file=report, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "summary.csv").open("w", encoding="utf8") as report:
        print("experiment,features,train,holdout,seed,accuracy,macro_f1", file=report)
        for args in experiments():
            classification(*args, report)

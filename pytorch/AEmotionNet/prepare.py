"""Build the Lab 6 mel cache with the project's Librosa processor."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from pytorch.common.audio_processor import LibrosaAudioProcessor

ROOT = Path("results/lab6")


def clips(dataset):
    labels = {}
    with open(dataset["file_list"], encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            path, a, v, _ = line.split(maxsplit=3)
            key = path.replace("\\", "/").rsplit("/", 1)[0]
            va = float(v), float(a)
            if labels.setdefault(key, va) != va:
                raise ValueError(f"Inconsistent labels: {key}")
    return labels


def main():
    cfg = yaml.safe_load(Path(__file__).with_name("config.yml").read_text("utf8"))
    audio = LibrosaAudioProcessor(**cfg["preproc"]["audio"])
    ROOT.mkdir(parents=True, exist_ok=True)
    for split, dataset in cfg["dataset"].items():
        labels = clips(dataset)
        folder = Path(dataset["data_root"]).parent / "wave"

        def extract(key):
            spec = audio.process(str(folder / (key + ".wav"))).numpy()
            if spec.shape[0] != 80 or not spec.shape[1] or not np.isfinite(spec).all():
                raise ValueError(key)
            return spec

        specs = [extract(next(iter(labels)))]
        with ThreadPoolExecutor(4) as pool:
            for spec in pool.map(extract, list(labels)[1:]):
                specs.append(spec)
                if len(specs) % 200 == 0:
                    print(split, len(specs))
        lengths = np.array([s.shape[1] for s in specs])
        print(split, len(labels), np.percentile(lengths, [0, 50, 95, 100]))
        np.savez(ROOT / f"{split}.npz", names=list(labels), lengths=lengths,
                 target=np.array(list(labels.values()), np.float32),
                 mel=np.concatenate(specs, axis=1).T.copy())


if __name__ == "__main__":
    main()

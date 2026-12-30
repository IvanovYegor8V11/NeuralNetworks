"""Extract a single vector for each labelled recording, in annotation order."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_feature_classification.voice_feature_extraction import OpenSMILE
from pytorch.common.paths import DATA_ROOT, dataset_paths
from pytorch.common.datasets_parsers.av_parser import AVDBParser

OUTPUT = Path(__file__).resolve().parent / "lab3"
ROOT = DATA_ROOT / "opensmile-2.3.0"
CONFIGS = ("IS09_emotion", "avec2013", "IS10_paraling", "ComParE_2016")
DATASETS = ("Ryerson", "OMGEmotionChallenge")


def read_features(clips, extractor, workers=1, strict=False):
    def process(clip):
        try:
            return extractor.process(clip.wav_rel_path)
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Cannot extract {clip.wav_rel_path}") from exc
            print(f"Skipping {clip.wav_rel_path}: {exc}")
            return None

    with ThreadPoolExecutor(workers) as pool:
        accepted = [(clip, row) for clip, row in zip(clips, pool.map(process, clips))
                    if row is not None]
    if not accepted:
        raise RuntimeError("No audio features extracted")
    clips[:] = [clip for clip, _ in accepted]
    return (np.asarray([row for _, row in accepted], dtype=np.float32),
            np.asarray([clip.labels for clip in clips]))


def extract():
    cache = OUTPUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for split in ("train", "valid"):
            parser = AVDBParser(*dataset_paths(dataset, split), max_num_samples=1)
            clips = parser.get_data()
            paths = [c.wav_rel_path for c in clips]
            relative = [str(Path(p).relative_to(DATA_ROOT)) for p in paths]
            labels = [c.labels for c in clips]
            print(dataset, split, len(paths), len(set(paths)), flush=True)
            for config in CONFIGS:
                dest = cache / f"{dataset}_{split}_{config}.npz"
                conf = ROOT / "config" / (config + ".conf")
                if dest.exists() and dest.stat().st_mtime >= conf.stat().st_mtime:
                    with np.load(dest) as saved:
                        if np.array_equal(saved["paths"], relative) and np.array_equal(saved["y"], labels):
                            continue
                reader = OpenSMILE(ROOT, conf)
                x, y = read_features(clips, reader, workers=8, strict=True)
                print(dest.name, x.shape, flush=True)
                tmp = dest.with_suffix(".tmp.npz")
                np.savez(tmp, x=x, y=y, paths=relative)
                tmp.replace(dest)


if __name__ == "__main__":
    extract()

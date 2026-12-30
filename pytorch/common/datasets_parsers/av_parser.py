import os
from pathlib import Path

import cv2
import numpy as np

from tqdm import tqdm

# local
from pytorch.common.abstract.abstract_dataset_parser import AbstractDatasetParser
from pytorch.common.batcher.batch_primitives import DataGroup, DataSample


RYERSON_LABELS = (
    "neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"
)
OMG_LABELS = ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")


class AVDBParser(AbstractDatasetParser):
    def __init__(
        self,
        dataset_root,
        file_list,
        max_num_clips=0,
        max_num_samples=0,
        ungroup=False,
        load_image=False,
        normalize=False,
    ):
        """Read contiguous clips. Zero limits are unlimited, sample limits are per clip.

        load_image accepts False, True or "lazy" (read on access without caching).
        normalize uses the fixed AFEW-VA range for continuous annotations.
        """
        super().__init__()
        self.dataset_root = dataset_root
        self.file_list = file_list
        self.max_num_clips = max_num_clips
        self.max_num_samples = max_num_samples
        self.ungroup = ungroup
        self.load_image = load_image
        self.normalize = normalize
        self.read_data_samples()

    def get_data(self):
        return self.data

    def get_dataset_root(self):
        return self.dataset_root

    def get_dataset_size(self):
        return self.dataset_size

    def get_labels_names(self):
        return self.label_names

    def get_class_num(self):
        return len(self.label_names)

    def _append_clip(self, samples):
        self.dataset_size += len(samples)
        if self.ungroup:
            self.data.extend(samples)
            return

        first = samples[0]
        clip = DataGroup(
            folder_rel_path=os.path.dirname(first.img_rel_path),
            wav_rel_path=first.wav_rel_path,
            data_samples=samples,
            idx=len(self.data),
        )
        clip.labels = int(np.median([s.labels for s in samples]))
        clip.valence = np.mean([s.valence for s in samples])
        clip.arousal = np.mean([s.arousal for s in samples])
        clip.text_labels = first.text_labels
        self.data.append(clip)

    def read_data_samples(self):
        self.data = []
        self.dataset_size = 0
        self.label_names = {}
        root = Path(self.dataset_root)
        ryerson = "Ryerson" in root.parts or root.name == "Video"
        omg = "OMGEmotionChallenge" in str(root) or root.name == "frames"
        samples = []
        previous = None
        num_clips = 0

        with open(self.file_list, encoding="utf-8-sig") as markup:
            for number, line in enumerate(tqdm(markup, desc="AVDB", unit="frames"), 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) not in (139, 140):
                    raise ValueError(f"{self.file_list}:{number}: expected 68 landmarks")
                categorized = len(fields) == 140
                if categorized and ryerson and int(fields[3]) == 1:
                    continue

                relative = fields[0].replace("\\", "/")
                idx = os.path.dirname(relative)
                if idx != previous:
                    if samples:
                        self._append_clip(samples)
                        samples = []
                    if self.max_num_clips > 0 and num_clips >= self.max_num_clips:
                        break
                    previous = idx
                    num_clips += 1
                if self.max_num_samples > 0 and len(samples) >= self.max_num_samples:
                    continue

                valence, arousal = map(float, fields[1:3])
                wav_path = None
                name = ""
                if categorized:
                    label = int(fields[3])
                    folder = Path(idx)
                    if ryerson:
                        name = RYERSON_LABELS[label - 1]
                        audio = folder.stem.replace("01-", "03-", 1) + ".wav"
                        wav_path = str(root.parent / "Audio" / folder.parent / audio)
                    elif omg:
                        # OMG annotations store arousal before valence.
                        arousal, valence = valence, arousal
                        name = OMG_LABELS[label]
                        wav_path = str(root.parent / "wave" / (idx + ".wav"))
                    self.label_names[label] = name
                else:
                    # Keep the legacy AFEW-VA visualization ID out of class counts.
                    label = int((valence + 10) * (arousal + 10))
                    if self.normalize:
                        # Fixed AFEW-VA scale for both train and validation.
                        valence /= 10
                        arousal /= 10

                coords = list(map(float, fields[-136:]))
                sample = DataSample(
                    img_rel_path=str(root / relative),
                    wav_rel_path=wav_path,
                    labels=label,
                    valence=valence,
                    arousal=arousal,
                    landmarks=[coords[i:i + 2] for i in range(0, 136, 2)],
                )
                sample.idx = idx
                sample.text_labels = name
                if self.load_image == "lazy":
                    sample.lazy_image = True
                elif self.load_image:
                    sample.image = cv2.imread(sample.img_rel_path)
                    if sample.image is None:
                        raise OSError(f"Cannot read image: {sample.img_rel_path}")
                samples.append(sample)
        if samples:
            self._append_clip(samples)

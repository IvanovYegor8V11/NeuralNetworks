from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"


def dataset_paths(name, split):
    """Return the image directory and annotation file for a local split."""
    root = DATA_ROOT / name
    if name == "OMGEmotionChallenge":
        root = root / {"train": "omg_TrainVideos", "valid": "omg_ValidVideos"}[split]
        images = root / "frames"
    else:
        images = root / {"Ryerson": "Video", "AFEW-VA": "crop"}[name]
        if split == "valid":
            split = "test"
    return images, root / f"{split}_data_with_landmarks.txt"

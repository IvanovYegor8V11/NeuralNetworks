"""Compare PCA and PyTorch t-SNE for all eight RAVDESS emotion labels."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.batcher.batch_primitives import DataGroup

from data_visualization.t_sne.tsne import TSNE
from data_visualization.t_sne.wrapper import Wrapper


RAVDESS_CLASSES = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}


def get_data(dataset_root, file_list, max_num_clips=0):
    """Load frame annotations and group them into clips."""
    parser = AVDBParser(
        dataset_root=str(dataset_root),
        file_list=str(file_list),
        max_num_clips=max_num_clips,
        ungroup=False,
        load_image=False,
        exclude_neutral=False,
    )
    return parser.get_data()


def _landmark_features(landmarks):
    """Return translation-, scale- and rotation-normalized face geometry.

    The face is aligned to the eye line and anchored at the nose. The feature
    vector contains the normalized x/y position of each landmark and its radial
    distance from the nose, combining expression shape with the distance feature
    suggested in the starter code.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (68, 2) or not np.isfinite(points).all():
        return None

    left_eye = points[36:42].mean(axis=0)
    right_eye = points[42:48].mean(axis=0)
    eye_axis = right_eye - left_eye
    eye_distance = float(np.linalg.norm(eye_axis))
    if eye_distance < 1e-6:
        return None

    horizontal = eye_axis / eye_distance
    vertical = np.asarray([-horizontal[1], horizontal[0]], dtype=np.float32)
    centered = points - points[30]
    aligned = np.stack((centered @ horizontal, centered @ vertical), axis=1)
    aligned /= eye_distance
    radial = np.linalg.norm(aligned, axis=1, keepdims=True)
    return np.concatenate((aligned.reshape(-1), radial[:, 0])).astype(np.float32)


def calc_features(data, frame_step=32, classes=tuple(RAVDESS_CLASSES)):
    """Sample every ``frame_step`` frames and calculate one vector per frame."""
    if frame_step < 1:
        raise ValueError("frame_step must be a positive integer")

    features, targets = [], []
    accepted = set(classes)
    for clip in data:
        if not isinstance(clip, DataGroup) or clip.labels not in accepted:
            continue
        for sample in clip.data_samples[::frame_step]:
            feature = _landmark_features(sample.landmarks)
            if feature is not None:
                features.append(feature)
                targets.append(int(sample.labels))

    if not features:
        raise ValueError("No valid frames found for the requested emotion classes")
    return np.stack(features), np.asarray(targets, dtype=np.int64)


def clip_features(data):
    """Measure expression changes relative to the first three valid frames."""
    # Eyelid opening, brow height, mouth width/opening and lip corners.
    pairs = [(37, 41), (38, 40), (43, 47), (44, 46), (19, 37), (24, 44),
             (21, 22), (48, 54), (51, 57), (62, 66), (48, 33), (54, 33),
             (50, 33), (52, 33), (31, 35)]
    left, right = zip(*pairs)
    baseline, motion, labels = [], [], []
    for clip in data:
        if clip.labels not in RAVDESS_CLASSES:
            continue
        frames = [_landmark_features(sample.landmarks) for sample in clip.data_samples]
        valid = [frame for frame in frames if frame is not None]
        if not valid:
            continue
        points = np.stack(valid)[:, :136].reshape(-1, 68, 2)
        distances = np.linalg.norm(points[:, left] - points[:, right], axis=2)
        delta = distances - np.median(distances[:3], axis=0)
        baseline.append(valid[0])
        motion.append(np.concatenate([delta.mean(0), delta.std(0),
                                      np.percentile(delta, [10, 90], axis=0).ravel()]))
        labels.append(clip.labels)
    if not labels:
        raise ValueError("No valid clips")
    return np.stack(baseline), np.stack(motion), np.asarray(labels)


def neighbor_score(points, labels, k=10):
    """Fraction of neighbors with the same emotion, excluding self."""
    x = torch.as_tensor(points, dtype=torch.float32)
    distances = torch.cdist(x, x)
    distances.fill_diagonal_(float("inf"))
    ids = distances.topk(min(k, len(x) - 1), largest=False).indices.numpy()
    return np.mean(labels[ids] == labels[:, None])


def standardize(feat):
    feat = torch.as_tensor(feat, dtype=torch.float32)
    mean = feat.mean(dim=0, keepdim=True)
    scale = feat.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return (feat - mean) / scale


def pca_projection(feat, n_dim=2):
    """PCA projection using a compact SVD implemented with PyTorch."""
    feat = standardize(feat)
    if n_dim > min(feat.shape):
        raise ValueError("PCA dimensions cannot exceed the smaller data dimension")
    _, _, right_vectors = torch.linalg.svd(feat, full_matrices=False)
    return (feat @ right_vectors[:n_dim].T).cpu().numpy()


def joint_probabilities(feat, perplexity=30.0, search_steps=50):
    """Compute symmetric high-dimensional t-SNE probabilities.

    For each sample, binary search the Gaussian precision whose entropy matches
    ``log(perplexity)``, then symmetrize the conditional probabilities.
    """
    feat = standardize(feat)
    n_points = feat.shape[0]
    if n_points < 2:
        raise ValueError("At least two feature vectors are required")
    if not 1.0 <= perplexity < n_points:
        raise ValueError("perplexity must be at least 1 and smaller than sample count")

    distances = torch.cdist(feat, feat, p=2).square().cpu().numpy()
    conditional = np.zeros((n_points, n_points), dtype=np.float64)
    target_entropy = np.log(perplexity)

    for row_index in range(n_points):
        mask = np.arange(n_points) != row_index
        row_distances = distances[row_index, mask]
        row_distances = row_distances - row_distances.min()
        beta, beta_min, beta_max = 1.0, -np.inf, np.inf

        for _ in range(search_steps):
            weights = np.exp(-row_distances * beta)
            total = weights.sum()
            probabilities = weights / max(total, np.finfo(np.float64).tiny)
            entropy = np.log(max(total, np.finfo(np.float64).tiny)) + beta * np.dot(
                row_distances, probabilities
            )
            difference = entropy - target_entropy
            if abs(difference) < 1e-5:
                break
            if difference > 0:
                beta_min = beta
                beta = beta * 2.0 if np.isinf(beta_max) else (beta + beta_max) / 2.0
            else:
                beta_max = beta
                beta = beta / 2.0 if np.isinf(beta_min) else (beta + beta_min) / 2.0

        conditional[row_index, mask] = probabilities

    joint = conditional + conditional.T
    joint /= max(joint.sum(), np.finfo(np.float64).tiny)
    return joint.astype(np.float32)


def run_tsne(
    feat,
    tsne_dim=2,
    perplexity=30.0,
    epochs=1000,
    learning_rate=200.0,
    seed=1234,
    device=None,
):
    probabilities = joint_probabilities(feat, perplexity=perplexity)
    model = TSNE(n_points=len(feat), n_dim=tsne_dim, seed=seed)
    use_cuda = device == "cuda" or (device is None and torch.cuda.is_available())
    if device == "cpu":
        use_cuda = False
    optimizer = Wrapper(
        model,
        cuda=use_cuda,
        epochs=epochs,
        learning_rate=learning_rate,
        early_exaggeration=12.0,
        early_exaggeration_epochs=min(100, epochs // 3),
    )
    history = optimizer.fit(probabilities)
    return optimizer.get_embedding(), history


def save_comparison(pca_points, tsne_points, targets, output_path, perplexity):
    """Save a side-by-side PCA/t-SNE plot with emotion labels."""
    colors = {
        1: "#1f78b4",
        2: "#7570b3",
        3: "#1b9e77",
        4: "#e6ab02",
        5: "#d95f02",
        6: "#66a61e",
        7: "#e7298a",
        8: "#a6761d",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, points, title in zip(
        axes,
        (pca_points, tsne_points),
        ("PCA", f"PyTorch t-SNE (perplexity={perplexity:g})"),
    ):
        for class_id, class_name in RAVDESS_CLASSES.items():
            selected = targets == class_id
            axis.scatter(
                points[selected, 0],
                points[selected, 1],
                s=18,
                alpha=0.72,
                color=colors[class_id],
                label=class_name,
                edgecolors="none",
            )
        axis.set_title(title)
        axis.set_xlabel("Component 1")
        axis.set_ylabel("Component 2")
        axis.legend(frameon=False)
        axis.grid(alpha=0.18)

    fig.suptitle("RAVDESS face landmarks: all eight emotion classes")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    project_root = PROJECT_ROOT
    default_data_root = project_root / "data" / "Ryerson"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data_root)
    parser.add_argument("--file-list", type=Path, default=None)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--frame-step", type=int, default=32)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=200.0)
    parser.add_argument("--seed", type=int, nargs="+", default=[1234])
    parser.add_argument("--clips", action="store_true", help="Use one motion vector per clip")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root
        / "data_visualization"
        / "results"
        / "ravdess_all_emotions_pca_tsne.png",
    )
    args = parser.parse_args()

    dataset_root = args.data_root / "Video"
    file_list = args.file_list or args.data_root / "train_data_with_landmarks.txt"
    if not dataset_root.exists():
        raise FileNotFoundError(f"Video folder not found: {dataset_root}")
    if not file_list.exists():
        raise FileNotFoundError(f"Annotation list not found: {file_list}")

    data = get_data(dataset_root, file_list, max_num_clips=args.max_clips)
    if args.clips:
        baseline, features, targets = clip_features(data)
        print(f"First frame kNN: {neighbor_score(standardize(baseline), targets):.6f}")
    else:
        features, targets = calc_features(data, frame_step=args.frame_step)
    print(f"Features: {features.shape}, counts: {np.bincount(targets)[1:]}")
    print(f"Original space kNN: {neighbor_score(standardize(features), targets):.6f}")
    pca_points = pca_projection(features)
    print(f"PCA kNN: {neighbor_score(pca_points, targets):.6f}")
    for seed in args.seed:
        tsne_points, history = run_tsne(
            features, perplexity=args.perplexity, epochs=args.epochs,
            learning_rate=args.learning_rate, seed=seed,
            device=None if args.device == "auto" else args.device,
        )
        output = args.output
        if len(args.seed) > 1:
            output = output.with_name(f"{output.stem}_seed{seed}{output.suffix}")
        save_comparison(pca_points, tsne_points, targets, output, args.perplexity)
        print(f"seed={seed} KL={history[-1]:.6f} "
              f"t-SNE kNN={neighbor_score(tsne_points, targets):.6f} {output}")


if __name__ == "__main__":
    main()

import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import cv2
import numpy as np

from accuracy import Accuracy
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from pytorch.common.datasets_parsers.av_parser import AVDBParser


def get_data(dataset_root, file_list, max_num_clips=0, max_num_samples=50):
    dataset_parser = AVDBParser(
        dataset_root,
        os.path.join(dataset_root, file_list),
        max_num_clips=max_num_clips,
        max_num_samples=max_num_samples,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", sum(len(clip.data_samples) for clip in data))
    return data


def calc_features(data):
    """Для каждой из 68 точек берём две координаты и участок яркости 5×5."""
    # Шаг сетки равен 1/20 расстояния между центрами глаз.
    dy, dx = np.mgrid[-2:3, -2:3].astype(np.float32) / 20
    progresser = tqdm(
        iterable=range(0, len(data)),
        desc="calc video features",
        total=len(data),
        unit="files",
    )

    feat, targets = [], []
    for i in progresser:
        clip = data[i]

        valid_samples = []
        for sample in clip.data_samples:
            points = np.asarray(sample.landmarks, dtype=np.float32)
            if points.shape != (68, 2) or not np.isfinite(points).all():
                continue
            eye_axis = points[42:48].mean(axis=0) - points[36:42].mean(axis=0)
            distance = np.linalg.norm(eye_axis)
            image = getattr(sample, "image", None)
            if image is None:
                image = cv2.imread(sample.img_rel_path)
            if image is None or distance < 1e-6:
                continue

            # Начало координат в кончике носа, ось X направлена вдоль линии глаз.
            ex, ey = eye_axis
            axes = np.array([[ex, ey], [-ey, ex]], dtype=np.float32)
            geometry = (points - points[30]) @ axes.T / distance**2

            # Одним вызовом извлекаем все участки в той же ориентации и масштабе.
            offsets = dx[..., None] * axes[0] + dy[..., None] * axes[1]
            grid = points[:, None, None, :] + offsets
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            patches = cv2.remap(
                gray, grid.reshape(-1, 5, 2), None, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            ).reshape(68, 25).astype(np.float32)
            patches -= patches.mean(axis=1, keepdims=True)
            patches /= 255.0

            feat.append(np.hstack((geometry, patches)).ravel())
            targets.append(sample.labels)
            valid_samples.append(sample)

        clip.data_samples[:] = valid_samples

    data[:] = [clip for clip in data if clip.data_samples]

    print("feat count:", len(feat))
    return np.asarray(feat, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def classification(X_train, X_test, y_train, y_test, accuracy_fn, pca_dim: int = 0):
    # Каждая точка хранит x, y и 25 значений яркости подряд.
    train = X_train.reshape(len(X_train), 68, 27)
    test = X_test.reshape(len(X_test), 68, 27)
    results = {}
    prefix = accuracy_fn.experiment_name
    for name, columns in (
        ("geometry", slice(0, 2)),
        ("brightness", slice(2, 27)),
        ("combined", slice(None)),
    ):
        x = train[:, :, columns].reshape(len(train), -1)
        xt = test[:, :, columns].reshape(len(test), -1)
        if pca_dim > 0:
            pca = PCA(n_components=pca_dim, random_state=42)
            x = pca.fit_transform(x)
            xt = pca.transform(xt)

        results[name] = {}
        # Меняем только случайность построения деревьев.
        for seed in (42, 10, 123):
            print(f"\n{name}, seed={seed}, train={x.shape}, test={xt.shape}")
            model = ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=4)
            model.fit(x, y_train)
            pred = model.predict(xt)
            run = f"{prefix}_{name}_seed{seed}"
            try:
                accuracy_fn.experiment_name = f"{run}_frames"
                accuracy_fn.by_frames(pred)
                accuracy_fn.experiment_name = f"{run}_clips"
                clip_pred = accuracy_fn.by_clips(pred)
            finally:
                accuracy_fn.experiment_name = prefix
            results[name][seed] = (
                accuracy_score(y_test, pred),
                f1_score(y_test, pred, average="macro"),
                accuracy_score(accuracy_fn.target_clips, clip_pred),
                f1_score(accuracy_fn.target_clips, clip_pred, average="macro"),
            )

    lines = [
        f"ExtraTrees (100 trees), PCA={pca_dim}, train={len(train)}, test={len(test)}",
        f"Test clips: {len(accuracy_fn.target_clips)}. Std = sample standard deviation (ddof=1).",
        "Features     Seed   Frame accuracy  Frame macro-F1  Clip accuracy  Clip macro-F1",
    ]
    for name, runs in results.items():
        scores = np.asarray(list(runs.values()))
        rows = list(runs.items()) + [
            ("Mean", scores.mean(axis=0)),
            ("Std", scores.std(axis=0, ddof=1)),
        ]
        for label, values in rows:
            lines.append(f"{name:12} {label!s:5}" + "".join(f"{v:15.6f}" for v in values))
    summary = "\n".join(lines)
    report = Path(f"{prefix}_seeds.txt")
    report.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print("Saved:", report)
    return results


if __name__ == "__main__":
    output = ROOT / "results" / "video"
    output.mkdir(parents=True, exist_ok=True)
    experiment_name = str(output / "exp_1")
    max_num_clips = 0  # загружайте только часть данных для отладки кода
    use_dump = False  # используйте dump для быстрой загрузки рассчитанных фич из файла

    # dataset dir
    base_dir = ROOT / "data"
    if 1:
        train_dataset_root = base_dir / "Ryerson/Video"
        train_file_list = base_dir / "Ryerson/train_data_with_landmarks.txt"
        test_dataset_root = base_dir / "Ryerson/Video"
        test_file_list = base_dir / "Ryerson/test_data_with_landmarks.txt"
    else:
        train_dataset_root = (
            base_dir / "OMGEmotionChallenge-master/omg_TrainVideos/preproc/frames"
        )
        train_file_list = (
            base_dir
            / "OMGEmotionChallenge-master/omg_TrainVideos/preproc/train_data_with_landmarks.txt"
        )
        test_dataset_root = (
            base_dir / "OMGEmotionChallenge-master/omg_ValidVideos/preproc/frames"
        )
        test_file_list = (
            base_dir
            / "OMGEmotionChallenge-master/omg_ValidVideos/preproc/valid_data_with_landmarks.txt"
        )

    if not use_dump:
        # load dataset
        train_data = get_data(train_dataset_root, train_file_list, max_num_clips=max_num_clips)
        test_data = get_data(test_dataset_root, test_file_list, max_num_clips=max_num_clips)

        # get features
        train_feat, train_targets = calc_features(train_data)
        test_feat, test_targets = calc_features(test_data)

        accuracy_fn = Accuracy(test_data, experiment_name=experiment_name)

        # with open(experiment_name + '.pickle', 'wb') as f:
        #    pickle.dump([train_feat, train_targets, test_feat, test_targets, accuracy_fn], f, protocol=2)
    else:
        with open(experiment_name + ".pickle", "rb") as f:
            train_feat, train_targets, test_feat, test_targets, accuracy_fn = pickle.load(
                f
            )

    # run classifiers
    classification(
        train_feat,
        test_feat,
        train_targets,
        test_targets,
        accuracy_fn=accuracy_fn,
        pca_dim=0,
    )

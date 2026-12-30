import matplotlib

matplotlib.use("Agg")
import itertools

from collections import Counter

import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

from sklearn.metrics import classification_report, confusion_matrix


class Accuracy:
    def __init__(self, data, experiment_name=""):
        super().__init__()
        self.experiment_name = experiment_name
        self.lengths = [len(c.data_samples) for c in data]
        self.target_all = np.asarray([s.labels for c in data for s in c.data_samples], dtype=np.int32)
        self.target_clips = np.asarray([c.labels for c in data], dtype=np.int32)
        self.target_names = [str(i) for i in np.unique(self.target_all)]

    @classmethod
    def from_arrays(cls, targets, lengths, labels):
        obj = cls([])
        obj.target_all, obj.lengths, obj.target_clips = targets, lengths, labels
        obj.target_names = [str(i) for i in np.unique(targets)]
        return obj

    def plot_confusion_matrix(
        self, cm, classes, normalize=False, title="Confusion matrix", cmap=plt.cm.Blues
    ):
        """This function prints and plots the confusion matrix.

        Normalization can be applied by setting `normalize=True`.

        """
        if normalize:
            cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        print(title + "\n", cm)

        plt.imshow(cm, interpolation="nearest", cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        fmt = ".2f" if normalize else "d"
        thresh = cm.max() / 2.0
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(
                j,
                i,
                format(cm[i, j], fmt),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

        plt.tight_layout()
        plt.ylabel("True label")
        plt.xlabel("Predicted label")

    def calc_cnf_matrix(self, target, predict):
        # Compute confusion matrix
        cnf_matrix = confusion_matrix(target, predict)
        np.set_printoptions(precision=2)

        # Plot non-normalized confusion matrix
        title = "Confusion matrix"
        plt.figure()
        self.plot_confusion_matrix(cnf_matrix, classes=self.target_names, title=title)
        plt.savefig(self.experiment_name + "_" + title + ".png")
        plt.close()

        # Plot normalized confusion matrix
        title = "Normalized confusion matrix"
        plt.figure()
        self.plot_confusion_matrix(
            cnf_matrix, classes=self.target_names, normalize=True, title=title
        )
        plt.savefig(self.experiment_name + "_" + title + ".png")
        plt.close()

    def _evaluate(self, actual, predicted, plot):
        labels = np.unique(self.target_all)
        scores = classification_report(actual, predicted, labels=labels,
                                       output_dict=True, zero_division=0)
        if plot:
            print(classification_report(actual, predicted, labels=labels, zero_division=0))
            self.calc_cnf_matrix(actual, predicted)
        return scores, confusion_matrix(actual, predicted, labels=labels)

    def by_frames(self, predict, plot=True):
        return self._evaluate(self.target_all, predict, plot)

    def by_clips(self, predict, plot=True):
        if len(predict) != sum(self.lengths):
            raise ValueError("Prediction count differs from the number of frames")
        # Counter resolves tied votes by first occurrence in annotation order.
        groups = np.split(np.asarray(predict), np.cumsum(self.lengths)[:-1])
        votes = [Counter(group).most_common(1)[0][0] for group in groups]
        return self._evaluate(self.target_clips, votes, plot)


class AccuracyRegression:
    def __init__(self, data, threshold=0.1):
        super().__init__()
        self.threshold = threshold
        self.target_clips = [[clip.valence, clip.arousal] for clip in data]
        self.target_clips = np.asarray(self.target_clips, dtype=np.float32)
        self.target_names = ["Valence", "Arousal"]

    def by_clips(self, targets, predict):
        predict_clips = np.asarray(predict, dtype=np.float32)

        result = []
        for k, name in enumerate(self.target_names):
            target = torch.from_numpy(self.target_clips[:, k])
            pred = torch.from_numpy(predict_clips[:, k])
            test_acc = torch.nonzero(
                F.relu(-(target - pred).abs_() + self.threshold)
            ).size(0)
            test_acc *= 100 / self.target_clips.shape[0]
            test_err = F.relu((target - pred).abs_() - self.threshold)
            test_err = test_err[test_err.nonzero()]
            result.append(test_acc)
            print(name + ":")
            print("   accuracy per clips: %0.3f%%" % test_acc)
            print(
                f"   error per clips: mean={test_err.mean():0.3f}, std={test_err.std():0.3f}"
            )
        print("---------\n")
        return result

    def __call__(self, targets, predict):
        return self.by_clips(targets, predict)

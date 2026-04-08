from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, auc, roc_curve
import torch
from torch.utils.data import DataLoader


def plot_confusion_matrix(true_labels: List[int], predictions: List[int], labels_type: str = None) -> None:
    title = None
    if labels_type == "baseline":
        labels = list(range(10))
        title = "Baseline Confusion Matrix"
    elif labels_type == "ood":
        true_labels = [1 if l == 10 else 0 for l in true_labels]
        predictions = [1 if l == 10 else 0 for l in predictions]
        labels = [0, 1]
        title = "OOD Confusion Matrix"
    else:
        labels = list(range(11))
        title = "OSR Confusion Matrix"

    cm = confusion_matrix(true_labels, predictions, labels=labels)
    plt.figure(figsize=(8, 6))
    if labels_type == "ood":
        tick_labels = ["Known", "Unknown"]
    else:
        tick_labels = labels
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=tick_labels, yticklabels=tick_labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.show()


def evaluate_and_plot_roc(model, dataloader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true = []
    y_scores = []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            preds = model(images, eval_mode=True)
            y_true.extend((labels == 10).cpu().numpy().astype(int))
            y_scores.extend((preds == 10).cpu().numpy().astype(float))

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="grey", linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("OSR Classification ROC Curve")
    plt.legend(loc="lower right")
    plt.grid()
    plt.show()
    return fpr, tpr

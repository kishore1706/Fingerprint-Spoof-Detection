import os
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_curve,
    auc
)

os.makedirs("outputs", exist_ok=True)


def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["LIVE", "SPOOF"]
    )

    fig, ax = plt.subplots(figsize=(6,6))

    disp.plot(ax=ax, colorbar=False)

    plt.title("Confusion Matrix")

    plt.savefig(
        "outputs/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_roc_curve(y_true, spoof_scores):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        spoof_scores
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7,6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"AUC = {roc_auc:.3f}"
    )

    plt.plot(
        [0,1],
        [0,1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.grid(True)

    plt.savefig(
        "outputs/roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_score_distribution(y_true, spoof_scores):

    live_scores = [
        s for s, y in zip(spoof_scores, y_true)
        if y == 0
    ]

    spoof = [
        s for s, y in zip(spoof_scores, y_true)
        if y == 1
    ]

    plt.figure(figsize=(8,5))

    plt.hist(
        live_scores,
        bins=25,
        alpha=0.7,
        label="LIVE"
    )

    plt.hist(
        spoof,
        bins=25,
        alpha=0.7,
        label="SPOOF"
    )

    plt.xlabel("Spoof Probability")

    plt.ylabel("Count")

    plt.title("Score Distribution")

    plt.legend()

    plt.grid(True)

    plt.savefig(
        "outputs/score_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
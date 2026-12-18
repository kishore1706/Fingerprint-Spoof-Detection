# Hii
# hello
import numpy as np
from sklearn.metrics import confusion_matrix


def calculate_confusion_matrix(y_true, y_pred):
    """
    Returns:
        TN FP
        FN TP
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred
    ).ravel()

    return tn, fp, fn, tp


def calculate_apcer_bpcer(y_true, y_pred):
    """
    LIVE = 0
    SPOOF = 1

    APCER
        Spoof predicted as Live

    BPCER
        Live predicted as Spoof
    """

    tn, fp, fn, tp = calculate_confusion_matrix(
        y_true,
        y_pred
    )

    apcer = fp / (fp + tp) if (fp + tp) else 0

    bpcer = fn / (fn + tn) if (fn + tn) else 0

    return apcer, bpcer


def calculate_accuracy(y_true, y_pred):

    return np.mean(
        np.array(y_true) == np.array(y_pred)
    )
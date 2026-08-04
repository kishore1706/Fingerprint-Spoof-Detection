from utils.plots import *

import numpy as np

y_true = np.random.randint(
    0,
    2,
    200
)

scores = np.random.rand(200)

pred = (scores > 0.5).astype(int)

plot_confusion_matrix(
    y_true,
    pred
)

plot_roc_curve(
    y_true,
    scores
)

plot_score_distribution(
    y_true,
    scores
)

print("Plots Generated Successfully")
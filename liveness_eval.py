import os
import json

import torch
import torch.nn as nn

from torchvision import models, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve
)

from utils.dataset import FingerprintDataset
from utils.data_loader import load_dataset
from utils.metrics import (
    calculate_accuracy,
    calculate_apcer_bpcer
)
from utils.plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_score_distribution
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("outputs", exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

_, _, _, _, X_test, y_test = load_dataset("data")

test_dataset = FingerprintDataset(
    X_test,
    y_test,
    transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    2
)

model.load_state_dict(
    torch.load(
        "models/liveness_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

y_true = []
y_pred = []
spoof_scores = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probs = torch.softmax(outputs, dim=1)

        spoof_probability = probs[:,1]

        predictions = torch.argmax(probs, dim=1)

        y_true.extend(labels.numpy())

        y_pred.extend(predictions.cpu().numpy())

        spoof_scores.extend(
            spoof_probability.cpu().numpy()
        )


#Add Evaluation Metrics

accuracy = calculate_accuracy(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred
)

recall = recall_score(
    y_true,
    y_pred
)

f1 = f1_score(
    y_true,
    y_pred
)

apcer, bpcer = calculate_apcer_bpcer(
    y_true,
    y_pred
)

fpr, tpr, thresholds = roc_curve(
    y_true,
    spoof_scores
)

fnr = 1 - tpr

eer_index = abs(fpr - fnr).argmin()

eer = (fpr[eer_index] + fnr[eer_index]) / 2

best_threshold = thresholds[eer_index]



#Generate Plots


plot_confusion_matrix(
    y_true,
    y_pred
)

plot_roc_curve(
    y_true,
    spoof_scores
)

plot_score_distribution(
    y_true,
    spoof_scores
)


#Save Metrics


metrics = {

    "accuracy": float(accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "APCER": float(apcer),

    "BPCER": float(bpcer),

    "EER": float(eer),

    "best_threshold": float(best_threshold)

}

with open(
    "outputs/metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


#Save Classification Report

report = classification_report(
    y_true,
    y_pred,
    target_names=[
        "LIVE",
        "SPOOF"
    ]
)

with open(
    "outputs/classification_report.txt",
    "w"
) as f:

    f.write(report)

#Print Results

print("\n========== FINAL RESULTS ==========")

print(f"Accuracy        : {accuracy:.4f}")

print(f"Precision       : {precision:.4f}")

print(f"Recall          : {recall:.4f}")

print(f"F1 Score        : {f1:.4f}")

print(f"APCER           : {apcer:.4f}")

print(f"BPCER           : {bpcer:.4f}")

print(f"EER             : {eer:.4f}")

print(f"Best Threshold  : {best_threshold:.4f}")

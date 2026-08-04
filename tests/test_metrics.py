from utils.metrics import *

y_true = [0,0,0,1,1,1]
y_pred = [0,0,1,1,0,1]

tn, fp, fn, tp = calculate_confusion_matrix(
    y_true,
    y_pred
)

print(tn, fp, fn, tp)

apcer, bpcer = calculate_apcer_bpcer(
    y_true,
    y_pred
)

print("APCER :", apcer)
print("BPCER :", bpcer)

print("Accuracy :", calculate_accuracy(
    y_true,
    y_pred
))
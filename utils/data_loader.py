import os
from sklearn.model_selection import train_test_split

def load_dataset(data_dir):

    image_paths = []
    labels = []

    live_dir = os.path.join(data_dir, "live")
    spoof_dir = os.path.join(data_dir, "spoof")

    for img in os.listdir(live_dir):
        image_paths.append(os.path.join(live_dir, img))
        labels.append(0)

    for img in os.listdir(spoof_dir):
        image_paths.append(os.path.join(spoof_dir, img))
        labels.append(1)

    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths,
        labels,
        test_size=0.30,
        random_state=42,
        stratify=labels,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )
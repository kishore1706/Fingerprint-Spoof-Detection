import argparse
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms, models


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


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


CLASS_NAMES = {
    0: "LIVE",
    1: "SPOOF"
}


def predict(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    label = CLASS_NAMES[prediction.item()]

    confidence = confidence.item() * 100

    print("\nPrediction")
    print("----------------------")
    print(f"Class      : {label}")
    print(f"Confidence : {confidence:.2f}%")

    return label, confidence


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Path to fingerprint image"
    )

    args = parser.parse_args()

    predict(args.image)
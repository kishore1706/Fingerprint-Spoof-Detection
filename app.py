import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# -------------------------
# Load Model
# -------------------------

@st.cache_resource
def load_model():

    model = models.mobilenet_v3_small(weights=None)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        2
    )

    model.load_state_dict(
        torch.load(
            "models/liveness_model.pth",
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    return model


model = load_model()


# -------------------------
# Image preprocessing
# -------------------------

transform = transforms.Compose(
    [
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ]
)


# -------------------------
# Streamlit UI
# -------------------------

st.title("Fingerprint Liveness Detection")

st.write(
    "Upload a fingerprint image to check whether it is Live or Spoof"
)


uploaded_file = st.file_uploader(
    "Upload Fingerprint Image",
    type=["jpg","jpeg","png"]
)


if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fingerprint",
        width=300
    )


    img = transform(image)

    img = img.unsqueeze(0)


    with torch.no_grad():

        output = model(img)

        prediction = torch.argmax(
            output,
            dim=1
        ).item()


        probability = torch.softmax(
            output,
            dim=1
        )


    confidence = probability[0][prediction].item()


    # Change labels according to your training
    classes = [
        "Fake Fingerprint",
        "Live Fingerprint"
    ]


    result = classes[prediction]


    if prediction == 1:

        st.success(
            f"{result} ✅\nConfidence: {confidence:.2f}"
        )

    else:

        st.error(
            f"{result} ❌\nConfidence: {confidence:.2f}"
        )
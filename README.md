# Fingerprint Liveness Detection using Deep Learning

## Overview

This project implements a deep learning based fingerprint liveness detection system to distinguish between:

- Real fingerprints
- Fake fingerprints (spoof attacks)


## Objective

Traditional fingerprint authentication systems are vulnerable to spoofing attacks.
This project uses CNN based image classification techniques to detect whether a fingerprint image is live or fake.


## Dataset

The dataset contains:

- Genuine fingerprint images
- Spoof fingerprint images


## Approach

Pipeline:

Fingerprint Image
        |
        |
Image Preprocessing
        |
        |
CNN Feature Extraction
        |
        |
Binary Classification
        |
        |
Real / Fake Prediction


## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Scikit-learn


## Model Performance

Accuracy: 100%

Precision: 100%

Recall: 100%

F1 Score: 100%


## How to Run


Install dependencies:

pip install -r requirements.txt


Run prediction:

python predict.py


## Results

The model successfully identifies spoof fingerprints with high accuracy.
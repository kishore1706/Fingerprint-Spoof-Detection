# Top-level files and folders

- `app.py`: Streamlit web app that uploads a fingerprint image and shows Live or Spoof with confidence.
- `liveness_train.py`: trains the MobileNetV3-Small liveness classifier.
- `liveness_eval.py`: evaluates the model and writes metrics and plots.
- `liveness_infer.py`: command-line inference on a single image.
- `webcam_demo.py`: runs the liveness model on a live webcam feed.
- `generate_spoof_dataset.py`: creates synthetic spoof images from live ones (glare, noise, perspective).
- `requirements.txt`: Python dependencies.
- `README.md`: project overview and run instructions.
- `.gitignore`: git ignore rules.
- `assets/`: architecture diagram text (`architecture.txt`).
- `data/`: `live/` and `spoof/` fingerprint image folders.
- `models/`: trained weights (`liveness_model.pth`).
- `tests/`: pytest tests for metrics and plots.
- `utils/`: dataset, data loading, metrics and plotting helpers.

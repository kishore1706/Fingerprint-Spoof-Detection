# Setup

Install the requirements (a virtual environment is recommended):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the Streamlit app from the repository root, because `app.py` loads the weights from the relative path `models/liveness_model.pth`:

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (by default http://localhost:8501) and upload a `.jpg`, `.jpeg` or `.png` fingerprint image.

Note: the README's "Run prediction" step says `python predict.py`, but there is no `predict.py` in this repository. Use `streamlit run app.py` for the app, or `liveness_infer.py` for command-line inference.

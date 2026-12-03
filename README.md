# CrackVision AI - AI-Powered Structural Crack Detection
Flask + TensorFlow/Keras CNN web app: register/login, upload a concrete/wall image, get Crack / No Crack with confidence, history, PDF/CSV reports, charts, admin dashboard.

> **Status:** code written, `.py` files syntax-checked. **The CNN has NOT been trained**, and the app + tests have **NOT been run** in the authoring environment (no TensorFlow/network). Until `models/crack_cnn.keras` exists, `/predict` returns HTTP 503 - it never fakes a result.

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
export SECRET_KEY=$(python -c "import secrets;print(secrets.token_hex(32))")
export ADMIN_EMAIL=you@example.com                # this email gets admin role when it registers
```
## Train the model
1. Download the dataset (see `dataset/README.md`) into `dataset/raw/`.
2. `python prepare_dataset.py` -> 70/15/15 stratified split
3. `python train.py` -> saves `models/crack_cnn.keras` (no GPU? use `notebooks/CrackVision_Training_Colab.ipynb`)
4. `python evaluate.py` -> precision/recall/F1 + `docs/confusion_matrix.png`
Record the real numbers from step 4 in your report; none are provided here.

## Run / Test
```bash
python app.py          # http://127.0.0.1:5000
pytest -v              # model test auto-skips if no trained model
```
`test_user_isolation_and_flow` uses an explicit mock classifier to test DB/report logic; real inference is tested by `test_real_model_outputs_probability` only when the trained model exists.

## Deploy on Render
1. Push to GitHub (model, dataset, uploads, DB are git-ignored).
2. New > Blueprint > select repo (`render.yaml`). Starter plan needed for the persistent disk at `/var/data`.
3. Set `ADMIN_EMAIL`. Provide the model by either uploading `crack_cnn.keras` to `/var/data/` (Render shell/SCP) or hosting it (GitHub Release / S3 / Hugging Face) and setting `MODEL_URL` to the direct link - it downloads at startup. Set `COOKIE_SECURE=1`.
4. Open `/health` -> `model_loaded` must be `true`, then test a real upload. Deployment is only successful after you verify this.
Tip: SQLite on a single disk suits a demo; for multi-instance use Render Postgres via `DATABASE_URL`.

## Security notes
Password hashing (Werkzeug), CSRF on all POST forms/fetch, extension + real-content image validation, 5 MB limit, UUID filenames, uploads stored outside `static/` and served via owner-checked route, role-based admin (403), secrets via env vars.
Limitation: the dataset has uniform, close-up images; accuracy on real-world photos (shadows, paint, stains) may be lower. Screening aid only.

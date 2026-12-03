"""CrackVision AI - Flask backend. Real CNN inference only; no dummy predictions."""
import csv, io, os, uuid, logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_file, url_for)
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from PIL import Image, UnidentifiedImageError
from sqlalchemy import func
from werkzeug.security import check_password_hash, generate_password_hash

BASE = Path(__file__).parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "instance"))
UPLOAD_DIR = DATA_DIR / "uploads"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE / "models" / "crack_cnn.keras"))
ALLOWED_EXT = {"jpg", "jpeg", "png"}
IMG_SIZE = (224, 224)
CRACK_THRESHOLD = 0.5
DISCLAIMER = ("Preliminary visual screening only. A 'No Crack' result does not guarantee a "
              "structure is safe; consult a qualified structural engineer.")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or os.urandom(32).hex(),
    SQLALCHEMY_DATABASE_URI=os.environ.get("DATABASE_URL", f"sqlite:///{DATA_DIR / 'database.db'}"),
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "0") == "1",
    REMEMBER_COOKIE_DURATION=timedelta(days=14), REMEMBER_COOKIE_HTTPONLY=True,
)
DATA_DIR.mkdir(parents=True, exist_ok=True); UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
db = SQLAlchemy(app); csrf = CSRFProtect(app)
login_manager = LoginManager(app); login_manager.login_view = "login"

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    filename = db.Column(db.String(120), nullable=False)       # stored (safe) name
    original_name = db.Column(db.String(200))
    prediction = db.Column(db.String(20), nullable=False)      # "Crack" / "No Crack"
    confidence = db.Column(db.Float, nullable=False)           # 0-100, of predicted class
    raw_score = db.Column(db.Float, nullable=False)            # sigmoid P(crack)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

class ActivityLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    activity = db.Column(db.String(200), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship("User")

@login_manager.user_loader
def load_user(uid): return db.session.get(User, int(uid))

def log(activity, uid=None):
    db.session.add(ActivityLog(user_id=uid or (current_user.id if current_user.is_authenticated else None),
                               activity=activity)); db.session.commit()

# ---------- model ----------
_model = None; _model_error = None
def load_model():
    """Load real CNN at startup. If unavailable, record why; /predict then returns 503."""
    global _model, _model_error
    try:
        if not MODEL_PATH.exists() and os.environ.get("MODEL_URL"):
            import urllib.request
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(os.environ["MODEL_URL"], MODEL_PATH)
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run train.py first.")
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH); _model_error = None
    except Exception as e:                       # noqa
        _model, _model_error = None, str(e); app.logger.error("Model not loaded: %s", e)

def preprocess(img: Image.Image) -> np.ndarray:
    """RGB -> 224x224 -> float32 (1,224,224,3), raw 0-255 (model rescales internally)."""
    arr = np.asarray(img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR), dtype="float32")
    return np.expand_dims(arr, 0)

def classify(img: Image.Image):
    if _model is None: raise RuntimeError(_model_error or "Model not loaded")
    p = float(_model.predict(preprocess(img), verbose=0).ravel()[0])   # P(crack)
    label = "Crack" if p >= CRACK_THRESHOLD else "No Crack"
    return label, (p if label == "Crack" else 1 - p) * 100, p

def validate_image(file):
    """Check extension AND real content. Returns PIL image (decoded) or raises ValueError."""
    name = file.filename or ""
    if "." not in name or name.rsplit(".", 1)[1].lower() not in ALLOWED_EXT:
        raise ValueError("Only JPG, JPEG and PNG files are allowed.")
    try:
        Image.open(file.stream).verify(); file.stream.seek(0)
        img = Image.open(file.stream)
        if img.format not in ("JPEG", "PNG"): raise ValueError("Unsupported image format.")
        img.load(); file.stream.seek(0)
        if min(img.size) < 32: raise ValueError("Image is too small (min 32 px).")
        return img
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ValueError("File is not a valid image.")

# ---------- auth ----------
@app.route("/")
def index():
    return redirect(url_for("dashboard")) if current_user.is_authenticated else render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name, email = request.form.get("name", "").strip(), request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        if not name or "@" not in email or "." not in email.split("@")[-1]:
            flash("Enter a valid name and email.", "danger")
        elif len(pw) < 8:
            flash("Password must be at least 8 characters.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
        else:
            admin_email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
            u = User(name=name, email=email, password_hash=generate_password_hash(pw),
                     is_admin=bool(admin_email) and email == admin_email)
            db.session.add(u); db.session.commit(); log("Registered", u.id)
            flash("Account created. Please log in.", "success"); return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = User.query.filter_by(email=request.form.get("email", "").strip().lower()).first()
        if u and check_password_hash(u.password_hash, request.form.get("password", "")):
            login_user(u, remember=bool(request.form.get("remember"))); log("Logged in", u.id)
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")

@app.route("/logout", methods=["POST"])
@login_required
def logout():
    log("Logged out"); logout_user(); flash("Logged out.", "success"); return redirect(url_for("index"))

# ---------- dashboard ----------
def stats_for(query):
    total = query.count()
    crack = query.filter(Analysis.prediction == "Crack").count()
    return {"total": total, "crack": crack, "no_crack": total - crack}

def trend_for(query):
    rows = (query.with_entities(func.date(Analysis.created_at), func.count(Analysis.id))
            .group_by(func.date(Analysis.created_at)).order_by(func.date(Analysis.created_at)).all())
    return {"labels": [str(r[0]) for r in rows], "values": [r[1] for r in rows]}

@app.route("/dashboard")
@login_required
def dashboard():
    q = Analysis.query.filter_by(user_id=current_user.id)
    recent = q.order_by(Analysis.created_at.desc()).limit(5).all()
    return render_template("dashboard.html", s=stats_for(q), trend=trend_for(q), recent=recent)

# ---------- upload / predict ----------
@app.route("/upload")
@login_required
def upload(): return render_template("upload.html", model_ready=_model is not None, model_error=_model_error)

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    wants_json = request.headers.get("X-Requested-With") == "fetch"
    def fail(msg, code):
        if wants_json: return jsonify(error=msg), code
        flash(msg, "danger"); return redirect(url_for("upload"))
    f = request.files.get("image")
    if not f or not f.filename: return fail("No image selected.", 400)
    try: img = validate_image(f)
    except ValueError as e: return fail(str(e), 400)
    if _model is None: return fail(f"Model unavailable: {_model_error}", 503)
    try: label, conf, raw = classify(img)
    except Exception as e:
        app.logger.exception("Inference failed"); return fail("Inference failed.", 500)
    stored = f"{uuid.uuid4().hex}.{'png' if img.format == 'PNG' else 'jpg'}"
    path = UPLOAD_DIR / str(current_user.id); path.mkdir(exist_ok=True)
    img.convert("RGB").save(path / stored)
    a = Analysis(user_id=current_user.id, filename=stored, original_name=os.path.basename(f.filename)[:200],
                 prediction=label, confidence=round(conf, 2), raw_score=raw)
    db.session.add(a); db.session.commit(); log(f"Analyzed image #{a.id}: {label}")
    if wants_json: return jsonify(id=a.id, redirect=url_for("history_detail", id=a.id))
    return redirect(url_for("history_detail", id=a.id))

def own_or_404(id):
    a = db.session.get(Analysis, id)
    if not a or a.user_id != current_user.id: abort(404)     # 404 avoids leaking existence
    return a

@app.route("/image/<int:id>")
@login_required
def image(id):
    a = own_or_404(id); return send_file(UPLOAD_DIR / str(a.user_id) / a.filename)

# ---------- history ----------
@app.route("/history")
@login_required
def history():
    q = Analysis.query.filter_by(user_id=current_user.id)
    term, flt = request.args.get("q", "").strip(), request.args.get("filter", "")
    if term: q = q.filter(Analysis.original_name.ilike(f"%{term}%"))
    if flt in ("Crack", "No Crack"): q = q.filter(Analysis.prediction == flt)
    return render_template("history.html", items=q.order_by(Analysis.created_at.desc()).all(), term=term, flt=flt)

@app.route("/history/<int:id>")
@login_required
def history_detail(id): return render_template("result.html", a=own_or_404(id), disclaimer=DISCLAIMER)

@app.route("/history/<int:id>/delete", methods=["POST"])
@login_required
def history_delete(id):
    a = own_or_404(id)
    try: (UPLOAD_DIR / str(a.user_id) / a.filename).unlink(missing_ok=True)
    except OSError: pass
    db.session.delete(a); db.session.commit(); log(f"Deleted analysis #{id}")
    flash("Record deleted.", "success"); return redirect(url_for("history"))

# ---------- reports ----------
@app.route("/report/<int:id>")
@login_required
def report(id):
    a = own_or_404(id); fmt = request.args.get("format", "pdf")
    if fmt == "csv":
        out = io.StringIO(); w = csv.writer(out)
        w.writerow(["Application", "Analysis ID", "Image", "Prediction", "Confidence (%)", "Date (UTC)", "Note"])
        w.writerow(["CrackVision AI", a.id, a.original_name, a.prediction, a.confidence,
                    a.created_at.strftime("%Y-%m-%d %H:%M:%S"), DISCLAIMER])
        return send_file(io.BytesIO(out.getvalue().encode()), mimetype="text/csv", as_attachment=True,
                         download_name=f"crackvision_report_{a.id}.csv")
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table
    buf = io.BytesIO(); st = getSampleStyleSheet()
    from html import escape
    el = [Paragraph("CrackVision AI - Analysis Report", st["Title"]),
          Table([["Analysis ID", a.id], ["Image", escape(a.original_name or "")], ["Prediction", a.prediction],
                 ["Confidence", f"{a.confidence:.2f}%"], ["Date (UTC)", a.created_at.strftime("%Y-%m-%d %H:%M:%S")]],
                colWidths=[4*cm, 11*cm]), Spacer(1, 12)]
    with Image.open(UPLOAD_DIR / str(a.user_id) / a.filename) as im: w, h = im.size
    el += [RLImage(str(UPLOAD_DIR / str(a.user_id) / a.filename), width=10*cm, height=10*cm*h/w), Spacer(1, 12),
           Paragraph("A CNN classified this image as <b>%s</b> with %.2f%% confidence (sigmoid output)." % (a.prediction, a.confidence), st["Normal"]),
           Spacer(1, 6), Paragraph(DISCLAIMER, st["Italic"])]
    SimpleDocTemplate(buf, pagesize=A4).build(el); buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=f"crackvision_report_{a.id}.pdf")

@app.route("/history/export.csv")
@login_required
def export_all():
    out = io.StringIO(); w = csv.writer(out); w.writerow(["ID", "Image", "Prediction", "Confidence (%)", "Date (UTC)"])
    for a in Analysis.query.filter_by(user_id=current_user.id).order_by(Analysis.created_at):
        w.writerow([a.id, a.original_name, a.prediction, a.confidence, a.created_at.strftime("%Y-%m-%d %H:%M:%S")])
    return send_file(io.BytesIO(out.getvalue().encode()), mimetype="text/csv", as_attachment=True, download_name="crackvision_history.csv")

# ---------- admin ----------
@app.route("/admin")
@login_required
def admin():
    if not current_user.is_admin: abort(403)
    q = Analysis.query
    return render_template("admin.html", s=stats_for(q), users=User.query.count(), trend=trend_for(q),
                           logs=ActivityLog.query.order_by(ActivityLog.timestamp.desc()).limit(20).all())

@app.route("/health")
def health(): return jsonify(status="ok", model_loaded=_model is not None, model_error=_model_error)

@app.errorhandler(413)
def too_large(e):
    if request.headers.get("X-Requested-With") == "fetch": return jsonify(error="File too large (max 5 MB)."), 413
    flash("File too large (max 5 MB).", "danger"); return redirect(url_for("upload"))

with app.app_context(): db.create_all()
if os.environ.get("SKIP_MODEL_LOAD") != "1": load_model()
if __name__ == "__main__": app.run(debug=os.environ.get("FLASK_DEBUG") == "1")

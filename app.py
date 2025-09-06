import os
import io
import glob
import math
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file

# --------------------------------------------------------------------------------------
# App & paths
# --------------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# --------------------------------------------------------------------------------------
# Globals / defaults
# --------------------------------------------------------------------------------------
CLASSIFIER = None          # sklearn estimator OR pipeline
CLASSIFIER_FEATS = ["trip_distance", "trip_duration_min", "pickup_hour", "pickup_dayofweek"]

GPS_MODEL = None           # sklearn IsolationForest (optional)
GPS_FEATS  = ["trip_distance_km", "pickup_hour", "pickup_dayofweek"]

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def unwrap_model(obj):
    """
    If the loaded object is a dict like {"model": estimator, "feat_cols": [...]},
    return (estimator, feat_cols_if_any). Otherwise return (obj, None).
    """
    feat_cols = None
    if isinstance(obj, dict):
        for k in ("model", "pipeline", "clf", "estimator"):
            if k in obj and obj[k] is not None:
                model = obj[k]
                # optional feature columns
                if "feat_cols" in obj and obj["feat_cols"]:
                    feat_cols = list(obj["feat_cols"])
                return model, feat_cols
    return obj, None

def _find_model_path(patterns):
    for pat in patterns:
        paths = glob.glob(os.path.join(MODELS_DIR, pat))
        if paths:
            paths.sort(key=os.path.getmtime, reverse=True)
            return paths[0]
    return None

def load_models():
    global CLASSIFIER, CLASSIFIER_FEATS, GPS_MODEL, GPS_FEATS

    # ---- Fraud classifier ----
    clf_path = _find_model_path([
        "best_fraud_model*.pkl",
        "*fraud*model*.pkl",
        "*.pkl"
    ])
    if clf_path:
        try:
            raw = joblib.load(clf_path)
            CLASSIFIER, feat_cols = unwrap_model(raw)
            if feat_cols:
                CLASSIFIER_FEATS = feat_cols
            print(f"[INFO] Loaded fraud model: {os.path.basename(clf_path)}")
            print(f"[INFO] Features: {CLASSIFIER_FEATS}")
        except Exception as e:
            print("[WARN] Could not load fraud model:", e)

    # ---- GPS isolation forest (optional) ----
    gps_path = _find_model_path(["gps_iso.pkl"])
    if gps_path:
        try:
            raw = joblib.load(gps_path)
            GPS_MODEL, feat_cols = unwrap_model(raw)
            if feat_cols:
                GPS_FEATS = feat_cols
            print(f"[INFO] Loaded GPS model: {os.path.basename(gps_path)}")
            print(f"[INFO] GPS Features: {GPS_FEATS}")
        except Exception as e:
            print("[WARN] Could not load GPS model:", e)

load_models()

def expected_fare(distance_km: float, duration_min: float,
                  base=3.00, per_km=1.60, per_min=0.40) -> float:
    if distance_km is None or duration_min is None:
        return float("nan")
    return float(base + per_km * float(distance_km) + per_min * float(duration_min))

def clip_float(x, nd=4):
    try:
        return round(float(x), nd)
    except Exception:
        return float("nan")

def model_predict_proba(model, X):
    """
    Returns probability in [0,1] for the positive class.
    Works for models with predict_proba or decision_function.
    Also tolerates dict-wrapped models by unwrapping again (extra safety).
    """
    m, _ = unwrap_model(model)
    if hasattr(m, "predict_proba"):
        p = m.predict_proba(X)
        return p[:, 1] if p.ndim == 2 else p
    if hasattr(m, "decision_function"):
        s = m.decision_function(X)
        # logistic squash
        return 1.0 / (1.0 + np.exp(-s))
    # fallback to labels
    y = m.predict(X)
    return (y.astype(float) > 0).astype(float) * 0.99

# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", title="Taxi Fare Fraud Detection")

@app.route("/predict", methods=["POST"])
def predict():
    if CLASSIFIER is None:
        return jsonify({"error": "Fraud model not loaded"}), 500

    try:
        payload = request.get_json(force=True)
        xrow = {
            "trip_distance": float(payload.get("trip_distance")),
            "trip_duration_min": float(payload.get("trip_duration_min")),
            "pickup_hour": int(payload.get("pickup_hour")),
            "pickup_dayofweek": int(payload.get("pickup_dayofweek")),
        }
        X = pd.DataFrame([xrow], columns=CLASSIFIER_FEATS)

        prob = model_predict_proba(CLASSIFIER, X)[0]
        label = "fraud" if prob >= 0.5 else "normal"

        paid_fare = payload.get("paid_fare")
        paid_fare = float(paid_fare) if paid_fare not in [None, "", "null"] else None
        exp_fare = expected_fare(xrow["trip_distance"], xrow["trip_duration_min"])
        over_pct = None
        if paid_fare is not None and exp_fare and exp_fare > 0:
            over_pct = 100.0 * (paid_fare - exp_fare) / exp_fare

        return jsonify({
            "score": clip_float(prob, 4),
            "label": label,
            "expected_fare": clip_float(exp_fare, 2),
            "paid_fare": clip_float(paid_fare, 2) if paid_fare is not None else None,
            "overcharge_pct": clip_float(over_pct, 2) if over_pct is not None else None
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    if CLASSIFIER is None:
        return jsonify({"error": "Fraud model not loaded"}), 500

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "Upload a CSV file"}), 400

    try:
        df = pd.read_csv(f)
        missing = [c for c in CLASSIFIER_FEATS if c not in df.columns]
        if missing:
            return jsonify({"error": f"Missing columns: {missing}. Required: {CLASSIFIER_FEATS}"}), 400

        X = df[CLASSIFIER_FEATS].copy().fillna({
            "trip_distance": 0.0,
            "trip_duration_min": 0.0,
            "pickup_hour": 0,
            "pickup_dayofweek": 0
        })

        proba = model_predict_proba(CLASSIFIER, X)
        labels = np.where(proba >= 0.5, "fraud", "normal")

        out = df.copy()
        out["score"] = proba
        out["label"] = labels

        preview = out.head(50).to_dict(orient="records")
        summary = {
            "n_rows": int(len(out)),
            "n_fraud": int((out["label"] == "fraud").sum()),
            "n_normal": int((out["label"] == "normal").sum())
        }
        return jsonify({"preview": preview, "summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/gps_predict_csv", methods=["POST"])
def gps_predict_csv():
    if GPS_MODEL is None:
        return jsonify({"error": "GPS model not loaded (models/gps_iso.pkl)"}), 500

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "Upload a CSV file"}), 400

    try:
        df = pd.read_csv(f)
        missing = [c for c in GPS_FEATS if c not in df.columns]
        if missing:
            return jsonify({"error": f"Missing columns: {missing}. Required: {GPS_FEATS}"}), 400

        X = df[GPS_FEATS].copy().fillna(-1)

        m, _ = unwrap_model(GPS_MODEL)
        if hasattr(m, "predict"):
            y = m.predict(X)           
        else:
            raise RuntimeError("GPS model has no predict()")

        if hasattr(m, "decision_function"):
            score = -m.decision_function(X)   
        else:
            score = (y == -1).astype(float)

        out = df.copy()
        out["score"] = score
        out["label"] = np.where(y == -1, "anomaly", "normal")

        preview = out.head(50).to_dict(orient="records")
        summary = {
            "n_rows": int(len(out)),
            "n_anomaly": int((out["label"] == "anomaly").sum()),
            "n_normal": int((out["label"] == "normal").sum())
        }
        return jsonify({"preview": preview, "summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# --------------------------------- Samples -------------------------------------------
@app.route("/download_sample_csv")
def download_sample_csv():
    rng = np.random.default_rng(42)
    n = 20
    df = pd.DataFrame({
        "trip_distance": np.round(rng.uniform(1, 15, n), 2),
        "trip_duration_min": rng.integers(5, 50, n),
        "pickup_hour": rng.integers(0, 23, n),
        "pickup_dayofweek": rng.integers(0, 6, n),
    })
    mem = io.StringIO(); df.to_csv(mem, index=False); mem.seek(0)
    return send_file(io.BytesIO(mem.getvalue().encode("utf-8")),
                     mimetype="text/csv", as_attachment=True,
                     download_name="fraud_sample_for_upload.csv")

@app.route("/download_sample_gps")
def download_sample_gps():
    rng = np.random.default_rng(7)
    n = 20
    df = pd.DataFrame({
        "trip_distance_km": np.round(rng.uniform(0.2, 10, n), 2),
        "pickup_hour": rng.integers(0, 23, n),
        "pickup_dayofweek": rng.integers(0, 6, n),
    })
    mem = io.StringIO(); df.to_csv(mem, index=False); mem.seek(0)
    return send_file(io.BytesIO(mem.getvalue().encode("utf-8")),
                     mimetype="text/csv", as_attachment=True,
                     download_name="gps_sample_for_upload.csv")

# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)

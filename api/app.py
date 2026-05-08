"""
E-commerce Purchase Intention — Flask REST API
==============================================
Endpoints:
  GET  /            → API documentation
  GET  /health      → Health check
  POST /predict     → Prediction endpoint

Response contract (POST /predict):
  {
    "classification": "purchase" | "no_purchase",
    "probability":    float (0.0–1.0),
    "message":        str   (human-readable)
  }
"""

import os
import sys
import joblib
import numpy as np
from flask import Flask, request, jsonify

# ─────────────────────────────────────────────
# Bootstrap — load model artifacts
# ─────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "pipeline", "model")

print("[API] Loading model artifacts …")
try:
    model    = joblib.load(os.path.join(MODEL_DIR, "mlp_model.pkl"))
    scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    print("[API] ✅ Artifacts loaded successfully.")
except FileNotFoundError as e:
    print(f"[API] ❌ Error loading artifacts: {e}")
    print("[API]    Run 'python pipeline/train.py' first.")
    sys.exit(1)

FEATURE_COLS  = encoders["feature_cols"]
MONTH_ORDER   = encoders["month_order"]
month_enc     = encoders["month_encoder"]
visitor_enc   = encoders["visitor_encoder"]
# Optimal threshold found during training threshold-sweep on validation set
THRESHOLD     = encoders.get("threshold", 0.5)

# ─────────────────────────────────────────────
# Flask app
# ─────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _build_message(probability: float, classification: str) -> str:
    """
    Generate a human-readable message based on purchase probability.
    Thresholds follow business intuition: ≥80% very likely, 60–79% fairly
    likely, 40–59% possible, <40% unlikely.
    """
    pct = round(probability * 100)

    if classification == "purchase":
        if probability >= 0.80:
            level = "muy probable"
        elif probability >= 0.60:
            level = "bastante probable"
        else:
            level = "posible"
        return (
            f"El usuario presenta un {pct}% de probabilidades de hacer la compra, "
            f"lo que lo hace {level}."
        )
    else:
        if probability >= 0.40:
            level = "algo posible"
        elif probability >= 0.20:
            level = "poco probable"
        else:
            level = "muy improbable"
        return (
            f"El usuario presenta un {pct}% de probabilidades de hacer la compra, "
            f"lo que lo hace {level}."
        )


def _encode_and_scale(data: dict) -> np.ndarray:
    """
    Transforms raw JSON input into the scaled feature vector expected by the model.
    Mirrors exactly the preprocessing steps applied during training.
    """
    # --- Encode Month (OrdinalEncoder) ---
    month_val = data.get("Month", "Nov")
    if month_val not in MONTH_ORDER:
        raise ValueError(
            f"Invalid Month '{month_val}'. Valid values: {MONTH_ORDER}"
        )
    month_encoded = month_enc.transform([[month_val]])[0][0]

    # --- Encode VisitorType (LabelEncoder) ---
    visitor_val = data.get("VisitorType", "Returning_Visitor")
    known_classes = list(visitor_enc.classes_)
    if visitor_val not in known_classes:
        raise ValueError(
            f"Invalid VisitorType '{visitor_val}'. Valid values: {known_classes}"
        )
    visitor_encoded = visitor_enc.transform([visitor_val])[0]

    # --- Weekend bool → int ---
    weekend_val = data.get("Weekend", False)
    if isinstance(weekend_val, str):
        weekend_val = weekend_val.lower() in ("true", "1", "yes")
    weekend_encoded = int(bool(weekend_val))

    # --- Build feature row in the EXACT order used during training ---
    row = [
        float(data.get("Administrative",          0)),
        float(data.get("Administrative_Duration",  0.0)),
        float(data.get("Informational",            0)),
        float(data.get("Informational_Duration",   0.0)),
        float(data.get("ProductRelated",           0)),
        float(data.get("ProductRelated_Duration",  0.0)),
        float(data.get("BounceRates",              0.0)),
        float(data.get("ExitRates",                0.0)),
        float(data.get("PageValues",               0.0)),
        float(data.get("SpecialDay",               0.0)),
        float(month_encoded),
        float(data.get("OperatingSystems",         2)),
        float(data.get("Browser",                  2)),
        float(data.get("Region",                   1)),
        float(data.get("TrafficType",              2)),
        float(visitor_encoded),
        float(weekend_encoded),
    ]

    X = np.array(row).reshape(1, -1)
    X_scaled = scaler.transform(X)
    return X_scaled

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    """API documentation."""
    docs = {
        "service": "E-commerce Purchase Intention Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "GET  /":        "This documentation",
            "GET  /health":  "Health check",
            "POST /predict": "Predict purchase intent for a user session",
        },
        "predict_input_fields": {
            "Administrative":          "int   — number of administrative pages visited",
            "Administrative_Duration": "float — total time on administrative pages (seconds)",
            "Informational":           "int   — number of informational pages visited",
            "Informational_Duration":  "float — total time on informational pages (seconds)",
            "ProductRelated":          "int   — number of product pages visited",
            "ProductRelated_Duration": "float — total time on product pages (seconds)",
            "BounceRates":             "float — avg bounce rate of pages visited [0, 1]",
            "ExitRates":               "float — avg exit rate of pages visited [0, 1]",
            "PageValues":              "float — avg page value before completing transaction",
            "SpecialDay":              "float — proximity to a special day [0, 1]",
            "Month":                   "str   — month abbreviation: Feb|Mar|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec",
            "OperatingSystems":        "int   — OS code (1–8)",
            "Browser":                 "int   — browser code (1–13)",
            "Region":                  "int   — geographic region (1–9)",
            "TrafficType":             "int   — traffic source type (1–20)",
            "VisitorType":             "str   — New_Visitor | Returning_Visitor | Other",
            "Weekend":                 "bool  — true if session is on a weekend",
        },
        "predict_output": {
            "classification": "'purchase' or 'no_purchase'",
            "probability":    "float between 0.0 and 1.0",
            "message":        "human-readable Spanish description",
        },
        "example_request": {
            "Administrative": 2, "Administrative_Duration": 30.0,
            "Informational": 0, "Informational_Duration": 0.0,
            "ProductRelated": 12, "ProductRelated_Duration": 450.5,
            "BounceRates": 0.02, "ExitRates": 0.04,
            "PageValues": 28.5, "SpecialDay": 0.0,
            "Month": "Nov", "OperatingSystems": 2,
            "Browser": 2, "Region": 1,
            "TrafficType": 2, "VisitorType": "Returning_Visitor",
            "Weekend": False,
        },
    }
    return jsonify(docs), 200


@app.route("/health", methods=["GET"])
def health():
    """Health check — confirms model is loaded and server is running."""
    return jsonify({
        "status":  "ok",
        "message": "Prediction service is running.",
        "model":   type(model).__name__,
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Accepts JSON body with session attributes and returns:
      - classification (purchase / no_purchase)
      - probability    (float 0–1)
      - message        (human-readable Spanish string)
    """
    # Parse request body
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    data = request.get_json()
    if not data:
        return jsonify({"error": "Empty request body"}), 400

    # Encode & scale
    try:
        X_scaled = _encode_and_scale(data)
    except (ValueError, KeyError) as e:
        return jsonify({"error": f"Input encoding error: {str(e)}"}), 422

    # Predict — use THRESHOLD optimised on real-distribution validation set
    try:
        prob_purchase = float(model.predict_proba(X_scaled)[0][1])
        classification = "purchase" if prob_purchase >= THRESHOLD else "no_purchase"
        message = _build_message(prob_purchase, classification)
    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500

    # Strict response contract (exactly 3 fields as per requirements)
    response = {
        "classification": classification,
        "probability":    round(prob_purchase, 4),
        "message":        message,
    }
    return jsonify(response), 200


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("[API] Starting E-commerce Purchase Intention API …")
    print("[API] Endpoints: GET /  |  GET /health  |  POST /predict")
    app.run(host="0.0.0.0", port=5000, debug=False)

from flask import Flask, render_template, request
import os
from model.predict import RiskModel

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "saved_model.keras")
SCALER_PATH = os.path.join("model", "scaler.joblib")

risk_model = None
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    try:
        risk_model = RiskModel(MODEL_PATH, SCALER_PATH, timesteps=60)
    except Exception as e:
        print("Failed to load model, will run without predictions:", e)
        risk_model = None
else:
    print("Model artifacts not found. Train first via model/train.py")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

def risk_bucket(p: float):
    if p < 0.02:
        return "Low"
    elif p < 0.10:
        return "Medium"
    return "High"

@app.route("/predict", methods=["POST"])
def predict():
    features = {
        "weather_severity": float(request.form.get("weather_severity", 0.2)),
        "visibility_km": float(request.form.get("visibility_km", 8.0)),
        "wind_speed_knots": float(request.form.get("wind_speed_knots", 10.0)),
        "departure_congestion": float(request.form.get("departure_congestion", 0.3)),
        "aircraft_age_years": float(request.form.get("aircraft_age_years", 12.0)),
        "maintenance_score": float(request.form.get("maintenance_score", 0.8)),
        "pilot_hours": float(request.form.get("pilot_hours", 3500)),
        "runway_condition": float(request.form.get("runway_condition", 0.8)),
    }

    prob = None
    bucket = "N/A"
    msg = ""
    if risk_model is not None:
        try:
            prob = risk_model.predict_proba(features)
            bucket = risk_bucket(prob)
        except Exception as e:
            msg = f"Prediction failed: {e}"
    else:
        msg = "Model not loaded. Train the model first (see README)."

    return render_template("result.html", prob=prob, bucket=bucket, msg=msg, features=features)

if __name__ == "__main__":
    app.run(debug=True)

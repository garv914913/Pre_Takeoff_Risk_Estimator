import numpy as np
from joblib import load
from typing import Dict, Any

# Lazy import TF only when used in Flask runtime
import tensorflow as tf

class RiskModel:
    def __init__(self, model_path: str, scaler_path: str, timesteps: int = 60):
        self.model = tf.keras.models.load_model(model_path)
        self.scaler = load(scaler_path)
        self.timesteps = timesteps
        self.n_channels = 8

    def _make_sequence(self, features: Dict[str, float]) -> np.ndarray:
        # Time-varying channels: weather_severity, visibility_km, wind_speed_knots, departure_congestion
        # Static channels: aircraft_age_years, maintenance_score, pilot_hours, runway_condition
        w = float(features["weather_severity"])
        v = float(features["visibility_km"])
        ws = float(features["wind_speed_knots"])
        cong = float(features["departure_congestion"])
        age = float(features["aircraft_age_years"])
        maint = float(features["maintenance_score"])
        hours = float(features["pilot_hours"])
        runway = float(features["runway_condition"])

        rng = np.random.default_rng(123)
        series = np.zeros((self.timesteps, self.n_channels), dtype=np.float32)

        # mean-reverting walk for time-varying
        def walk(base, lo, hi, scale):
            x = np.empty(self.timesteps, dtype=np.float32)
            x[0] = base
            for t in range(1, self.timesteps):
                noise = rng.normal(0, scale)
                x[t] = x[t-1] + (base - x[t-1]) * 0.2 + noise
            return np.clip(x, lo, hi)

        series[:, 0] = walk(w, 0, 1, 0.03)
        series[:, 1] = walk(v, 0.1, 15.0, 0.2)
        series[:, 2] = walk(ws, 0, 70, 0.5)
        series[:, 3] = walk(cong, 0, 1, 0.03)
        series[:, 4] = age
        series[:, 5] = maint
        series[:, 6] = hours
        series[:, 7] = runway

        # scale using training scaler
        flat = series.reshape(self.timesteps, self.n_channels)
        flat = self.scaler.transform(flat)
        series = flat.reshape(1, self.timesteps, self.n_channels).astype(np.float32)
        return series

    def predict_proba(self, features: Dict[str, Any]) -> float:
        X = self._make_sequence(features)
        p = self.model.predict(X, verbose=0).ravel()[0]
        return float(p)

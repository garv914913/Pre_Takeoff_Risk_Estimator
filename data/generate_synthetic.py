import argparse
import numpy as np
import pandas as pd

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def make_dataset(n_samples=5000, timesteps=60, seed=42):
    rng = np.random.default_rng(seed)

    # Base static features per flight
    # All features are normalized-ish but not strictly bounded unless noted
    # We'll build a time series for weather & congestion around these bases.
    weather_severity = rng.beta(2, 5, size=(n_samples, 1))               # 0..1
    visibility_km = np.clip(rng.normal(7.0, 2.0, size=(n_samples, 1)), 0.1, 15.0)
    wind_speed_knots = np.clip(rng.lognormal(mean=2.0, sigma=0.4, size=(n_samples, 1)), 0, 70)
    aircraft_age_years = rng.uniform(0, 30, size=(n_samples, 1))
    maintenance_score = rng.beta(5, 2, size=(n_samples, 1))              # 0..1 (higher is better)
    pilot_hours = rng.uniform(200, 12000, size=(n_samples, 1))
    departure_congestion = rng.uniform(0, 1, size=(n_samples, 1))
    runway_condition = rng.beta(3, 3, size=(n_samples, 1))               # 0..1 (higher is better)

    static = np.concatenate([
        aircraft_age_years, maintenance_score, pilot_hours, runway_condition
    ], axis=1)  # 4 static channels

    # Time-varying channels: weather severity, visibility, wind speed, congestion
    tv_bases = np.concatenate([
        weather_severity, visibility_km, wind_speed_knots, departure_congestion
    ], axis=1)  # 4 time-varying channels

    # Build time series via mean-reverting random walk around base
    n_tv = tv_bases.shape[1]
    X_tv = np.zeros((n_samples, timesteps, n_tv), dtype=np.float32)
    for i in range(n_samples):
        for c in range(n_tv):
            base = tv_bases[i, c]
            series = np.empty(timesteps, dtype=np.float32)
            series[0] = base
            for t in range(1, timesteps):
                noise = rng.normal(0, 0.03 * (1 + abs(base)))
                series[t] = series[t-1] + (base - series[t-1]) * 0.2 + noise
            # Clip per-channel sensible ranges
            if c == 0:   # weather 0..1
                series = np.clip(series, 0, 1)
            elif c == 1: # visibility 0..15 km
                series = np.clip(series, 0.1, 15.0)
            elif c == 2: # wind 0..70 kt
                series = np.clip(series, 0, 70)
            elif c == 3: # congestion 0..1
                series = np.clip(series, 0, 1)
            X_tv[i, :, c] = series

    # Broadcast static to timesteps
    X_static = np.repeat(static[:, None, :].astype(np.float32), timesteps, axis=1)

    # Final tensor: [samples, timesteps, channels]
    X = np.concatenate([X_tv, X_static], axis=2)  # 8 channels

    # Risk score (nonlinear) — rare positives
    # Higher risk with worse weather, low visibility, high wind, high congestion,
    # old aircraft with low maintenance, low pilot hours, poor runway condition
    w = np.array([
        +2.2,      # weather severity (higher worse)
        -0.30,     # visibility (higher better -> negative weight)
        +0.06,     # wind speed
        +1.8,      # congestion
        +0.05,     # aircraft age
        -3.0,      # maintenance score (higher better)
        -0.00012,  # pilot hours (higher better)
        -2.0       # runway condition (higher better)
    ], dtype=np.float32)

    # Use last 10 seconds as most predictive
    X_tail = X[:, -10:, :]  # shape: [N, 10, 8]
    tail_mean = X_tail.mean(axis=1)  # [N, 8]

    # interactions
    interact = (
        0.9 * tail_mean[:, 0] * (1 - tail_mean[:, 1]/15.0) +    # bad weather & low visibility
        0.02 * tail_mean[:, 2] * tail_mean[:, 3] +              # wind * congestion
        0.5 * (tail_mean[:, 4]/30.0) * (1 - tail_mean[:, 5])    # old * poor maintenance
    )

    raw = tail_mean @ w + interact + np.random.default_rng().normal(0, 0.5, size=(n_samples,))
    p = sigmoid(raw - 4.5)  # shift to make class rare
    y = (p > np.quantile(p, 0.975)).astype(np.int32)  # ~2.5% positives

    return X.astype(np.float32), y.astype(np.int32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--timesteps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/train.npz")
    args = ap.parse_args()

    X, y = make_dataset(args.samples, args.timesteps, args.seed)
    np.savez_compressed(args.out, X=X, y=y)
    print(f"Saved {args.out} with X{X.shape}, y{y.shape}")

if __name__ == "__main__":
    main()

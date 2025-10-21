import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from joblib import dump
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(timesteps: int, n_channels: int) -> tf.keras.Model:
    m = models.Sequential([
        layers.Input(shape=(timesteps, n_channels)),
        layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["AUC", "Precision", "Recall"])
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/train.npz")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--outdir", type=str, default="model")
    args = ap.parse_args()

    npz = np.load(args.data)
    X = npz["X"].astype(np.float32)  # [N, T, C]
    y = npz["y"].astype(np.int32)

    N, T, C = X.shape
    # Fit scaler on flattened features (time-agnostic), then reshape back
    scaler = StandardScaler()
    X_flat = X.reshape(N*T, C)
    X_flat = scaler.fit_transform(X_flat)
    X_scaled = X_flat.reshape(N, T, C).astype(np.float32)

    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

    # Class weights for imbalance
    classes = np.unique(y)
    cw = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    class_weight = {int(k): float(v) for k, v in zip(classes, cw)}

    model = build_cnn(T, C)
    cb = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_auc", mode="max")
    ]

    hist = model.fit(
        Xtr, ytr,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=cb,
        class_weight=class_weight,
        verbose=2
    )

    # Eval
    pred = model.predict(Xte, batch_size=256).ravel()
    auc = roc_auc_score(yte, pred)
    print(f"Test ROC AUC: {auc:.4f}")
    print(classification_report(yte, (pred>0.5).astype(int)))

    # Save artifacts
    import os
    os.makedirs(args.outdir, exist_ok=True)
    model.save(os.path.join(args.outdir, "saved_model.keras"))
    dump(scaler, os.path.join(args.outdir, "scaler.joblib"))
    print(f"Saved model to {args.outdir}/saved_model.keras and scaler to {args.outdir}/scaler.joblib")

if __name__ == "__main__":
    main()
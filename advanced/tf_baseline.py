"""TensorFlow baseline price-prediction model (advanced level).

Optional dependency: pip install tensorflow
Run: python -m advanced.tf_baseline
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PATH, TARGET
from src.features import fit_encoders, encode


def main(epochs: int = 30):
    import tensorflow as tf   # imported lazily so the rest of the project works without it

    df = pd.read_csv(DATA_PATH)
    X = encode(df, fit_encoders(df))
    y = df[TARGET].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_tr.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mae")
    model.fit(X_tr, y_tr, validation_split=0.1, epochs=epochs, batch_size=128, verbose=2)
    print("TensorFlow baseline test MAE:", model.evaluate(X_te, y_te, verbose=0))
    model.save(DATA_PATH.parent.parent / "models" / "tf_baseline.keras")


if __name__ == "__main__":
    main()

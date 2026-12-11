"""Train Random Forest (basic) and XGBoost (intermediate) and compare MAE."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, RF_MODEL_PATH, XGB_MODEL_PATH, TARGET
from .data_generator import generate
from .features import fit_encoders, encode


def main():
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        generate().to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)

    encoders = fit_encoders(df)
    X = encode(df, encoders)
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)

    results = [("RandomForest", rf_pred)]
    joblib.dump(rf, RF_MODEL_PATH)

    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                           subsample=0.9, colsample_bytree=0.9, random_state=42)
        xgb.fit(X_tr, y_tr)
        results.append(("XGBoost", xgb.predict(X_te)))
        joblib.dump(xgb, XGB_MODEL_PATH)
    except ImportError:
        print("xgboost not installed - only Random Forest trained (pip install xgboost)")

    for name, pred in results:
        mae = mean_absolute_error(y_te, pred)
        flag = "OK" if mae < 8 else "above target"
        print(f"{name:13s} MAE={mae:.3f} ({flag}, target < 8)  R2={r2_score(y_te, pred):.4f}")
    print("Models saved to /models")


if __name__ == "__main__":
    main()

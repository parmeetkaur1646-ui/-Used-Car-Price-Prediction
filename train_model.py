"""
train_model.py
Run this ONCE (and again whenever you change the dataset):
    python train_model.py

It trains two regression models, compares them with R2, MAE and RMSE,
and saves the better one to models/car_price_model.pkl.
The scores are saved to models/metrics.json and shown on the website.
"""
import json
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from data_utils import (load_dataset, add_features, CATEGORY_COLUMNS,
                        NUMBER_COLUMNS, FEATURE_COLUMNS, MODEL_PATH, METRICS_PATH)

# ---------- 1. Load and clean the data ----------
try:
    df = load_dataset()
except FileNotFoundError:
    print("ERROR: no dataset found.")
    print("Put your used car CSV file in the 'dataset' folder (used_cars.csv or car_data.csv)")
    raise SystemExit(1)

# Remove extreme outliers (top 1% prices and kilometers)
df = df[(df["price"] <= df["price"].quantile(0.99)) &
        (df["km_driven"] <= df["km_driven"].quantile(0.99))]
df = add_features(df)
print("Rows used for training:", len(df))

X = df[FEATURE_COLUMNS]
y = df["price"]

# ---------- 2. Split BEFORE fitting (no data leakage) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ---------- 3. Preprocessing: text columns -> numbers ----------
# handle_unknown="ignore" means a new brand/model will not crash the app
preprocess = ColumnTransformer([
    ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
    ("numbers", "passthrough", NUMBER_COLUMNS),
])

candidates = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
}

# ---------- 4. Train and evaluate each model ----------
results = []
best_name, best_pipeline, best_r2 = None, None, -999

for name, algorithm in candidates.items():
    pipeline = Pipeline([("preprocess", preprocess), ("model", algorithm)])
    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    row = {
        "model": name,
        "train_r2": round(float(r2_score(y_train, train_pred)), 3),
        "test_r2": round(float(r2_score(y_test, test_pred)), 3),
        "test_mae": round(float(mean_absolute_error(y_test, test_pred))),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, test_pred)))),
    }
    results.append(row)
    print(row)

    if row["test_r2"] > best_r2:
        best_name, best_pipeline, best_r2 = name, pipeline, row["test_r2"]

# ---------- 5. Save the best model and the scores ----------
joblib.dump(best_pipeline, MODEL_PATH)
with open(METRICS_PATH, "w") as f:
    json.dump({
        "best_model": best_name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "results": results,
    }, f, indent=2)

print("Best model:", best_name)
print("Saved to:", MODEL_PATH)

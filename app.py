"""
app.py  -  Flask backend for the Used Car Price Prediction website.
Run with:   python app.py      then open http://localhost:8501
"""
import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

from data_utils import (load_dataset, add_features, format_price, FEATURE_COLUMNS,
                        MODEL_PATH, METRICS_PATH)

app = Flask(__name__)

NOT_READY = ("Information not available yet. Put the car CSV in the dataset "
             "folder and run train_model.py.")

# ---------- Load the dataset and the trained model once, at startup ----------
try:
    cars = load_dataset()
except (FileNotFoundError, ValueError) as error:
    print("Dataset problem:", error)
    cars = None

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

metrics = None
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH) as f:
        metrics = json.load(f)


# ---------- Pages ----------
@app.route("/")
def index():
    return render_template("index.html", active="predict")


@app.route("/dataset")
def dataset_page():
    stats = None
    if cars is not None:
        stats = {"records": len(cars), "brands": cars["brand"].nunique()}
    return render_template("dataset.html", active="dataset", stats=stats,
                           model_loaded=model is not None,
                           model_file=os.path.basename(MODEL_PATH),
                           metrics=metrics)


@app.route("/about")
def about():
    return render_template("about.html", active="about")


# ---------- API: dropdown options ----------
@app.route("/api/options")
def api_options():
    if cars is None:
        return jsonify({"error": NOT_READY}), 503
    return jsonify({
        "brands": sorted(cars["brand"].unique().tolist()),
        "years": list(range(int(cars["year"].max()), int(cars["year"].min()) - 1, -1)),
        "fuels": sorted(cars["fuel"].unique().tolist()),
        "transmissions": sorted(cars["transmission"].unique().tolist()),
        "accidents": sorted(cars["accident"].unique().tolist()),
    })


@app.route("/api/brands")
def api_brands():
    if cars is None:
        return jsonify({"error": NOT_READY}), 503
    return jsonify(sorted(cars["brand"].unique().tolist()))


@app.route("/api/models/<brand>")
def api_models(brand):
    if cars is None:
        return jsonify({"error": NOT_READY}), 503
    names = cars[cars["brand"] == brand]["model"].unique().tolist()
    if not names:
        return jsonify({"error": "Brand not found"}), 404
    return jsonify(sorted(names))


# ---------- API: prediction ----------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if model is None or cars is None:
        return jsonify({"error": NOT_READY}), 503

    data = request.get_json(silent=True) or {}

    # 1. All fields must be filled
    fields = ["brand", "model", "year", "km_driven", "fuel", "transmission", "accident"]
    for field in fields:
        if str(data.get(field, "")).strip() == "":
            return jsonify({"error": "Please fill all fields before making a prediction!"}), 400

    # 2. Numbers must be valid
    try:
        year = int(data["year"])
        km_driven = int(float(data["km_driven"]))
    except (ValueError, TypeError):
        return jsonify({"error": "Year and kilometers driven must be numbers."}), 400

    if km_driven < 0 or km_driven > 1000000:
        return jsonify({"error": "Kilometers driven must be between 0 and 1,000,000."}), 400
    if year < int(cars["year"].min()) or year > int(cars["year"].max()):
        return jsonify({"error": "Manufacturing year must be between %d and %d."
                        % (cars["year"].min(), cars["year"].max())}), 400

    # 3. Text values must exist in the dataset
    brand, car_model = data["brand"], data["model"]
    if not ((cars["brand"] == brand) & (cars["model"] == car_model)).any():
        return jsonify({"error": "This brand and model combination is not in the dataset."}), 400
    for field, column in [("fuel", "fuel"), ("transmission", "transmission"), ("accident", "accident")]:
        if data[field] not in set(cars[column]):
            return jsonify({"error": "Invalid value for " + field + "."}), 400

    # 4. Build one row exactly like the training data and predict
    try:
        row = pd.DataFrame([{
            "brand": brand, "model": car_model, "year": year,
            "km_driven": km_driven, "fuel": data["fuel"],
            "transmission": data["transmission"], "accident": data["accident"],
        }])
        row = add_features(row)[FEATURE_COLUMNS]
        price = max(0, float(model.predict(row)[0]))
    except Exception as error:
        print("Prediction error:", error)
        return jsonify({"error": "Something went wrong while predicting. Try again."}), 500

    return jsonify({"price": round(price), "price_text": format_price(price)})


# ---------- API: dataset table (search + pages) ----------
@app.route("/api/dataset")
def api_dataset():
    if cars is None:
        return jsonify({"error": NOT_READY}), 503

    search = request.args.get("q", "").strip().lower()
    page = max(1, request.args.get("page", 1, type=int))
    per_page = 10

    table = cars
    if search:
        text = (cars["brand"] + " " + cars["model"] + " " + cars["fuel"] + " " +
                cars["transmission"] + " " + cars["accident"]).str.lower()
        table = cars[text.str.contains(search, regex=False)]

    total = len(table)
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, total_pages)
    part = table.iloc[(page - 1) * per_page: page * per_page]

    columns = ["brand", "model", "year", "km_driven", "fuel",
               "transmission", "accident", "price"]
    return jsonify({
        "rows": part[columns].values.tolist(),
        "total": total, "page": page, "total_pages": total_pages,
    })


if __name__ == "__main__":
    # Port 8501 matches the screenshots in the project report
    app.run(host="127.0.0.1", port=8501, debug=True)

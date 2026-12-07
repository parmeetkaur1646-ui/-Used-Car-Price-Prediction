"""
data_utils.py
Small helper functions shared by train_model.py and app.py.
Keeping them in one file means training and prediction always
prepare the data in exactly the same way.
"""
import os
import re
import pandas as pd

# ---------- File locations ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Use car_data.csv if it exists, otherwise the bundled used_cars.csv
_DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DATASET_PATH = os.path.join(_DATASET_DIR, "car_data.csv")
if not os.path.exists(DATASET_PATH):
    DATASET_PATH = os.path.join(_DATASET_DIR, "used_cars.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "car_price_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")

# Car age = REFERENCE_YEAR - manufacturing year (you can change this number)
REFERENCE_YEAR = 2026

# Brands that are written with two words in the dataset
TWO_WORD_BRANDS = ["Land Rover", "Aston Martin", "Alfa Romeo"]

MILES_TO_KM = 1.60934

# The columns the model uses (same order in training and prediction)
CATEGORY_COLUMNS = ["brand", "model", "fuel", "transmission", "accident"]
NUMBER_COLUMNS = ["car_age", "km_driven"]
FEATURE_COLUMNS = CATEGORY_COLUMNS + NUMBER_COLUMNS


def split_name(full_name):
    """'Maruti Swift Dzire VDI' -> ('Maruti', 'Swift')"""
    full_name = str(full_name).strip()
    for brand in TWO_WORD_BRANDS:
        if full_name.lower().startswith(brand.lower() + " "):
            rest = full_name[len(brand):].split()
            return brand, (rest[0] if rest else "Unknown")
    words = full_name.split()
    brand = words[0] if words else "Unknown"
    model = words[1] if len(words) > 1 else "Unknown"
    return brand, model


def clean_transmission(value):
    """Many different spellings -> Automatic / Manual / CVT / Dual-Clutch (or None)."""
    t = str(value).lower()
    if "dual" in t or "dct" in t or "pdk" in t or "s tronic" in t:
        return "Dual-Clutch"
    if "cvt" in t or "variable" in t:
        return "CVT"
    if "a/t" in t or "automatic" in t or "auto" in t or re.search(r"\bat\b", t) \
            or "single-speed" in t:
        return "Automatic"
    if "m/t" in t or "manual" in t or re.search(r"\bmt\b", t):
        return "Manual"
    return None          # '-', 'F', '2', 'SCHEDULED FOR OR IN PRODUCTION', ...


def fix_brand_model(brand, model):
    """('Land', 'Rover LR4 HSE') -> ('Land Rover', 'LR4 HSE')"""
    for full in TWO_WORD_BRANDS:
        first, second = full.split()
        if brand == first and model.split()[:1] == [second]:
            return full, model[len(second):].strip() or "Unknown"
    return brand, model


def to_number(series):
    """'51,000 mi.' / '$10,300' -> 51000 / 10300"""
    cleaned = series.astype(str).str.replace(r"[^0-9.]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def load_dataset():
    """
    Read the CSV and return a clean DataFrame with columns:
    brand, model, year, km_driven, fuel, transmission, accident, price
    Works with the bundled used_cars.csv (model_year, milage, fuel_type, accident, price)
    and with simple files that already have year, km_driven, fuel, price columns.
    Raises FileNotFoundError if the CSV is not there yet.
    """
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError("dataset/car_data.csv (or used_cars.csv) not found")

    df = pd.read_csv(DATASET_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    # This kind of CSV stores distance in miles ("51,000 mi."); convert to km below
    miles = "milage" in df.columns or "mileage" in df.columns

    # Accept a few common column names
    df = df.rename(columns={
        "selling_price": "price",
        "kms_driven": "km_driven",
        "milage": "km_driven",
        "mileage": "km_driven",
        "model_year": "year",
        "company": "brand",
        "fuel_type": "fuel",
        "owner": "accident",
    })
    # If the file only has a combined "name" column, split it
    if "brand" not in df.columns or "model" not in df.columns:
        if "name" not in df.columns:
            raise ValueError("CSV needs a 'name' column or 'brand' and 'model' columns")
        names = df["name"].apply(split_name)
        df["brand"] = [n[0] for n in names]
        df["model"] = [n[1] for n in names]

    if "accident" not in df.columns:
        df["accident"] = "Not reported"

    needed = ["brand", "model", "year", "km_driven", "fuel",
              "transmission", "accident", "price"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing columns: " + ", ".join(missing))

    df = df[needed].copy()

    # Clean text columns
    for col in ["brand", "model", "fuel", "transmission", "accident"]:
        df[col] = df[col].astype(str).str.strip()

    # Join split brand names ("Land" + "Rover ...")
    fixed = [fix_brand_model(b, m) for b, m in zip(df["brand"], df["model"])]
    df["brand"] = [f[0] for f in fixed]
    df["model"] = [f[1] for f in fixed]

    # Placeholder values -> missing, so those rows are dropped below
    df["fuel"] = df["fuel"].replace({"–": None, "-": None, "not supported": None, "nan": None})
    df["accident"] = df["accident"].replace({"nan": None})
    df["transmission"] = df["transmission"].apply(clean_transmission)

    # Clean number columns ("51,000 mi." and "$10,300" are text in the CSV)
    df["km_driven"] = to_number(df["km_driven"])
    if miles:
        df["km_driven"] = df["km_driven"] * MILES_TO_KM
    df["price"] = to_number(df["price"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    df = df.dropna()
    df = df.drop_duplicates()
    df = df[(df["price"] > 0) & (df["km_driven"] >= 0)]
    df["year"] = df["year"].astype(int)
    df["km_driven"] = df["km_driven"].round().astype(int)
    df["price"] = df["price"].round().astype(int)
    return df.reset_index(drop=True)


def add_features(df):
    """Add the car_age column used by the model."""
    df = df.copy()
    df["car_age"] = REFERENCE_YEAR - df["year"]
    return df


def format_price(amount):
    """38005 -> '$ 38,005'"""
    return "$ {:,}".format(int(round(amount)))

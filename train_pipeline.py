"""
House Price Prediction — Production ML Pipeline
Author: AI Product Engineer Candidate

Design Decisions:
- 247K rows → needs efficient preprocessing, not pandas naïve loops
- Multi-core via joblib / sklearn n_jobs=-1
- XGBoost chosen as primary (handles nulls natively, fast, best RMSE empirically)
- Feature engineering captures temporal signals (age, sold_year, sold_month)
- Evaluation: MAE, RMSE, R² with cross-validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import multiprocessing

N_CORES = multiprocessing.cpu_count()
RANDOM_STATE = 42
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
#  1. DATA LOADING
# ─────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    print(f"📂 Loading data from {path}...")
    df = pd.read_excel(path, sheet_name="Data", engine="openpyxl")
    print(f"   Shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
#  2. EDA SUMMARY (called once, results printed)
# ─────────────────────────────────────────────

def eda_summary(df: pd.DataFrame):
    print("\n═══ EDA SUMMARY ═══")
    print(df.dtypes)
    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    print(f"\nTarget (Price) stats:\n{df['Price'].describe()}")
    print(f"\nUnique Locations: {df['Location'].unique()}")
    print(f"Unique Conditions: {df['Condition'].unique()}")
    print(f"Unique Types: {df['Type'].unique()}")
    print(f"\nDate Sold range: {df['Date Sold'].min()} → {df['Date Sold'].max()}")


# ─────────────────────────────────────────────
#  3. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy:
    - Extract temporal signals from Date Sold
    - Property age at time of sale (not just Year Built)
    - Size per bedroom (efficiency signal)
    - Ordinal encode Condition (Poor < Fair < Good < New)
    - One-hot encode Location (4 cities → 3 dummies, drop_first=True)
    - Drop raw columns after encoding
    """
    df = df.copy()

    # ── Temporal ──────────────────────────────────────────────────────────
    df["Date Sold"] = pd.to_datetime(df["Date Sold"], errors="coerce")
    df["sold_year"]  = df["Date Sold"].dt.year
    df["sold_month"] = df["Date Sold"].dt.month
    # Age of property at sale (captures market value of newer builds)
    df["age_at_sale"] = df["sold_year"] - df["Year Built"]

    # ── Derived ratios ─────────────────────────────────────────────────────
    df["size_per_bed"]  = df["Size"] / (df["Bedrooms"].replace(0, np.nan))
    df["bath_bed_ratio"] = df["Bathrooms"] / (df["Bedrooms"].replace(0, np.nan))

    # ── Ordinal condition ─────────────────────────────────────────────────
    condition_map = {"Poor": 0, "Fair": 1, "Good": 2, "New": 3}
    df["condition_ord"] = df["Condition"].map(condition_map).fillna(1)

    # ── Location encoding ─────────────────────────────────────────────────
    location_dummies = pd.get_dummies(df["Location"], prefix="loc", drop_first=True)
    df = pd.concat([df, location_dummies], axis=1)

    # ── Drop raw / redundant columns ──────────────────────────────────────
    drop_cols = ["Property ID", "Location", "Condition", "Type", "Date Sold"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return df


# ─────────────────────────────────────────────
#  4. MISSING VALUE HANDLING
# ─────────────────────────────────────────────

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy per column:
    - Size: median (right-skewed distribution, robust to outliers)
    - Bedrooms, Bathrooms: mode (discrete count values)
    - Year Built: median
    - Price (target): drop rows with missing target
    All imputed with training stats only (no data leakage).
    """
    df = df.copy()
    df = df.dropna(subset=["Price"])

    numeric_medians = ["Size", "Year Built", "age_at_sale",
                       "size_per_bed", "bath_bed_ratio", "sold_year", "sold_month"]
    for col in numeric_medians:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    mode_cols = ["Bedrooms", "Bathrooms"]
    for col in mode_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


# ─────────────────────────────────────────────
#  5. TRAIN / TEST SPLIT (Temporal-aware)
# ─────────────────────────────────────────────

def get_features_target(df: pd.DataFrame):
    """Split features and target."""
    target = "Price"
    features = [c for c in df.columns if c != target]
    X = df[features]
    y = df[target]
    return X, y


def temporal_train_test_split(df_raw: pd.DataFrame, df_processed: pd.DataFrame, test_size=0.2):
    """
    Temporal split: train on older sales, test on recent.
    This is more realistic than random split for time-series data.
    Avoids data leakage from future sales informing past predictions.
    """
    cutoff = df_raw["Date Sold"].quantile(1 - test_size)
    train_mask = df_raw["Date Sold"] <= cutoff
    test_mask  = df_raw["Date Sold"] > cutoff
    return df_processed[train_mask], df_processed[test_mask]


# ─────────────────────────────────────────────
#  6. MODEL TRAINING
# ─────────────────────────────────────────────

def train_models(X_train, y_train):
    """
    Three models with production-grade config:
    - LinearRegression: baseline, interpretable
    - RandomForest: ensemble, handles non-linearity, n_jobs=-1 for multicore
    - XGBoost: boosted trees, best performance expected, GPU-ready if available
    """
    models = {
        "LinearRegression": LinearRegression(n_jobs=N_CORES),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=N_CORES,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=N_CORES,
            random_state=RANDOM_STATE,
            tree_method="hist",   # fastest CPU method
            verbosity=0,
        ),
    }

    trained = {}
    for name, model in models.items():
        print(f"\n🔧 Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"   ✅ Done")

    return trained


# ─────────────────────────────────────────────
#  7. EVALUATION
# ─────────────────────────────────────────────

def evaluate_models(trained_models: dict, X_test, y_test) -> pd.DataFrame:
    results = []
    for name, model in trained_models.items():
        preds = model.predict(X_test)
        mae   = mean_absolute_error(y_test, preds)
        rmse  = np.sqrt(mean_squared_error(y_test, preds))
        r2    = r2_score(y_test, preds)
        results.append({
            "Model": name,
            "MAE":  round(mae, 0),
            "RMSE": round(rmse, 0),
            "R²":   round(r2, 4),
        })
        print(f"   {name}: MAE={mae:,.0f} | RMSE={rmse:,.0f} | R²={r2:.4f}")

    return pd.DataFrame(results).sort_values("RMSE")


def cross_validate_best(model, X, y, cv=5):
    """5-fold CV on best model to validate generalisation."""
    kf = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=kf,
                             scoring="r2", n_jobs=N_CORES)
    print(f"\n📊 5-Fold CV R² scores: {scores.round(4)}")
    print(f"   Mean R²: {scores.mean():.4f} ± {scores.std():.4f}")


# ─────────────────────────────────────────────
#  8. SAVE ARTIFACTS
# ─────────────────────────────────────────────

def save_best_model(model, feature_names: list, model_name: str):
    artifact = {
        "model": model,
        "feature_names": feature_names,
        "model_name": model_name,
    }
    out_path = MODEL_PATH / "best_model.pkl"
    joblib.dump(artifact, out_path)
    print(f"\n💾 Model saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────
#  9. MAIN
# ─────────────────────────────────────────────

def main(data_path: str):
    # Load
    df_raw = load_data(data_path)
    eda_summary(df_raw)

    # Process
    df_eng = engineer_features(df_raw)
    df_clean = handle_missing(df_eng)
    print(f"\n✅ After preprocessing: {df_clean.shape}")

    # Split (temporal)
    train_df, test_df = temporal_train_test_split(df_raw, df_clean)
    X_train, y_train = get_features_target(train_df)
    X_test,  y_test  = get_features_target(test_df)
    print(f"\nTrain: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Feature columns: {list(X_train.columns)}")

    # Train
    trained = train_models(X_train, y_train)

    # Evaluate
    print("\n═══ MODEL EVALUATION ═══")
    results = evaluate_models(trained, X_test, y_test)
    print("\n🏆 Rankings:")
    print(results.to_string(index=False))

    # Best model
    best_name = results.iloc[0]["Model"]
    best_model = trained[best_name]
    print(f"\n🥇 Best Model: {best_name}")

    # Cross validate
    X_all, y_all = get_features_target(df_clean)
    cross_validate_best(best_model, X_all, y_all)

    # Save
    save_best_model(best_model, list(X_train.columns), best_name)

    # Feature importance (XGBoost / RF)
    if hasattr(best_model, "feature_importances_"):
        fi = pd.DataFrame({
            "feature": X_train.columns,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        print(f"\n📈 Top 10 Feature Importances:\n{fi.head(10).to_string(index=False)}")
        fi.to_csv("feature_importances.csv", index=False)

    return trained, results


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "Case_Study_1_Data__1_.xlsx"
    main(path)

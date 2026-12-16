import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from lightgbm import LGBMRegressor

def train_and_evaluate():
    df = pd.read_csv("data/processed/nepal_housing_clean.csv")
    print(f"Loaded {len(df)} records across {df['district'].nunique()} districts.")

    # Define features and target
    target = "price_lakhs"
    high_card_cats = ["district", "municipality"]
    low_card_cats = ["ecological_belt", "facing"]
    num_features = [
        "city_tier", "latitude", "longitude", "area_sqft", "bedrooms",
        "bathrooms", "floors", "parking", "road_width_ft", "is_pitched_road",
        "facing_score", "house_age_years", "dist_to_hub_km",
        "sqft_per_bedroom", "commercial_index"
    ]

    X = df[high_card_cats + low_card_cats + num_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Preprocessing pipeline (handles unseen/rare towns safely via smoothed TargetEncoder)
    preprocessor = ColumnTransformer(
        transformers=[
            ("high_card", TargetEncoder(smooth="auto", random_state=42), high_card_cats),
            ("low_card", OneHotEncoder(handle_unknown="ignore"), low_card_cats),
            ("num", StandardScaler(), num_features),
        ]
    )

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
    }

    best_model = None
    best_r2 = -np.inf
    best_name = ""

    print("\n--- Model Evaluation Results ---")
    for name, regressor in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", regressor)
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name:15} | R2: {r2:.4f} | MAE: {mae:.2f} Lakhs | RMSE: {rmse:.2f} Lakhs")

        if r2 > best_r2:
            best_r2 = r2
            best_model = pipe
            best_name = name

    os.makedirs("backend/models", exist_ok=True)
    model_path = "backend/models/nepal_house_pipeline.joblib"
    joblib.dump(best_model, model_path)
    print(f"\nSaved best model ({best_name}) to {model_path}")

    # Quick sanity check across diverse Nepali cities
    sample_queries = df[df["municipality"].str.contains(
        "Kathmandu|Butwal|Siddharthanagar|Inaruwa|Ilam|Thuli Bheri|Kawasoti",
        case=False, na=False
    )].drop_duplicates("municipality").head(7)

    sample_preds = best_model.predict(sample_queries[high_card_cats + low_card_cats + num_features])
    print("\n--- Sample City Predictions (NPR Lakhs) ---")
    for (_, row), pred in zip(sample_queries.iterrows(), sample_preds):
        print(f"{row['municipality']:22} ({row['district']:15}) | Area: {row['area_sqft']:6.0f} sqft | Actual: {row['price_lakhs']:6.1f} | Pred: {pred:6.1f}")

if __name__ == "__main__":
    train_and_evaluate()
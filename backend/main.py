import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import math
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Nepal House Price Predictor API", version="1.0.0")

# Allow frontend (React / HTML) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained ML pipeline and master geo data
MODEL_PATH = "backend/models/nepal_house_pipeline.joblib"
GEO_PATH = "data/raw/nepal_cities_master.csv"

model = joblib.load(MODEL_PATH)
geo_df = pd.read_csv(GEO_PATH).fillna("UNKNOWN")

STRATEGIC_HUBS = [
    ("TIA_Kathmandu", 27.6966, 85.3591),
    ("Pokhara_Intl_Airport", 28.1916, 84.0149),
    ("Gautam_Buddha_Airport_Bhairahawa", 27.5057, 83.4163),
    ("Sunauli_Border", 27.4706, 83.4497),
    ("Butwal_Highway_Junction", 27.7006, 83.4484),
    ("Jogbani_Biratnagar_Border", 26.4184, 87.2736),
    ("Kakarbhitta_Border", 26.6491, 88.1645),
    ("Birgunj_Dry_Port", 27.0011, 84.8672),
    ("Hetauda_Highway_Hub", 27.4287, 85.0322),
    ("Mahendranagar_Gaddachauki_Border", 28.9873, 80.1325),
    ("Nepalgunj_Jamunaha_Border", 28.0069, 81.6177),
    ("Birendranagar_Surkhet_Hub", 28.5983, 81.6334),
]

FACING_SCORES = {
    "East": 1.0, "South-East": 0.95, "South": 0.85, "North-East": 0.80,
    "West": 0.70, "North": 0.65, "South-West": 0.60, "North-West": 0.55,
}

UNIT_TO_SQFT = {
    "sqft": 1.0,
    "aana": 342.25,
    "ropani": 5476.0,
    "kattha": 3645.0,
    "dhur": 182.25,
    "bigha": 72900.0,
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

class HousePredictionRequest(BaseModel):
    municipality: str = Field(..., example="Butwal Sub-Metropolitian City")
    area_value: float = Field(..., gt=0, example=10.0)
    area_unit: str = Field(default="aana", example="aana")
    bedrooms: int = Field(..., ge=1, le=15, example=4)
    bathrooms: int = Field(..., ge=1, le=15, example=3)
    floors: float = Field(..., ge=1.0, le=10.0, example=2.5)
    parking: int = Field(default=1, ge=0, le=10)
    road_width_ft: int = Field(default=16, ge=4, le=100)
    is_pitched_road: int = Field(default=1, ge=0, le=1)
    facing: str = Field(default="East")
    house_age_years: int = Field(default=2, ge=0, le=80)
    asking_price_lakhs: float | None = Field(default=None, description="Optional asking price to evaluate deal quality")

@app.get("/locations")
def get_locations():
    """Returns all municipalities with their district, ecological belt, and tier."""
    records = geo_df[["district", "municipality", "ecological_belt", "city_tier"]].to_dict(orient="records")
    return {"total": len(records), "locations": records}

@app.post("/predict")
def predict_price(req: HousePredictionRequest):
    match = geo_df[geo_df["municipality"].str.lower() == req.municipality.strip().lower()]
    if match.empty:
        match = geo_df[geo_df["municipality"].str.contains(req.municipality.strip(), case=False, na=False)]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Municipality '{req.municipality}' not found.")

    loc = match.iloc[0]
    multiplier = UNIT_TO_SQFT.get(req.area_unit.lower(), 1.0)
    area_sqft = round(req.area_value * multiplier, 2)

    lat, lon = float(loc["latitude"]), float(loc["longitude"])
    dist_hub = round(min(haversine_km(lat, lon, h_lat, h_lon) for _, h_lat, h_lon in STRATEGIC_HUBS), 2)
    facing_score = FACING_SCORES.get(req.facing, 0.80)
    sqft_per_bed = round(area_sqft / req.bedrooms, 2)
    commercial_idx = round((req.floors * 0.6) + (req.parking * 0.4) + (req.is_pitched_road * 0.5), 2)

    features_df = pd.DataFrame([{
        "district": loc["district"],
        "municipality": loc["municipality"],
        "ecological_belt": loc["ecological_belt"],
        "facing": req.facing if req.facing in FACING_SCORES else "East",
        "city_tier": int(loc["city_tier"]),
        "latitude": lat,
        "longitude": lon,
        "area_sqft": area_sqft,
        "bedrooms": req.bedrooms,
        "bathrooms": req.bathrooms,
        "floors": req.floors,
        "parking": req.parking,
        "road_width_ft": req.road_width_ft,
        "is_pitched_road": req.is_pitched_road,
        "facing_score": facing_score,
        "house_age_years": req.house_age_years,
        "dist_to_hub_km": dist_hub,
        "sqft_per_bedroom": sqft_per_bed,
        "commercial_index": commercial_idx,
    }])

    pred_lakhs = float(model.predict(features_df)[0])
    pred_crores = round(pred_lakhs / 100.0, 2)

    # Deal Analyzer logic
    deal_status = "No asking price provided"
    if req.asking_price_lakhs and req.asking_price_lakhs > 0:
        diff_pct = ((req.asking_price_lakhs - pred_lakhs) / pred_lakhs) * 100
        if diff_pct <= -8:
            deal_status = f"Great Deal ({abs(diff_pct):.1f}% below estimated market value)"
        elif diff_pct >= 10:
            deal_status = f"Overpriced ({diff_pct:.1f}% above estimated market value)"
        else:
            deal_status = "Fair Market Price"

    return {
        "municipality": loc["municipality"],
        "district": loc["district"],
        "ecological_belt": loc["ecological_belt"],
        "computed_area_sqft": area_sqft,
        "dist_to_nearest_hub_km": dist_hub,
        "predicted_price_lakhs": round(pred_lakhs, 2),
        "predicted_price_crores": pred_crores,
        "deal_verdict": deal_status
    }
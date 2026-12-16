import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import math
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Form, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from backend.analyzers import analyze_property_photo, fetch_surroundings_and_hazards

app = FastAPI(title="GharMulya AI • Multimodal Nepal Property Valuator", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "backend/models/nepal_house_pipeline.joblib"
GEO_PATH = "data/raw/nepal_cities_master.csv"

model = joblib.load(MODEL_PATH)
geo_df = pd.read_csv(GEO_PATH).fillna("UNKNOWN")

STRATEGIC_HUBS = [
    ("TIA Kathmandu", 27.6966, 85.3591),
    ("Pokhara Intl Airport", 28.1916, 84.0149),
    ("Gautam Buddha Airport", 27.5057, 83.4163),
    ("Sunauli Border", 27.4706, 83.4497),
    ("Butwal Highway Hub", 27.7006, 83.4484),
    ("Jogbani Border", 26.4184, 87.2736),
    ("Kakarbhitta Border", 26.6491, 88.1645),
    ("Birgunj Dry Port", 27.0011, 84.8672),
    ("Hetauda Highway Hub", 27.4287, 85.0322),
    ("Mahendranagar Border", 28.9873, 80.1325),
    ("Nepalgunj Border", 28.0069, 81.6177),
    ("Birendranagar Hub", 28.5983, 81.6334),
]

FACING_SCORES = {
    "East": 1.0, "South-East": 0.96, "South": 0.90, "North-East": 0.88,
    "West": 0.82, "North": 0.78, "South-West": 0.76, "North-West": 0.74,
}

UNIT_TO_SQFT = {
    "sqft": 1.0, "aana": 342.25, "ropani": 5476.0,
    "kattha": 3645.0, "dhur": 182.25, "bigha": 72900.0,
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

@app.get("/api/locations")
def get_locations():
    records = geo_df[
        ["district", "municipality", "ecological_belt", "city_tier", "latitude", "longitude"]
    ].to_dict(orient="records")
    return {"total": len(records), "locations": records}

@app.post("/api/predict")
async def predict_price(
    municipality: str = Form(...),
    property_type: str = Form("house"),  # "house" or "land"
    area_value: float = Form(...),
    area_unit: str = Form("aana"),
    bedrooms: int = Form(4),
    bathrooms: int = Form(3),
    floors: float = Form(2.5),
    parking: int = Form(1),
    road_width_ft: int = Form(16),
    is_pitched_road: int = Form(1),
    facing: str = Form("East"),
    house_age_years: int = Form(2),
    manual_disaster_risk: str = Form("none"),  # "none", "river", "landslide", "high_voltage"
    custom_lat: float | None = Form(None),
    custom_lon: float | None = Form(None),
    asking_price_lakhs: float | None = Form(None),
    photo: UploadFile | None = File(None),
):
    match = geo_df[geo_df["municipality"].str.lower() == municipality.strip().lower()]
    if match.empty:
        match = geo_df[geo_df["municipality"].str.contains(municipality.strip(), case=False, na=False)]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Municipality '{municipality}' not found.")

    loc = match.iloc[0]
    area_sqft = round(area_value * UNIT_TO_SQFT.get(area_unit.lower(), 1.0), 2)

    lat = custom_lat if custom_lat is not None else float(loc["latitude"])
    lon = custom_lon if custom_lon is not None else float(loc["longitude"])

    nearest_hub_name, dist_hub = min(
        ((name, round(haversine_km(lat, lon, h_lat, h_lon), 2)) for name, h_lat, h_lon in STRATEGIC_HUBS),
        key=lambda x: x[1]
    )

    facing_score = FACING_SCORES.get(facing, 0.85)
    eff_floors = 0.0 if property_type == "land" else floors
    eff_beds = 1 if property_type == "land" else bedrooms
    eff_baths = 0 if property_type == "land" else bathrooms
    eff_age = 0 if property_type == "land" else house_age_years

    sqft_per_bed = round(area_sqft / eff_beds, 2)
    commercial_idx = round((eff_floors * 0.6) + (parking * 0.4) + (is_pitched_road * 0.5), 2)

    features_df = pd.DataFrame([{
        "district": loc["district"],
        "municipality": loc["municipality"],
        "ecological_belt": loc["ecological_belt"],
        "facing": facing if facing in FACING_SCORES else "East",
        "city_tier": int(loc["city_tier"]),
        "latitude": lat,
        "longitude": lon,
        "area_sqft": area_sqft,
        "bedrooms": eff_beds,
        "bathrooms": eff_baths,
        "floors": eff_floors if eff_floors > 0 else 1.0,
        "parking": parking,
        "road_width_ft": road_width_ft,
        "is_pitched_road": is_pitched_road,
        "facing_score": facing_score,
        "house_age_years": eff_age,
        "dist_to_hub_km": dist_hub,
        "sqft_per_bedroom": sqft_per_bed,
        "commercial_index": commercial_idx,
    }])

    base_pred_lakhs = float(model.predict(features_df)[0])

    # Subtract base structure value if user selected "Land Only"
    if property_type == "land":
        base_pred_lakhs = max(15.0, base_pred_lakhs - 32.0)

    # 1. Photo Condition Analysis (if image uploaded)
    photo_analysis = {
        "condition_label": "No photo uploaded (Default 1.00x)",
        "condition_multiplier": 1.0,
        "visual_notes": "Upload a photo of the house exterior or land plot for AI visual grading.",
    }
    if photo and photo.filename:
        img_bytes = await photo.read()
        if img_bytes:
            photo_analysis = analyze_property_photo(img_bytes, property_type)

    # 2. Live Surroundings (Hospitals, Schools, Markets) & River/Disaster Check
    surroundings = fetch_surroundings_and_hazards(lat, lon)

    # Combine automatic OSM hazards with user-reported disaster risk
    disaster_mult = surroundings["disaster_multiplier"]
    alerts = list(surroundings["hazard_alerts"])
    if manual_disaster_risk == "river":
        disaster_mult = min(disaster_mult, 0.85)
        alerts.append("User-flagged: River / Flood-prone zone (-15%)")
    elif manual_disaster_risk == "landslide":
        disaster_mult = min(disaster_mult, 0.80)
        alerts.append("User-flagged: Steep slope / Landslide zone (-20%)")
    elif manual_disaster_risk == "high_voltage":
        disaster_mult = min(disaster_mult, 0.90)
        alerts.append("User-flagged: High-tension line / ROW restriction (-10%)")

    # Final Adjusted Valuation
    final_lakhs = round(
        base_pred_lakhs
        * photo_analysis["condition_multiplier"]
        * surroundings["amenity_multiplier"]
        * disaster_mult,
        2,
    )
    final_crores = round(final_lakhs / 100.0, 2)
    rate_per_sqft = round((final_lakhs * 100000) / area_sqft, 0)

    deal_type = "neutral"
    deal_status = "Enter an asking price to analyze deal value"
    if asking_price_lakhs and asking_price_lakhs > 0:
        diff_pct = ((asking_price_lakhs - final_lakhs) / final_lakhs) * 100
        if diff_pct <= -8:
            deal_type = "great"
            deal_status = f"Great Deal • {abs(diff_pct):.1f}% below adjusted valuation"
        elif diff_pct >= 10:
            deal_type = "overpriced"
            deal_status = f"Overpriced • {diff_pct:.1f}% above adjusted valuation"
        else:
            deal_type = "fair"
            deal_status = f"Fair Market Price • Within {abs(diff_pct):.1f}% of valuation"

    return {
        "municipality": loc["municipality"],
        "district": loc["district"],
        "ecological_belt": loc["ecological_belt"],
        "property_type": property_type,
        "computed_area_sqft": area_sqft,
        "nearest_hub_name": nearest_hub_name,
        "dist_to_nearest_hub_km": dist_hub,
        "base_model_lakhs": round(base_pred_lakhs, 2),
        "predicted_price_lakhs": final_lakhs,
        "predicted_price_crores": final_crores,
        "rate_per_sqft_npr": rate_per_sqft,
        "photo_analysis": photo_analysis,
        "surroundings": {
            "hospitals": surroundings["hospitals_count"],
            "schools": surroundings["schools_count"],
            "markets": surroundings["markets_count"],
            "amenity_multiplier": surroundings["amenity_multiplier"],
            "hazard_alerts": alerts,
            "disaster_multiplier": disaster_mult,
        },
        "deal_type": deal_type,
        "deal_verdict": deal_status,
    }

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
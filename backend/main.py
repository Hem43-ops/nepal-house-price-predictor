import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import io
import math
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from PIL import Image
from fastapi import FastAPI, HTTPException, Form, File, UploadFile, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from backend.database import init_db, get_db, ValuationRecord
from backend.analyzers import analyze_property_photo, fetch_surroundings_and_hazards

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

IS_PROD = os.getenv("ENV") == "production"
app = FastAPI(
    title="GharMulya AI • Multimodal Nepal Property Valuator",
    version="3.0.0",
    lifespan=lifespan,
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
)

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Restricted CORS
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Security headers middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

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

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

async def validate_image(photo: UploadFile) -> bytes:
    if photo.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only JPEG, PNG, or WebP images are allowed.")
    data = await photo.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MB size limit.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    return data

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

@app.get("/api/history")
def get_history(db: Session = Depends(get_db)):
    rows = db.query(ValuationRecord).order_by(ValuationRecord.id.desc()).limit(10).all()
    return [
        {
            "municipality": r.municipality,
            "district": r.district,
            "property_type": r.property_type,
            "area_sqft": r.area_sqft,
            "predicted_price_lakhs": r.predicted_price_lakhs,
        }
        for r in rows
    ]

@app.post("/api/predict")
@limiter.limit("15/minute")
async def predict_price(
    request: Request,
    municipality: str = Form(...),
    property_type: str = Form("house"),
    area_value: float = Form(..., gt=0),
    area_unit: str = Form("aana"),
    bedrooms: int = Form(4, ge=1, le=20),
    bathrooms: int = Form(3, ge=1, le=20),
    floors: float = Form(2.5, ge=1.0, le=10.0),
    parking: int = Form(1, ge=0, le=15),
    road_width_ft: int = Form(16, ge=4, le=100),
    is_pitched_road: int = Form(1, ge=0, le=1),
    facing: str = Form("East"),
    house_age_years: int = Form(2, ge=0, le=80),
    manual_disaster_risk: str = Form("none"),
    custom_lat: float | None = Form(None),
    custom_lon: float | None = Form(None),
    asking_price_lakhs: float | None = Form(None),
    photo: UploadFile | None = File(None),
    db: Session = Depends(get_db),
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

    if property_type == "land":
        base_pred_lakhs = max(15.0, base_pred_lakhs - 32.0)

    photo_analysis = {
        "condition_label": "No photo uploaded (Default 1.00x)",
        "condition_multiplier": 1.0,
        "visual_notes": "Upload a photo of the house exterior or land plot for AI visual grading.",
    }
    if photo and photo.filename:
        img_bytes = await validate_image(photo)
        photo_analysis = analyze_property_photo(img_bytes, property_type)

    surroundings = fetch_surroundings_and_hazards(lat, lon)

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

    # Multiply multipliers instead of subtracting
    amenity_mult = surroundings.get("amenity_multiplier", 1.0)
    final_lakhs = round(
        base_pred_lakhs
        * photo_analysis.get("condition_multiplier", 1.0)
        * amenity_mult
        * disaster_mult,
        2,
    )
    final_crores = round(final_lakhs / 100.0, 2)
    rate_per_sqft = round((final_lakhs * 100000) / area_sqft, 0)

    # Save record to database
    record = ValuationRecord(
        district=loc["district"],
        municipality=loc["municipality"],
        property_type=property_type,
        area_sqft=area_sqft,
        bedrooms=eff_beds,
        floors=eff_floors,
        house_age_years=eff_age,
        condition_label=photo_analysis["condition_label"],
        hazard_alerts="; ".join(alerts) if alerts else "None",
        predicted_price_lakhs=final_lakhs,
        asking_price_lakhs=asking_price_lakhs,
    )
    db.add(record)
    db.commit()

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
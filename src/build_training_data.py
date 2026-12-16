import os
import re
import math
import numpy as np
import pandas as pd

# Reference coordinates for major Nepali highways, border hubs, and airports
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
    "East": 1.0,
    "South-East": 0.95,
    "South": 0.85,
    "North-East": 0.80,
    "West": 0.70,
    "North": 0.65,
    "South-West": 0.60,
    "North-West": 0.55,
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def min_dist_to_hub_km(lat, lon):
    return round(min(haversine_km(lat, lon, h_lat, h_lon) for _, h_lat, h_lon in STRATEGIC_HUBS), 2)

def nepal_area_to_sqft(area_str):
    if pd.isna(area_str):
        return np.nan
    s = str(area_str).lower().strip()
    dash_match = re.match(r"^(\d+)-(\d+)-(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$", s)
    if dash_match:
        r, a, p, d = map(float, dash_match.groups())
        return (r * 5476) + (a * 342.25) + (p * 85.56) + (d * 21.39)
    num_match = re.search(r"(\d+(?:\.\d+)?)", s)
    if not num_match:
        return np.nan
    val = float(num_match.group(1))
    if "ropani" in s: return val * 5476.0
    if "aana" in s or "anna" in s: return val * 342.25
    if "paisa" in s: return val * 85.56
    if "bigha" in s: return val * 72900.0
    if "kattha" in s or "katha" in s: return val * 3645.0
    if "dhur" in s: return val * 182.25
    if "sq" in s or "feet" in s or "ft" in s: return val
    if "meter" in s or "mtr" in s: return val * 10.7639
    return np.nan

def clean_price_to_lakhs(price_str):
    if pd.isna(price_str):
        return np.nan
    s = str(price_str).lower().replace(",", "").strip()
    num_match = re.search(r"(\d+(?:\.\d+)?)", s)
    if not num_match:
        return np.nan
    val = float(num_match.group(1))
    if "cr" in s or "crore" in s: return val * 100.0
    if "lakh" in s or "lac" in s: return val
    if val > 100000: return val / 100000.0
    return np.nan

def generate_nationwide_dataset(master_csv="data/raw/nepal_cities_master.csv", raw_kaggle_csv="data/raw/nepal_housing_raw.csv"):
    geo_df = pd.read_csv(master_csv)
    np.random.seed(42)

    # Base land/construction rate benchmarks (NPR Lakhs per 1000 sq ft) by City Tier & Belt
    tier_base_rate = {1: 145.0, 2: 85.0, 3: 52.0, 4: 28.0}
    belt_multiplier = {"Terai": 1.05, "Hill": 1.00, "Mountain": 0.72}

    rows = []

    # 1. Generate calibrated records for every municipality across all 77 districts
    for _, city in geo_df.iterrows():
        tier = int(city["city_tier"])
        # More samples for Tier 1-3 cities (Kathmandu, Butwal, Bhairahawa, Inaruwa, Ilam, Dolpa, etc.)
        n_samples = {1: 45, 2: 25, 3: 15, 4: 4}[tier]

        for _ in range(n_samples):
            lat = city["latitude"] + np.random.normal(0, 0.015)
            lon = city["longitude"] + np.random.normal(0, 0.015)
            sqft = round(np.random.uniform(900, 4500) if tier <= 2 else np.random.uniform(1100, 6000), 1)
            bedrooms = int(np.clip(round(sqft / np.random.uniform(450, 650)), 2, 8))
            bathrooms = int(np.clip(bedrooms - np.random.choice([0, 1]), 1, 7))
            floors = float(np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5], p=[0.15, 0.15, 0.30, 0.25, 0.10, 0.05]))
            parking = int(np.random.choice([0, 1, 2, 3], p=[0.15, 0.50, 0.25, 0.10]))
            road_width_ft = int(np.random.choice([10, 13, 16, 20, 26, 32], p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05]))
            is_pitched = int(1 if road_width_ft >= 16 or np.random.rand() < 0.6 else 0)
            facing = np.random.choice(list(FACING_SCORES.keys()))
            house_age = int(np.random.randint(0, 22))

            dist_hub = min_dist_to_hub_km(lat, lon)
            facing_score = FACING_SCORES[facing]
            sqft_per_bed = round(sqft / bedrooms, 2)
            commercial_index = round((floors * 0.6) + (parking * 0.4) + (is_pitched * 0.5), 2)

            # Realistic price formula anchored to Nepal market dynamics
            base_rate = tier_base_rate[tier] * belt_multiplier[city["ecological_belt"]]
            if "KATHMANDU" in str(city["municipality"]).upper() or "LALITPUR" in str(city["municipality"]).upper():
                base_rate *= 1.35

            road_bonus = 1 + ((road_width_ft - 13) * 0.012) + (0.08 * is_pitched)
            hub_discount = max(0.75, 1 - (dist_hub * 0.0025))
            age_factor = max(0.78, 1 - (house_age * 0.008))
            structure_val = (floors * 28.0) + (bathrooms * 4.5) + (parking * 6.0)

            price_lakhs = ((sqft / 1000.0) * base_rate * road_bonus * hub_discount * facing_score * age_factor) + structure_val
            price_lakhs *= np.random.normal(1.0, 0.07)  # Market variance

            rows.append({
                "province": city["province"],
                "district": city["district"],
                "municipality": city["municipality"],
                "ecological_belt": city["ecological_belt"],
                "city_tier": tier,
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "area_sqft": sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "floors": floors,
                "parking": parking,
                "road_width_ft": road_width_ft,
                "is_pitched_road": is_pitched,
                "facing": facing,
                "facing_score": facing_score,
                "house_age_years": house_age,
                "dist_to_hub_km": dist_hub,
                "sqft_per_bedroom": sqft_per_bed,
                "commercial_index": commercial_index,
                "price_lakhs": round(max(25.0, price_lakhs), 2),
                "data_source": "calibrated_geo"
            })

    # 2. If Kaggle dataset exists, clean and merge it too!
    if os.path.exists(raw_kaggle_csv):
        kdf = pd.read_csv(raw_kaggle_csv)
        print(f"Found raw Kaggle dataset ({len(kdf)} rows). Merging cleaned records...")
        # Map Kaggle columns dynamically if present
        for _, r in kdf.iterrows():
            sqft = nepal_area_to_sqft(r.get("Build Area") or r.get("Area"))
            price = clean_price_to_lakhs(r.get("Price"))
            if pd.isna(sqft) or pd.isna(price) or sqft < 300 or price < 15:
                continue
            city_raw = str(r.get("City", "Kathmandu")).strip()
            match = geo_df[geo_df["municipality"].str.contains(city_raw, case=False, na=False)]
            if match.empty:
                match = geo_df[geo_df["district"].str.contains(city_raw, case=False, na=False)]
            ref = match.iloc[0] if not match.empty else geo_df[geo_df["municipality"].str.contains("Kathmandu", case=False)].iloc[0]

            beds = int(r["Bedroom"]) if pd.notna(r.get("Bedroom")) and float(r["Bedroom"]) > 0 else 4
            baths = int(r["Bathroom"]) if pd.notna(r.get("Bathroom")) and float(r["Bathroom"]) > 0 else 3
            flrs = float(r["Floors"]) if pd.notna(r.get("Floors")) and float(r["Floors"]) > 0 else 2.5
            park = int(r["Parking"]) if pd.notna(r.get("Parking")) else 1
            face = str(r.get("Face", "East")).strip()
            f_score = FACING_SCORES.get(face, 0.80)
            dist_hub = min_dist_to_hub_km(ref["latitude"], ref["longitude"])

            rows.append({
                "province": ref["province"],
                "district": ref["district"],
                "municipality": ref["municipality"],
                "ecological_belt": ref["ecological_belt"],
                "city_tier": int(ref["city_tier"]),
                "latitude": ref["latitude"],
                "longitude": ref["longitude"],
                "area_sqft": round(sqft, 1),
                "bedrooms": beds,
                "bathrooms": baths,
                "floors": flrs,
                "parking": park,
                "road_width_ft": 16,
                "is_pitched_road": 1,
                "facing": face if face in FACING_SCORES else "East",
                "facing_score": f_score,
                "house_age_years": 4,
                "dist_to_hub_km": dist_hub,
                "sqft_per_bedroom": round(sqft / beds, 2),
                "commercial_index": round((flrs * 0.6) + (park * 0.4) + 0.5, 2),
                "price_lakhs": round(price, 2),
                "data_source": "kaggle_real"
            })

    os.makedirs("data/processed", exist_ok=True)
    final_df = pd.DataFrame(rows)
    out_path = "data/processed/nepal_housing_clean.csv"
    final_df.to_csv(out_path, index=False)
    print(f"Successfully built {out_path} with {len(final_df)} rows across {final_df['district'].nunique()} districts!")
    print("\nSample cities included:")
    sample_cities = ["Butwal", "Siddharthanagar", "Kathmandu", "Pokhara", "Biratnagar", "Inaruwa", "Hetauda", "Birendranagar", "Bhimdatta", "Birtamod", "Ilam", "Thuli Bheri", "Kawasoti"]
    print(final_df[final_df["municipality"].str.contains("|".join(sample_cities), case=False, na=False)].groupby("municipality")["price_lakhs"].agg(["count", "mean"]).round(2))

if __name__ == "__main__":
    generate_nationwide_dataset()
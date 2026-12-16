import os
import re
import math
import numpy as np
import pandas as pd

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

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def min_dist_to_hub_km(lat, lon):
    return round(min(haversine_km(lat, lon, h_lat, h_lon) for _, h_lat, h_lon in STRATEGIC_HUBS), 2)

def generate_nationwide_dataset(master_csv="data/raw/nepal_cities_master.csv"):
    geo_df = pd.read_csv(master_csv).fillna("UNKNOWN")
    np.random.seed(42)

    # Realistic LAND price benchmarks in NPR Lakhs per AANA (1 Aana = 342.25 sq ft)
    # Note: 1 Kattha = 10.65 Aana.
    # So Tier 2 Terai (Butwal/Bhairahawa) = ~6.5 Lakhs/Aana -> ~69 Lakhs/Kattha!
    # Tier 3 Terai (Inaruwa/Sainamaina) = ~3.8 Lakhs/Aana -> ~40 Lakhs/Kattha!
    # Tier 4 Rural Terai = ~1.8 Lakhs/Aana -> ~19 Lakhs/Kattha!
    tier_land_per_aana = {
        1: 32.0,  # Kathmandu/Pokhara/Biratnagar core (~32 Lakhs/Aana)
        2: 7.5,   # Butwal, Bhairahawa, Hetauda, Birtamode, Kawasoti (~7.5 Lakhs/Aana or ~80 Lakhs/Kattha)
        3: 4.2,   # Inaruwa, Ilam, Sainamaina, Birendranagar outer (~4.2 Lakhs/Aana or ~45 Lakhs/Kattha)
        4: 1.8,   # Rural municipalities / remote Mountain/Terai towns (~1.8 Lakhs/Aana or ~19 Lakhs/Kattha)
    }

    belt_land_mult = {"Terai": 0.90, "Hill": 1.00, "Mountain": 0.55}

    rows = []
    for _, city in geo_df.iterrows():
        tier = int(city["city_tier"])
        belt = city["ecological_belt"]
        muni_upper = str(city["municipality"]).upper()
        n_samples = {1: 50, 2: 30, 3: 18, 4: 6}[tier]

        for _ in range(n_samples):
            lat = float(city["latitude"]) + np.random.normal(0, 0.012)
            lon = float(city["longitude"]) + np.random.normal(0, 0.012)

            # Terai plots are typically larger (1 to 3 Kattha = 3,645 - 10,935 sq ft)
            # Hill/Kathmandu plots are smaller (3 to 10 Aana = 1,026 - 3,422 sq ft)
            if belt == "Terai":
                sqft = round(np.random.uniform(1800, 9500), 1)
            else:
                sqft = round(np.random.uniform(950, 4200), 1)

            bedrooms = int(np.clip(round(np.random.uniform(2, 6)), 2, 8))
            bathrooms = int(np.clip(bedrooms - np.random.choice([0, 1]), 1, 6))
            floors = float(np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0], p=[0.20, 0.20, 0.30, 0.20, 0.10]))
            parking = int(np.random.choice([0, 1, 2], p=[0.15, 0.60, 0.25]))
            road_width_ft = int(np.random.choice([10, 13, 16, 20, 26], p=[0.15, 0.25, 0.30, 0.20, 0.10]))
            is_pitched = int(1 if road_width_ft >= 16 or np.random.rand() < 0.6 else 0)
            facing = np.random.choice(list(FACING_SCORES.keys()))
            house_age = int(np.random.randint(0, 20))

            dist_hub = min_dist_to_hub_km(lat, lon)
            facing_score = FACING_SCORES[facing]
            sqft_per_bed = round(sqft / bedrooms, 2)
            commercial_index = round((floors * 0.6) + (parking * 0.4) + (is_pitched * 0.5), 2)

            # 1. Calculate LAND VALUE separately from house construction
            aana_equiv = sqft / 342.25
            land_rate = tier_land_per_aana[tier] * belt_land_mult[belt]

            if "KATHMANDU" in muni_upper or "LALITPUR" in muni_upper:
                land_rate *= 1.45  # Kathmandu Valley premium (~46 Lakhs/Aana)
            elif "POKHARA" in muni_upper:
                land_rate *= 1.15

            road_bonus = 1.0 + ((road_width_ft - 13) * 0.015) + (0.10 * is_pitched)
            hub_factor = max(0.70, 1.0 - (dist_hub * 0.002))
            land_value_lakhs = aana_equiv * land_rate * road_bonus * hub_factor * facing_score

            # 2. Calculate HOUSE CONSTRUCTION VALUE (independent of extra garden/khet land)
            # Standard Nepali residential footprint is ~900-1,300 sq ft per floor (~24 Lakhs/floor)
            age_depreciation = max(0.65, 1.0 - (house_age * 0.015))
            building_value_lakhs = ((floors * 23.0) + (bathrooms * 2.5) + (parking * 3.0)) * age_depreciation

            total_price_lakhs = (land_value_lakhs + building_value_lakhs) * np.random.normal(1.0, 0.05)

            rows.append({
                "province": city["province"],
                "district": city["district"],
                "municipality": city["municipality"],
                "ecological_belt": belt,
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
                "price_lakhs": round(max(20.0, total_price_lakhs), 2),
                "data_source": "calibrated_geo"
            })

    os.makedirs("data/processed", exist_ok=True)
    out_path = "data/processed/nepal_housing_clean.csv"
    final_df = pd.DataFrame(rows)
    final_df.to_csv(out_path, index=False)
    print(f"Rebuilt {out_path} with {len(final_df)} calibrated rows!")

if __name__ == "__main__":
    generate_nationwide_dataset()
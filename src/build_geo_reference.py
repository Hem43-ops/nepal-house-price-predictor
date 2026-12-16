import os
import pandas as pd
import nepal_geo_data

ECOLOGICAL_BELTS = {
    "Mountain": [
        "TAPLEJUNG", "SANKHUWASABHA", "SOLUKHUMBU", "DOLAKHA", "SINDHUPALCHOWK",
        "RASUWA", "MANANG", "MUSTANG", "DOLPA", "JUMLA", "KALIKOT", "MUGU",
        "HUMLA", "BAJURA", "BAJHANG", "DARCHULA"
    ],
    "Terai": [
        "JHAPA", "MORANG", "SUNSARI", "SAPTARI", "SIRAHA", "DHANUSHA", "MAHOTTARI",
        "SARLAHI", "RAUTAHAT", "BARA", "PARSA", "CHITWAN", "NAWALPARASI EAST",
        "NAWALPARASI WEST", "RUPANDEHI", "KAPILVASTU", "DANG", "BANKE", "BARDIYA",
        "KAILALI", "KANCHANPUR"
    ]
}

TIER_1_METROS = ["KATHMANDU", "LALITPUR", "POKHARA", "BHARATPUR", "BIRATNAGAR", "BIRGUNJ"]
TIER_2_HUBS = [
    "BUTWAL", "SIDDHARTHANAGAR", "HETAUDA", "JANAKPUR", "DHARAN", "ITAHARI",
    "NEPALGUNJ", "DHANGADHI", "BIRENDRANAGAR", "BIRTAMOD", "DAMAK", "MECHINAGAR",
    "BHADRAPUR", "TULSIPUR", "GHORAHI", "BHIMDATTA", "KAWASOTI", "BARDAGHAT",
    "SUNWAL", "RAMGRAM", "DEVDAHA", "TILLOTTAMA", "MADHYAPUR THIMI", "BHAKTAPUR"
]
TIER_3_TOWNS = [
    "INARUWA", "ILAM", "THULI BHERI", "TRIPURASUNDARI", "GAIDAKOT", "BANEPA",
    "DHULIKHEL", "BIDUR", "TARAKESHWOR", "TOKHA", "BUDHANILKANTHA", "GODAWARI",
    "MAHALAXMI", "LAHAN", "RAJBIRAJ", "GAUR", "KALAIYA", "WALING", "PUTALIBAZAR",
    "BAGLUNG", "BENI", "TANSEN", "SANDHIKHARKA", "TAMGHAS", "KOHALPUR", "GULARIYA",
    "TIKAPUR", "ATTARIYA", "AMARAGADHI", "DIPAYAL SILGADHI"
]

def get_belt(district_name):
    d = str(district_name).upper().strip()
    for belt, districts in ECOLOGICAL_BELTS.items():
        if d in districts:
            return belt
    return "Hill"

def get_city_tier(muni_name):
    m = str(muni_name).upper().strip()
    if any(t in m for t in TIER_1_METROS):
        return 1
    if any(t in m for t in TIER_2_HUBS):
        return 2
    if any(t in m for t in TIER_3_TOWNS):
        return 3
    return 4

def extract_centroid(geom, fallback_lat=27.7172, fallback_lon=85.3240):
    try:
        coords = geom.get("coordinates", [])
        flat = coords[0][0] if geom.get("type") == "MultiPolygon" else coords[0]
        lon = sum(c[0] for c in flat) / len(flat)
        lat = sum(c[1] for c in flat) / len(flat)
        return round(lat, 5), round(lon, 5)
    except Exception:
        return fallback_lat, fallback_lon

def build_master_locations():
    # Read raw GeoJSON directly (bypasses the missing meta_en.json bug in get_municipality)
    muni_fc = nepal_geo_data.get_municipalities_geojson()
    features = muni_fc.get("features", [])
    print(f"Loaded {len(features)} municipality polygons directly from GeoJSON.")

    records = []
    for feat in features:
        props = feat.get("properties", {})
        # Inspect available keys safely
        district = str(
            props.get("DISTRICT") or props.get("district_name_en") or props.get("District") or ""
        ).upper().strip()
        muni_name = str(
            props.get("gapa_napa") or props.get("PALIKA") or props.get("municipality_name_en") or props.get("GaPa_NaPa") or ""
        ).strip()
        province = str(
            props.get("PROVINCE") or props.get("province_name_en") or props.get("Province") or ""
        ).strip()

        lat, lon = extract_centroid(feat.get("geometry", {}))

        records.append({
            "province": province,
            "district": district,
            "municipality": muni_name,
            "ecological_belt": get_belt(district),
            "city_tier": get_city_tier(muni_name),
            "latitude": lat,
            "longitude": lon
        })

    os.makedirs("data/raw", exist_ok=True)
    out_path = os.path.abspath("data/raw/nepal_cities_master.csv")
    df = pd.DataFrame(records)
    df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"SUCCESS: Wrote {len(df)} rows across {df['district'].nunique()} districts.")
    print(f"File size: {os.path.getsize(out_path)} bytes at {out_path}\n")
    print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    build_master_locations()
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

def get_all_rings(geom):
    coords = geom.get("coordinates", [])
    if geom.get("type") == "MultiPolygon":
        return [poly[0] for poly in coords if poly]
    elif geom.get("type") == "Polygon":
        return [coords[0]] if coords else []
    return []

def extract_centroid(geom, fallback_lat=27.7172, fallback_lon=85.3240):
    rings = get_all_rings(geom)
    if not rings:
        return fallback_lat, fallback_lon
    pts = [pt for ring in rings for pt in ring]
    lon = sum(c[0] for c in pts) / len(pts)
    lat = sum(c[1] for c in pts) / len(pts)
    return round(lat, 5), round(lon, 5)

def point_in_ring(lon, lat, ring):
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside

def find_district_for_point(lat, lon, district_polygons):
    for dist_name, rings in district_polygons:
        for ring in rings:
            if point_in_ring(lon, lat, ring):
                return dist_name
    # Fallback: nearest district centroid
    best_dist = "UNKNOWN"
    best_d2 = float("inf")
    for dist_name, rings in district_polygons:
        pts = [pt for r in rings for pt in r]
        c_lon = sum(p[0] for p in pts) / len(pts)
        c_lat = sum(p[1] for p in pts) / len(pts)
        d2 = (lat - c_lat) ** 2 + (lon - c_lon) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_dist = dist_name
    return best_dist

def build_master_locations():
    # 1. Load all 77 district polygons
    dist_fc = nepal_geo_data.get_geojson()
    district_polygons = []
    for feat in dist_fc.get("features", []):
        props = feat.get("properties", {})
        d_name = str(
            props.get("DISTRICT") or props.get("district") or props.get("district_name_en") or ""
        ).upper().strip()
        rings = get_all_rings(feat.get("geometry", {}))
        if d_name and rings:
            district_polygons.append((d_name, rings))

    # 2. Match each of the 753 municipalities to its true district via point-in-polygon
    muni_fc = nepal_geo_data.get_municipalities_geojson()
    records = []
    for feat in muni_fc.get("features", []):
        props = feat.get("properties", {})
        muni_name = str(
            props.get("gapa_napa") or props.get("PALIKA") or props.get("municipality_name_en") or ""
        ).strip()
        province = str(
            props.get("PROVINCE") or props.get("province") or props.get("province_name_en") or ""
        ).strip()

        lat, lon = extract_centroid(feat.get("geometry", {}))
        district = find_district_for_point(lat, lon, district_polygons)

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
    print(df[df["municipality"].str.contains("Butwal|Kathmandu|Inaruwa|Ilam|Thuli Bheri|Kawasoti", case=False, na=False)][["district", "municipality", "ecological_belt", "city_tier"]].to_string(index=False))

if __name__ == "__main__":
    build_master_locations()
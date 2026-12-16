import io
import math
import requests
import numpy as np
from PIL import Image
import cv2

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

def analyze_property_photo(image_bytes: bytes, property_type: str = "house") -> dict:
    """
    Analyzes uploaded house or land photo using OpenCV to estimate visual condition,
    maintenance quality, and surface characteristics.
    """
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = np.array(pil_img)
    img = cv2.resize(img, (400, 400))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    brightness = float(np.mean(hsv[:, :, 2])) / 255.0
    saturation = float(np.mean(hsv[:, :, 1])) / 255.0

    # Detect greenery/overgrowth (Hue ~35-85 in OpenCV)
    green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    green_ratio = float(np.count_nonzero(green_mask)) / (400 * 400)

    # Edge / texture roughness (high crack/peeling density vs clean painted walls)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.count_nonzero(edges)) / (400 * 400)

    if property_type == "land":
        # For land: clear/level plots score higher than heavy wild jungle/waterlogged plots
        if green_ratio > 0.65:
            condition = "Overgrown / Uncleared Plot"
            multiplier = 0.92
            notes = "Heavy vegetation detected; site clearing & leveling required."
        elif brightness < 0.32:
            condition = "Low-Light / Damp Soil Appearance"
            multiplier = 0.94
            notes = "Dark soil/shadow tone detected; verify drainage and road elevation."
        else:
            condition = "Cleared & Ready-to-Build Plot"
            multiplier = 1.04
            notes = "Good surface visibility and clear plot boundaries."
    else:
        # For house: balanced brightness + clean paint saturation + moderate edge texture
        score = 0.85 + (brightness * 0.18) + (saturation * 0.12) - (max(0, edge_density - 0.14) * 0.8)
        score = float(np.clip(score, 0.72, 1.08))

        if score >= 1.00:
            condition = "Excellent / Newly Painted"
            multiplier = 1.05
            notes = "Clean exterior facade, bright finish, minimal surface wear."
        elif score >= 0.90:
            condition = "Good / Well-Maintained"
            multiplier = 0.98
            notes = "Solid structural appearance with minor weathering."
        elif score >= 0.82:
            condition = "Fair / Needs Renovation"
            multiplier = 0.88
            notes = "Visible exterior wear/texture; budget for repainting or repairs."
        else:
            condition = "Poor / Heavy Structural Wear"
            multiplier = 0.78
            notes = "Dark/weathered surface or high crack density detected."

    return {
        "condition_label": condition,
        "condition_multiplier": round(multiplier, 3),
        "visual_notes": notes,
        "metrics": {
            "brightness": round(brightness, 2),
            "green_cover_pct": round(green_ratio * 100, 1),
            "surface_roughness": round(edge_density, 3),
        },
    }

def fetch_surroundings_and_hazards(lat: float, lon: float, radius_m: int = 1500) -> dict:
    """
    Queries OpenStreetMap Overpass API around (lat, lon) for hospitals, schools,
    markets, and river/disaster proximity factors.
    """
    query = f"""
    [out:json][timeout:10];
    (
      node["amenity"~"hospital|clinic|doctors"](around:{radius_m},{lat},{lon});
      way["amenity"~"hospital|clinic"](around:{radius_m},{lat},{lon});
      node["amenity"~"school|college|university"](around:{radius_m},{lat},{lon});
      way["amenity"~"school|college|university"](around:{radius_m},{lat},{lon});
      node["shop"~"supermarket|mall|convenience"](around:{radius_m},{lat},{lon});
      way["waterway"~"river|stream|canal"](around:500,{lat},{lon});
      way["natural"~"cliff|scree"](around:500,{lat},{lon});
    );
    out center 60;
    """
    hospitals, schools, markets, hazards = [], [], [], []
    try:
        res = requests.post(OVERPASS_URL, data={"data": query}, timeout=10)
        elements = res.json().get("elements", [])
        for el in elements:
            tags = el.get("tags", {})
            name = tags.get("name", "Unnamed")
            amenity = tags.get("amenity", "")
            shop = tags.get("shop", "")
            waterway = tags.get("waterway", "")
            natural = tags.get("natural", "")

            if amenity in ("hospital", "clinic", "doctors"):
                hospitals.append(name)
            elif amenity in ("school", "college", "university"):
                schools.append(name)
            elif shop in ("supermarket", "mall", "convenience"):
                markets.append(name)
            elif waterway in ("river", "stream", "canal"):
                hazards.append(f"River/Stream nearby ({name})" if name != "Unnamed" else "River/Stream within 500m")
            elif natural in ("cliff", "scree"):
                hazards.append("Steep cliff/landslide terrain within 500m")
    except Exception:
        # Graceful offline fallback if Overpass API times out
        return {
            "hospitals_count": 1,
            "schools_count": 2,
            "markets_count": 2,
            "amenity_score": 1.00,
            "hazard_alerts": [],
            "disaster_multiplier": 1.00,
            "source": "offline_fallback",
        }

    h_count = len(set(hospitals))
    s_count = len(set(schools))
    m_count = len(set(markets))
    unique_hazards = list(dict.fromkeys(hazards))

    # Amenity boost: up to +12% for rich hospital/school/market access
    amenity_boost = min(0.12, (h_count * 0.025) + (s_count * 0.015) + (m_count * 0.01))
    amenity_multiplier = round(0.96 + amenity_boost, 3)

    # Disaster discount: river/flood or steep cliff proximity lowers valuation by 8-18%
    disaster_multiplier = 1.00
    if any("River" in h for h in unique_hazards):
        disaster_multiplier -= 0.10
    if any("cliff" in h for h in unique_hazards):
        disaster_multiplier -= 0.12
    disaster_multiplier = round(max(0.75, disaster_multiplier), 3)

    return {
        "hospitals_count": h_count,
        "schools_count": s_count,
        "markets_count": m_count,
        "amenity_multiplier": amenity_multiplier,
        "hazard_alerts": unique_hazards,
        "disaster_multiplier": disaster_multiplier,
        "source": "openstreetmap_live",
    }
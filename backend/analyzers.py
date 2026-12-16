import io
import requests
import numpy as np
from PIL import Image
import cv2
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Load lightweight pretrained MobileNetV3-Small once at startup (~9.8 MB)
_WEIGHTS = MobileNet_V3_Small_Weights.DEFAULT
_CLASSIFIER = mobilenet_v3_small(weights=_WEIGHTS)
_CLASSIFIER.eval()
_PREPROCESS = _WEIGHTS.transforms()
_CATEGORIES = _WEIGHTS.meta["categories"]

# Allowed ImageNet keywords for Houses, Buildings, and Land/Terrain
HOUSE_KEYWORDS = {
    "house", "home", "villa", "bungalow", "cottage", "palace", "castle",
    "monastery", "church", "mosque", "stupa", "pagoda", "temple", "barn",
    "boathouse", "greenhouse", "mobile home", "tile roof", "thatch",
    "patio", "veranda", "porch", "balcony", "window", "shoji", "door",
    "fence", "picket fence", "stone wall", "brick", "chimney", "solar dish",
    "apartment", "building", "facade", "courtyard", "driveway", "garage"
}

LAND_KEYWORDS = {
    "valley", "alp", "cliff", "hill", "mountain", "meadow", "pasture",
    "field", "farm", "plowed", "soil", "earth", "sand", "gravel", "rock",
    "lakeside", "riverside", "park", "lawn", "garden", "yard", "orchard",
    "vineyard", "forest", "woodland", "trail", "dirt road", "highway",
    "picket fence", "stone wall", "construction", "crane"
}

PERSON_KEYWORDS = {
    "person", "man", "woman", "boy", "girl", "face", "groom", "bride",
    "scuba diver", "ballplayer", "suit", "jersey", "wig", "sunglasses",
    "academic gown", "lab coat", "kimono", "sweatshirt", "trench coat"
}

def verify_real_estate_image(pil_img: Image.Image, gray: np.ndarray, property_type: str) -> tuple[bool, str, list[str]]:
    """
    Validates that the uploaded image is genuinely a house/building or land plot.
    Uses MobileNetV3-Small scene classification + histogram entropy (OpenCV 5 compatible).
    """
    # 1. Reject flat screenshots, PDFs, or blank documents (low color entropy)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    hist_norm = hist / hist.sum()
    non_zero_bins = int(np.count_nonzero(hist_norm > 0.002))
    if non_zero_bins < 8:
        return False, "Screenshot, document, or flat graphic detected. Upload a real camera photo of the property.", ["document/screenshot"]

    # 2. Run MobileNetV3-Small scene classification (Top-5 ImageNet classes)
    input_tensor = _PREPROCESS(pil_img).unsqueeze(0)
    with torch.no_grad():
        logits = _CLASSIFIER(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top5_probs, top5_idxs = torch.topk(probs, k=5)

    top_labels = [_CATEGORIES[idx.item()].lower() for idx in top5_idxs]

    # Block human portraits / selfies
    if any(any(pk in lbl for pk in PERSON_KEYWORDS) for lbl in top_labels[:2]):
        return False, "Human portrait/selfie detected. Upload an exterior photo of the house or land plot.", ["person/portrait"]

    allowed_keywords = HOUSE_KEYWORDS if property_type == "house" else (LAND_KEYWORDS | HOUSE_KEYWORDS)
    matched = [
        lbl for lbl in top_labels
        if any(kw in lbl for kw in allowed_keywords)
    ]

    if not matched:
        detected_str = ", ".join(top_labels[:3])
        target_desc = "house or building exterior" if property_type == "house" else "land plot or outdoor terrain"
        return (
            False,
            f"Rejected non-property image (detected: {detected_str}). Please upload a clear photo of a {target_desc}.",
            top_labels[:3],
        )

    return True, "Verified property photo", matched


def analyze_property_photo(image_bytes: bytes, property_type: str = "house") -> dict:
    """
    First verifies the photo is a real house or land plot, then grades structural
    condition (for houses) or plot readiness/drainage (for land).
    """
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = cv2.resize(np.array(pil_img), (400, 400))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Gatekeeper check: block non-house / non-land photos
    is_valid, reason, detected_tags = verify_real_estate_image(pil_img, gray, property_type)
    if not is_valid:
        raise ValueError(reason)

    brightness = float(np.mean(hsv[:, :, 2])) / 255.0
    saturation = float(np.mean(hsv[:, :, 1])) / 255.0

    # Detect greenery/vegetation (Hue 35-85 in OpenCV)
    green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    green_ratio = float(np.count_nonzero(green_mask)) / (400 * 400)

    # Detect surface edge density (cracks, peeling paint, rough masonry vs smooth finish)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.count_nonzero(edges)) / (400 * 400)

    if property_type == "land":
        if green_ratio > 0.68:
            condition = "Overgrown / Uncleared Plot"
            multiplier = 0.92
            notes = f"Verified land ({', '.join(detected_tags[:2])}). Heavy vegetation detected; site clearing needed."
        elif brightness < 0.30:
            condition = "Low-Light / Damp Soil Appearance"
            multiplier = 0.94
            notes = f"Verified land ({', '.join(detected_tags[:2])}). Dark soil tone; check drainage and road level."
        else:
            condition = "Cleared & Ready-to-Build Plot"
            multiplier = 1.04
            notes = f"Verified land ({', '.join(detected_tags[:2])}). Good surface visibility and clear plot boundaries."
    else:
        score = 0.85 + (brightness * 0.18) + (saturation * 0.12) - (max(0, edge_density - 0.14) * 0.8)
        score = float(np.clip(score, 0.72, 1.08))

        if score >= 1.00:
            condition = "Excellent / Newly Painted"
            multiplier = 1.05
            notes = f"Verified building ({', '.join(detected_tags[:2])}). Clean facade, bright finish, minimal wear."
        elif score >= 0.90:
            condition = "Good / Well-Maintained"
            multiplier = 0.98
            notes = f"Verified building ({', '.join(detected_tags[:2])}). Solid exterior appearance with minor weathering."
        elif score >= 0.82:
            condition = "Fair / Needs Renovation"
            multiplier = 0.88
            notes = f"Verified building ({', '.join(detected_tags[:2])}). Visible exterior wear; budget for repainting/repairs."
        else:
            condition = "Poor / Heavy Structural Wear"
            multiplier = 0.78
            notes = f"Verified building ({', '.join(detected_tags[:2])}). Dark/weathered surface or high crack density."

    return {
        "condition_label": condition,
        "condition_multiplier": round(multiplier, 3),
        "visual_notes": notes,
        "detected_features": detected_tags[:3],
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
        res.raise_for_status()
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
        return {
            "hospitals_count": 1,
            "schools_count": 2,
            "markets_count": 2,
            "amenity_multiplier": 1.00,
            "hazard_alerts": [],
            "disaster_multiplier": 1.00,
            "source": "offline_fallback",
        }

    h_count = len(set(hospitals))
    s_count = len(set(schools))
    m_count = len(set(markets))
    unique_hazards = list(dict.fromkeys(hazards))

    amenity_boost = min(0.12, (h_count * 0.025) + (s_count * 0.015) + (m_count * 0.01))
    amenity_multiplier = round(0.96 + amenity_boost, 3)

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
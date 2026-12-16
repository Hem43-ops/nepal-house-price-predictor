import re
import numpy as np
import pandas as pd

def nepal_area_to_sqft(area_str):
    """
    Converts Nepali land/build area strings into Square Feet.
    1 Ropani = 5476 sq ft | 1 Aana = 342.25 sq ft | 1 Paisa = 85.56 sq ft | 1 Daam = 21.39 sq ft
    1 Bigha = 72900 sq ft | 1 Kattha = 3645 sq ft | 1 Dhur = 182.25 sq ft
    """
    if pd.isna(area_str):
        return np.nan
    
    s = str(area_str).lower().strip()

    # Case 1: Dash-separated Ropani-Aana-Paisa-Daam (e.g., "0-4-2-0")
    dash_match = re.match(r"^(\d+)-(\d+)-(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$", s)
    if dash_match:
        r, a, p, d = map(float, dash_match.groups())
        return (r * 5476) + (a * 342.25) + (p * 85.56) + (d * 21.39)

    # Extract numeric value
    num_match = re.search(r"(\d+(?:\.\d+)?)", s)
    if not num_match:
        return np.nan
    val = float(num_match.group(1))

    if "ropani" in s:
        return val * 5476.0
    elif "aana" in s or "anna" in s:
        return val * 342.25
    elif "paisa" in s:
        return val * 85.56
    elif "bigha" in s:
        return val * 72900.0
    elif "kattha" in s or "katha" in s:
        return val * 3645.0
    elif "dhur" in s:
        return val * 182.25
    elif "sq" in s or "feet" in s or "ft" in s:
        return val
    elif "meter" in s or "mtr" in s:
        return val * 10.7639

    return np.nan

def clean_price_to_lakhs(price_str):
    """Normalizes Nepali price strings into NPR in Lakhs."""
    if pd.isna(price_str):
        return np.nan
    s = str(price_str).lower().replace(",", "").strip()
    num_match = re.search(r"(\d+(?:\.\d+)?)", s)
    if not num_match:
        return np.nan
    val = float(num_match.group(1))

    if "cr" in s or "crore" in s:
        return val * 100.0
    elif "lakh" in s or "lac" in s:
        return val
    elif val > 100000:  # Raw NPR rupees (e.g. 25000000 -> 250 Lakhs)
        return val / 100000.0
    return np.nan

if __name__ == "__main__":
    # Quick unit test on Nepali real estate strings
    samples = ["0-4-0-0", "5.5 Aana", "10 Kattha", "2200 Sq. Feet", "1-0-0-0"]
    for item in samples:
        print(f"{item:15} -> {nepal_area_to_sqft(item):.2f} sq. ft.")
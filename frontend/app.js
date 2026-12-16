const UNIT_MULTIPLIERS = {
  sqft: 1.0,
  aana: 342.25,
  ropani: 5476.0,
  kattha: 3645.0,
  dhur: 182.25,
  bigha: 72900.0,
};

let allLocations = [];
let map, marker;
let customCoords = null;

// 1. Initialize Leaflet Map centered on Nepal
function initMap() {
  const streetLayer = L.tileLayer(
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    }
  );

  const satelliteLayer = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    {
      attribution: "Tiles &copy; Esri",
      maxZoom: 18,
    }
  );

  map = L.map("nepalMap", {
    center: [27.7006, 83.4484],
    zoom: 13,
    layers: [streetLayer],
  });

  // Add Street / Satellite switcher in top-right of map
  L.control
    .layers(
      { "Street Map": streetLayer, "Satellite View": satelliteLayer },
      null,
      { position: "topright" }
    )
    .addTo(map);

  marker = L.marker([27.7006, 83.4484], { draggable: true }).addTo(map);

  // Force Leaflet to render tiles cleanly after CSS grid layout settles
  setTimeout(() => map.invalidateSize(), 250);

  map.on("click", (e) => {
    updatePin(e.latlng.lat, e.latlng.lng);
  });

  marker.on("dragend", () => {
    const pos = marker.getLatLng();
    updatePin(pos.lat, pos.lng);
  });
}

function updatePin(lat, lng) {
  customCoords = { lat: Number(lat.toFixed(5)), lon: Number(lng.toFixed(5)) };
  marker.setLatLng([lat, lng]);
  document.getElementById("coordDisplay").textContent =
    `${customCoords.lat}° N, ${customCoords.lon}° E`;
}

// 2. Load 77 Districts & Municipalities from FastAPI
async function loadLocations() {
  try {
    const res = await fetch("/api/locations");
    const data = await res.json();
    allLocations = data.locations;

    const districts = [...new Set(allLocations.map((l) => l.district))].sort();
    const distSelect = document.getElementById("districtSelect");
    distSelect.innerHTML = districts
      .map((d) => `<option value="${d}">${d}</option>`)
      .join("");

    // Default to Rupandehi (Butwal / Bhairahawa) or Kathmandu
    distSelect.value = districts.includes("RUPANDEHI") ? "RUPANDEHI" : districts[0];
    populateMunicipalities(distSelect.value);
  } catch (err) {
    document.getElementById("dealBanner").textContent =
      "Backend offline. Start uvicorn backend.main:app --reload";
  }
}

function populateMunicipalities(district, targetMuni = null) {
  const filtered = allLocations
    .filter((l) => l.district === district)
    .sort((a, b) => a.municipality.localeCompare(b.municipality));

  const muniSelect = document.getElementById("municipalitySelect");
  muniSelect.innerHTML = filtered
    .map((m) => `<option value="${m.municipality}">${m.municipality}</option>`)
    .join("");

  if (targetMuni) {
    muniSelect.value = targetMuni;
  }
  syncLocationMetadata();
}

function syncLocationMetadata() {
  const muniName = document.getElementById("municipalitySelect").value;
  const loc = allLocations.find((l) => l.municipality === muniName);
  if (!loc) return;

  document.getElementById("beltBadge").textContent =
    `${loc.ecological_belt} Belt • Tier ${loc.city_tier}`;

  // Automatically switch suggested unit based on ecological belt
  const unitSelect = document.getElementById("areaUnit");
  if (loc.ecological_belt === "Terai" && unitSelect.value === "aana") {
    unitSelect.value = "kattha";
    document.getElementById("areaValue").value = "1.5";
  } else if (loc.ecological_belt !== "Terai" && unitSelect.value === "kattha") {
    unitSelect.value = "aana";
    document.getElementById("areaValue").value = "5";
  }
  updateLiveSqft();

  // Fly map to selected municipality
  customCoords = null;
  map.flyTo([loc.latitude, loc.longitude], 12, { duration: 0.8 });
  marker.setLatLng([loc.latitude, loc.longitude]);
  document.getElementById("coordDisplay").textContent =
    `${loc.latitude}° N, ${loc.longitude}° E`;
}

// 3. Live Nepali Unit Conversion & Slider Readouts
function updateLiveSqft() {
  const val = parseFloat(document.getElementById("areaValue").value) || 0;
  const unit = document.getElementById("areaUnit").value;
  const sqft = val * (UNIT_MULTIPLIERS[unit] || 1);
  document.getElementById("liveSqftDisplay").textContent =
    `${sqft.toLocaleString("en-US", { maximumFractionDigits: 1 })} sq. ft.`;
}

function bindSliders() {
  const sliders = [
    { id: "bedrooms", label: "bedroomsVal", suffix: "" },
    { id: "bathrooms", label: "bathroomsVal", suffix: "" },
    { id: "floors", label: "floorsVal", suffix: "" },
    { id: "roadWidth", label: "roadWidthVal", suffix: " ft" },
  ];
  sliders.forEach(({ id, label, suffix }) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      document.getElementById(label).textContent = `${el.value}${suffix}`;
    });
  });
}

// 4. Smooth Animated Counter for Predicted Price
function animateNumber(elementId, targetVal, decimals = 2) {
  const el = document.getElementById(elementId);
  const startVal = parseFloat(el.textContent.replace(/,/g, "")) || 0;
  const duration = 500;
  const startTime = performance.now();

  function tick(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = startVal + (targetVal - startVal) * eased;
    el.textContent = current.toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
    if (progress < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

// 5. Submit Prediction Request & Save History
async function handlePredict(e) {
  e.preventDefault();
  const btn = document.getElementById("submitBtn");
  btn.textContent = "Running LightGBM Inference...";
  btn.disabled = true;

  const askingVal = document.getElementById("askingPrice").value;
  const payload = {
    municipality: document.getElementById("municipalitySelect").value,
    area_value: parseFloat(document.getElementById("areaValue").value),
    area_unit: document.getElementById("areaUnit").value,
    bedrooms: parseInt(document.getElementById("bedrooms").value),
    bathrooms: parseInt(document.getElementById("bathrooms").value),
    floors: parseFloat(document.getElementById("floors").value),
    parking: parseInt(document.getElementById("parking").value),
    road_width_ft: parseInt(document.getElementById("roadWidth").value),
    is_pitched_road: parseInt(document.getElementById("isPitched").value),
    facing: document.getElementById("facing").value,
    house_age_years: parseInt(document.getElementById("houseAge").value),
    custom_lat: customCoords ? customCoords.lat : null,
    custom_lon: customCoords ? customCoords.lon : null,
    asking_price_lakhs: askingVal ? parseFloat(askingVal) : null,
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    animateNumber("predLakhs", data.predicted_price_lakhs, 2);
    animateNumber("predCrores", data.predicted_price_crores, 2);
    document.getElementById("rateSqft").textContent =
      `NPR ${Number(data.rate_per_sqft_npr).toLocaleString()} / sq.ft`;

    const banner = document.getElementById("dealBanner");
    banner.className = `deal-banner ${data.deal_type}`;
    banner.textContent = data.deal_verdict;

    document.getElementById("hubInfo").textContent =
      `${data.nearest_hub_name} (${data.dist_to_nearest_hub_km} km)`;
    document.getElementById("spaceRatio").textContent =
      `${data.sqft_per_bedroom} sq.ft / bed`;
    document.getElementById("commScore").textContent =
      `${data.commercial_index} / 5.0`;
    document.getElementById("zoneInfo").textContent =
      `${data.ecological_belt} (Tier ${data.city_tier})`;

    addHistoryItem(data, payload);
  } finally {
    btn.textContent = "Calculate AI Valuation";
    btn.disabled = false;
  }
}

function addHistoryItem(data, payload) {
  const list = document.getElementById("historyList");
  const empty = list.querySelector(".empty-history");
  if (empty) empty.remove();

  const li = document.createElement("li");
  li.className = "history-item";
  li.innerHTML = `
    <div>
      <div>${data.municipality}</div>
      <span class="muted">${payload.area_value} ${payload.area_unit} • ${payload.bedrooms} BHK</span>
    </div>
    <strong>NPR ${data.predicted_price_lakhs} L</strong>
  `;
  list.prepend(li);
}

// Event Listeners
document.addEventListener("DOMContentLoaded", () => {
  initMap();
  loadLocations();
  bindSliders();
  updateLiveSqft();

  document.getElementById("districtSelect").addEventListener("change", (e) => {
    populateMunicipalities(e.target.value);
  });

  document.getElementById("municipalitySelect").addEventListener("change", syncLocationMetadata);
  document.getElementById("areaValue").addEventListener("input", updateLiveSqft);
  document.getElementById("areaUnit").addEventListener("change", updateLiveSqft);
  document.getElementById("predictForm").addEventListener("submit", handlePredict);

  document.getElementById("clearHistoryBtn").addEventListener("click", () => {
    document.getElementById("historyList").innerHTML =
      `<li class="empty-history">Your evaluated properties will appear here for side-by-side comparison.</li>`;
  });

  document.querySelectorAll(".quick-city-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const dist = btn.dataset.dist;
      const muni = btn.dataset.muni;
      document.getElementById("districtSelect").value = dist;
      populateMunicipalities(dist, muni);
    });
  });
});
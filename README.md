# 🏠 GharMulya AI — Geospatial Real Estate Valuation & Computer Vision Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://gharmulya-ai.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Regression-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV3-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PostgreSQL](https://img.shields.io/badge/Neon-PostgreSQL-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://neon.tech/)

**GharMulya AI** is an end-to-end, full-stack machine learning and geospatial web application built to estimate property values across Nepal. It combines tabular gradient-boosted regression (**LightGBM**), deep learning computer vision (**PyTorch MobileNetV3**), live **OpenStreetMap Overpass** geospatial intelligence, and serverless cloud **PostgreSQL (Neon)** persistence into a single production deployment.

🔗 **Live Application:** [https://gharmulya-ai.onrender.com](https://gharmulya-ai.onrender.com)

---

## ✨ Key Features

* **High-Accuracy Property Valuation (`R² = 0.9873`):** Predicts residential property prices in Nepalese Rupees (NPR) using a tuned **LightGBM** regression pipeline with `TargetEncoder`, `OneHotEncoder`, and `StandardScaler` preprocessing.
* **AI Image Gatekeeper & Condition Scoring (MobileNetV3):** Uses a pretrained **PyTorch MobileNetV3** vision model alongside **OpenCV** (`opencv-python-headless`) to verify uploaded property photos, filter out invalid/non-property images, and evaluate structural visual condition.
* **Live Geospatial Intelligence (OpenStreetMap + Leaflet):** Interactive map pin-drop powered by **Leaflet** and `nepal-geo-data` that queries the **OpenStreetMap Overpass API** in real time to detect nearby schools, hospitals, road access, and environmental/hazard proximity.
* **Cloud Valuation History (Neon PostgreSQL):** Automatically persists every prediction, coordinate, condition score, and timestamp into a serverless **Neon PostgreSQL** database via **SQLAlchemy** and `psycopg[binary]`.
* **Production-Hardened FastAPI Backend:** Includes CORS policy management, environment-based configuration (`python-dotenv`), and API rate limiting (`slowapi`).

---

## 🏗️ System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                        Frontend (HTML / JS / Leaflet)                   │
│        Interactive Nepal Map • Property Specs Form • Photo Upload       │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ HTTP / Multipart Form Data
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    FastAPI Web Server (Uvicorn / Render)                │
│                                                                         │
│  ┌─────────────────────────┐  ┌──────────────────────────────────────┐  │
│  │  Computer Vision Gate   │  │      Geospatial Enrichment Engine     │  │
│  │  PyTorch MobileNetV3 +  │  │  nepal-geo-data + OSM Overpass API   │  │
│  │  OpenCV Image Analysis  │  │  (Amenities, Road Access & Hazards)  │  │
│  └────────────┬────────────┘  └──────────────────┬───────────────────┘  │
│               └────────────────┬─────────────────┘                      │
│                                ▼                                        │
│               ┌──────────────────────────────────┐                      │
│               │   Tabular ML Inference Pipeline  │                      │
│               │   Scikit-Learn + LightGBM Model  │                      │
│               └────────────────┬─────────────────┘                      │
└────────────────────────────────┼────────────────────────────────────────┘
                                 │ SQLAlchemy ORM (psycopg3)
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   Neon Serverless PostgreSQL (AWS)                      │
│                 Persistent `valuations` Audit Table                     │
└─────────────────────────────────────────────────────────────────────────┘

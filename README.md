# REN-03: Cloud Cover Interference & Irradiance Attenuation Analysis in Grid-Tied Solar PV Telemetry

**Course:** Computer Programming 1 (AY 2026–2027) — Technological University of the Philippines Manila  
**Student:** Paul Charles B. Magalong (`TUPM-26-1134`, BSECE-1C)  
**Topic ID:** `REN-03` (Pillar 4: Renewable Energy Systems — Concept 03)

## Dataset Provenance & Unique Filter
* **Source:** Kaggle *Solar Power Generation Data* (`Plant_1_Generation_Data.csv` & `Plant_1_Weather_Sensor_Data.csv`).
* **Variables & Units:** `AC_POWER` (kW), `DC_POWER_KW` (kW), `IRRADIATION` (kW/m²), `AMBIENT_TEMPERATURE` (°C), `MODULE_TEMPERATURE` (°C), `THERMAL_DELTA_C` (°C).
* **Unique Filter:** Inverter `1BY6WEcLGh8j5v7` | Date window `2020-05-15` to `2020-05-28` | Daylight window `06:00–18:00`.
* **Comparison Groups:** Clear-Sky Regime (`IRRADIATION >= 0.50 kW/m²`) vs. Cloud-Attenuated Regime (`IRRADIATION < 0.50 kW/m²`).

## Continuation from Laboratory Activity 10
* **Retained:** Flask application factory structure, `User` SQLAlchemy model, Flask-Login session protection, Flask-WTF validation, and Jinja2 template inheritance (`base.html`).
* **Added:** Modular `analysis/pipeline.py` (6-stage NumPy/Pandas analytics engine), password confirmation on registration, POST-only CSRF-protected Sign Out & Pipeline Refresh triggers, animated solar authentication screens, protected `/outputs/` route serving, 3 static Matplotlib PNGs, and 2 interactive Plotly HTML animations.

## Local Setup & Execution
1. **Create and activate virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
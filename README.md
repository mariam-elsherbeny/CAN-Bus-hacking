# CAN Bus Attack Detector

A streaming intrusion-detection system for identifying suspicious activity in in-vehicle CAN traffic, powered by LightGBM and presented through a live monitoring dashboard.

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/CAN-Bus-hacking/"><strong>Live Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://can-bus-hacking-production.up.railway.app/docs">API Docs</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-Model-00A86B" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" />
  <img src="https://img.shields.io/badge/Railway-API%20Hosting-6C5CE7" />
  <img src="https://img.shields.io/badge/GitHub%20Pages-Dashboard-222222?logo=github&logoColor=white" />
</p>

## The problem

Vehicles use the Controller Area Network (CAN) to exchange messages between electronic control units. Classic CAN does not authenticate messages, so an attacker with access to the bus may inject frames that other systems trust.

This project detects suspicious CAN traffic as it is streamed through a machine-learning pipeline, then makes detector activity and alerts visible in a live dashboard.

## Live dashboard

The dashboard connects to the deployed FastAPI service. It can replay attack or normal recordings, switch between full-feature and payload-agnostic detectors, and adjust replay speed and duration. Live charts, detector status, the attack timeline, and alert history make the results inspectable.

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/CAN-Bus-hacking/">
    <img src="reports/figures/attack.png" alt="CAN Bus dashboard showing attack traffic" width="100%" />
  </a>
</p>

| Normal traffic | Attack traffic |
|---|---|
| ![Normal traffic dashboard](reports/figures/normal.png) | ![Attack traffic dashboard](reports/figures/attack.png) |

| Replay controls | Dashboard statistics |
|---|---|
| ![Replay controls](reports/figures/sidebar.png) | ![Dashboard statistics](reports/figures/stats.png) |

<p align="center">
  <img src="reports/figures/stats2.png" alt="Additional dashboard monitoring view" width="100%" />
</p>

## Detection pipeline

```mermaid
flowchart LR
    A[Recorded CAN messages] --> B[Streaming feature extraction]
    B --> C[LightGBM detectors]
    C --> D[K-within-T alert logic]
    D --> E[FastAPI]
    E --> F[Web dashboard]
```

- **Streaming features:** 34 temporal, frequency, CAN-ID, and payload features derived from current and recent messages.
- **Attack-specific models:** separate detectors for DoS, Fuzzy, Gear spoofing, and RPM spoofing.
- **Two configurations:** full-feature and payload-agnostic model sets.
- **Replay evaluation:** labelled recordings are streamed through the API to compare alerts with ground truth.

## Results

Evaluation uses chronological train, validation, and test splits from the HCRL Car-Hacking dataset.

| Attack | Full-model F1 | Payload-agnostic F1 | Test episodes alerted |
|---|---:|---:|---:|
| DoS | 1.000 | 1.000 | 100% |
| Fuzzy | 1.000 | 0.996 | 100% |
| Gear spoofing | 1.000 | 0.973 | 100% |
| RPM spoofing | 1.000 | 0.976 | 100% |

**Important context:** the recorded Gear and RPM attacks use fixed spoofed payload values, which are strong signals for the full models. Payload-agnostic models still alerted on every test attack episode, but produced more message-level false positives during Gear and RPM attack windows. These are results on this dataset, not a guarantee of performance on other vehicles or real-world attacks.

The streaming feature extractor also matched batch feature outputs in a 200,000-message equivalence check.

## Tech stack

- **ML & data:** Python, LightGBM, scikit-learn, NumPy, pandas, Parquet
- **Backend:** FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript, Chart.js
- **Deployment:** Railway (API), GitHub Pages (dashboard)

## Run locally

Create an environment, install dependencies, and start the API:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `dashboard/index.html` in a browser. For local use, set `API_BASE` in `dashboard/app.js` to `http://127.0.0.1:8000`.

Replay requires the processed recordings and feature metadata to be available to the API. Rebuilding the models also requires the HCRL dataset.

## Limitations

- Uses recorded traffic replay; it is not connected to a physical vehicle or live CAN interface.
- The dataset represents one vehicle and a limited set of attack scenarios.
- Models are attack-specific and are not designed to generalize across unseen attack types.
- Fixed spoofed payloads make the full Gear/RPM classification task easier than detecting stealthier, changing payloads.
- False-alert evaluation is based on a limited amount of attack-free test traffic.
- The public demo API has no authentication and is not intended for production vehicle security.

## Dataset

Hacking and Countermeasure Research Lab (HCRL), Korea University: [Car-Hacking Dataset](https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset).

Dataset paper: H. M. Song, J. Woo, H. K. Kim, “In-vehicle network intrusion detection using deep convolutional neural network,” *Vehicular Communications*, vol. 21, 2020.

## Author

**Mariam Elsherbeny** · [GitHub](https://github.com/mariam-elsherbeny) · [LinkedIn](https://www.linkedin.com/in/mariam-el-sherbeny/)

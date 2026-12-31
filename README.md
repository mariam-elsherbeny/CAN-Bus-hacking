# CAN Bus Attack Detector

A streaming intrusion-detection system for identifying suspicious activity in in-vehicle CAN traffic, with a FastAPI inference service and a live web dashboard.

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/CAN-Bus-hacking/"><strong>Live Dashboard</strong></a>
  ·
  <a href="https://can-bus-hacking-production.up.railway.app/docs">API Documentation</a>
  ·
  <a href="https://can-bus-hacking-production.up.railway.app/health">API Health</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-Model-00A86B" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/HTML-CSS-JS-E34F26?logo=javascript&logoColor=white" />
  <img src="https://img.shields.io/badge/Deployment-Railway%20%2B%20GitHub%20Pages-6C5CE7" />
</p>

![CAN Bus Attack Detector dashboard](reports/figures/dashboard_attack.png)

## The problem

Modern vehicles rely on the Controller Area Network (CAN) to let electronic control units communicate. But classic CAN has no built-in message authentication: a device with access to the bus can inject messages that other systems may trust.

This project explores how streaming machine-learning models can spot suspicious traffic patterns. It analyses recorded CAN messages, detects attack activity, and visualizes the results through a live replay dashboard.

## How it works

```mermaid
flowchart LR
    A[Recorded CAN traffic] --> B[Streaming feature extraction]
    B --> C[Four LightGBM detectors]
    C --> D[Alert rule]
    D --> E[FastAPI service]
    E --> F[Live web dashboard]
```

- **Feature engineering:** 34 temporal, frequency, identity, and payload features, computed using current and past messages.
- **Detection:** separate LightGBM models for DoS, Fuzzy, Gear spoofing, and RPM spoofing.
- **Two detector configurations:** full-feature and payload-agnostic models.
- **Alerting:** groups flagged messages into alert events using a configurable K-within-T rule.
- **Replay:** streams labelled recordings through the API so detector output can be compared with ground truth.

## Dashboard

The dashboard connects to the deployed API and supports attack or normal-traffic replay, detector selection, playback speed, and recording duration. It displays traffic volume, detector activity, alert status, an attack timeline, and a consolidated alert log.

| Live traffic overview | Detection timeline |
|---|---|
| ![Traffic overview](reports/figures/dashboard_attack.png) | ![Attack timeline](reports/figures/dashboard_timeline.png) |

## Results

Evaluation uses chronological train/validation/test blocks from the HCRL Car-Hacking dataset.

| Attack | Full-model F1 | Payload-agnostic F1 | Test episodes alerted |
|---|---:|---:|---:|
| DoS | 1.000 | 1.000 | 100% |
| Fuzzy | 1.000 | 0.996 | 100% |
| Gear spoofing | 1.000 | 0.973 | 100% |
| RPM spoofing | 1.000 | 0.976 | 100% |

The high full-model scores need context: the recorded Gear and RPM attacks use fixed spoofed payload values, which are strong shortcuts for a classifier. Removing payload features still caught every test attack episode, but increased message-level false positives during Gear and RPM attack windows because timing-only features cannot distinguish the legitimate ECU messages from injected messages sharing the same ID.

The streaming feature extractor also matched the batch feature outputs on a 200,000-message equivalence check. These are dataset results, not evidence of performance on every vehicle or real-world attack.

## Tech stack

- **ML:** Python, LightGBM, scikit-learn, NumPy, pandas
- **Streaming API:** FastAPI, Uvicorn
- **Dashboard:** HTML, CSS, JavaScript, Chart.js
- **Data:** HCRL Car-Hacking dataset, Parquet
- **Deployment:** Railway (API), GitHub Pages (dashboard)

## Run locally

Install dependencies and start the API:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `dashboard/index.html` to use the dashboard. To point it at the local API, set `API_BASE` in `dashboard/app.js` to `http://127.0.0.1:8000`.

The replay endpoints require the processed recordings and feature metadata on the API host. Rebuilding the models also requires the HCRL dataset; see the project scripts for the data preparation and training pipeline.

## Limitations

- The project uses recorded traffic replay, not a physical vehicle or live CAN interface.
- The dataset covers one vehicle and a limited set of attack scenarios.
- The models are attack-specific and do not reliably generalize across attack types.
- Fixed spoofed payloads make the full Gear/RPM results easier than a stealthier attack with changing values.
- False-alert evaluation uses a limited amount of attack-free test traffic.
- The public API currently has no authentication; it is a demonstration deployment, not a production-secure service.

## Dataset

Hacking and Countermeasure Research Lab (HCRL), Korea University: [Car-Hacking Dataset](https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset).

Please cite the dataset paper when using the dataset:

> H. M. Song, J. Woo, H. K. Kim, “In-vehicle network intrusion detection using deep convolutional neural network,” *Vehicular Communications*, vol. 21, 2020.

## Author

**Mariam Elsherbeny** · [GitHub](https://github.com/mariam-elsherbeny) · [LinkedIn](https://www.linkedin.com/in/mariam-el-sherbeny/)

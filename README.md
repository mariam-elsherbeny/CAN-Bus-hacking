# CAN Bus Attack Detector

**Streaming intrusion detection for in-vehicle CAN traffic**, combining LightGBM classifiers, incremental feature extraction, alert logic, and a live monitoring dashboard.

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/CAN-Bus-hacking/"><strong>LIVE DEMO ↗</strong></a>
  &nbsp; · &nbsp;
  <a href="https://can-bus-hacking-production.up.railway.app/docs">API documentation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-Model-00A86B" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" />
  <img src="https://img.shields.io/badge/Railway-API%20Hosting-6C5CE7" />
  <img src="https://img.shields.io/badge/GitHub%20Pages-Dashboard-222222?logo=github&logoColor=white" />
</p>

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/CAN-Bus-hacking/">
    <img src="reports/figures/attack.png" alt="CAN Bus Attack Detector live dashboard during attack traffic" width="100%" />
  </a>
</p>

## Why this matters

A vehicle's electronic control units communicate over the Controller Area Network (CAN). Classic CAN does not authenticate messages, which means a device with access to the bus can inject frames that other units may trust.

The challenge is to distinguish malicious injections from the constant stream of legitimate messages. This project builds attack-specific detectors that analyse traffic over time, raise alerts, and expose their decisions through a live replay dashboard.

## Dataset & investigation

The project uses the **HCRL Car-Hacking dataset** from the Hacking and Countermeasure Research Lab, Korea University. It contains normal vehicle traffic mixed with four labelled attack types:

| Attack | Description | Injected CAN ID (observed) |
|---|---|---|
| DoS | High-priority message flooding | `0000` |
| Fuzzy | Random IDs and payloads | Varies |
| Gear spoofing | Fake gear-position messages | `043f` |
| RPM spoofing | Fake engine-RPM messages | `0316` |

Each attack file contains 300 attack episodes. An episode is a burst of injected messages; legitimate messages continue to appear during the same window.

| Recording | Messages | Attack share | Episodes |
|---|---:|---:|---:|
| DoS | 2,774,703 | 21.2% | 300 |
| Fuzzy | 2,947,792 | 16.7% | 300 |
| Gear | 3,552,074 | 16.8% | 300 |
| RPM | 3,730,634 | 17.6% | 300 |

### Data preparation was part of the work

The raw files needed more than a straightforward CSV load:

- **Variable-length rows:** CAN frames with fewer than eight data bytes shift the label position. The parser extracts the final non-empty field as the regular/injected label.
- **Concatenated recordings:** each attack file contains an attack recording followed by a normal-only recording, separated by a large timestamp gap. Feature calculations respect recording boundaries so the gap does not create artificial timing values.
- **Repeated normal traffic:** the normal-only segment is identical across all four files (891,068 messages, verified row by row). It is retained once rather than duplicated across attack datasets, avoiding repeated samples and potential train/test contamination.
- **Interleaved labels:** regular and injected messages coexist within attack windows. Attack episodes are therefore grouped by time, rather than treating every label transition as a new episode.

The exploration also surfaced a non-obvious DoS effect: during heavily attacked seconds, total bus traffic was lower than in calm periods. The cause was not established, so the project treats this as an observed dataset behaviour rather than assuming a mechanism.

<p align="center">
  <img src="reports/figures/class_balance.png" alt="Class balance in the CAN attack recordings" width="48%" />
  <img src="reports/figures/interarrival.png" alt="CAN message inter-arrival time analysis" width="48%" />
</p>

## Feature engineering & detection

A total of **34 causal features** are computed from the current message and preceding traffic. No future messages are used, allowing the same feature logic to run incrementally in the API.

| Feature group | Signals captured |
|---|---|
| Global timing | Inter-arrival time, rolling message rates, recent gap statistics |
| Per-ID timing | Time since the same ID last appeared and deviation from its recent/normal rhythm |
| Per-ID frequency | Per-ID counts, traffic share, and recent ID diversity |
| Payload change | Byte/bit changes relative to the previous message with the same ID |
| Payload shape | Byte statistics, zero-byte count, deviation from recent payload patterns |
| Identity | Whether an ID is known from normal traffic and whether its data length matches |

Four LightGBM models are trained independently: DoS, Fuzzy, Gear, and RPM. A second **payload-agnostic** model set removes all 17 payload features to test whether timing, frequency, and identity signals can still detect attacks without relying on message contents.

```mermaid
flowchart LR
    A[CAN recordings] --> B[Cleaning and parsing]
    B --> C[34 causal streaming features]
    C --> D1[DoS model]
    C --> D2[Fuzzy model]
    C --> D3[Gear model]
    C --> D4[RPM model]
    D1 --> E[K-within-T alert logic]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F[FastAPI service]
    F --> G[Live dashboard]
```

## How the evaluation was designed

Near-perfect scores can be a warning sign, especially on a structured vehicle dataset. I used several checks to reduce leakage and investigate whether the models were learning meaningful attack behaviour or exploiting dataset-specific shortcuts.

1. **Chronological splitting:** each recording is split into contiguous 70% train, 15% validation, and 15% test blocks. A random split could place neighbouring messages from the same traffic sequence in both training and test data.
2. **Separate validation and test roles:** LightGBM early stopping uses validation PR-AUC, and the classification threshold is selected on validation to maximize F1. The test block is not used for model or threshold tuning.
3. **Normal baseline isolation:** per-ID normal rhythm and data-length statistics are learned from the first 60% of the normal-only recording, which is kept out of the test data.
4. **Feature-group ablation:** models are retrained with individual feature groups and with groups removed to identify which signals drive the predictions.
5. **Cross-attack transfer:** a detector trained on one attack is tested against other attack types to check whether it learned a general injection pattern.
6. **Payload-agnostic comparison:** all 17 payload features are removed and the experiment is repeated to test reliance on fixed injected values.
7. **Episode- and alert-level evaluation:** alongside message precision, recall, and F1, the evaluation measures how many attack episodes are detected, alert latency, and false alerts outside attack windows.

These checks do not prove generalization to unseen vehicles or attacks. They help expose where the strong benchmark scores come from and where the detector is likely to struggle.

## Results

Results below are measured on the held-out chronological test blocks from the attack recordings.

| Attack | Full-model F1 | Payload-agnostic F1 | Test episodes alerted |
|---|---:|---:|---:|
| DoS | 1.000 | 1.000 | 100% |
| Fuzzy | 1.000 | 0.996 | 100% |
| Gear spoofing | 1.000 | 0.973 | 100% |
| RPM spoofing | 1.000 | 0.976 | 100% |

### What the sanity checks revealed

The full-model results are not evidence that the problem is solved. The recorded Gear and RPM attacks use fixed spoofed payload values. The feature ablation confirmed that payload shape alone can achieve an F1 of 1.000 for both attacks, revealing a strong dataset shortcut.

The payload-agnostic experiment is a more demanding check: despite removing payload information, all test attack episodes were still alerted. However, message-level false positives rose sharply for Gear and RPM (about 691 and 639 per minute respectively). The breakdown showed that almost all of these occurred on the spoofed CAN ID during genuine attack windows, where timing-only features cannot distinguish messages from the legitimate ECU and the attacker.

Cross-attack testing also showed that the detectors are **attack-specific**: performance generally collapses when a model is evaluated on a different attack type. This is why the system uses separate detectors and why its results should not be interpreted as a universal CAN intrusion detector.

### Streaming consistency & alerting

The streaming feature extractor was checked against the batch implementation on the first 200,000 Gear messages. Output probabilities matched exactly (maximum difference: 0), and all alert decisions matched.

The alert layer groups flagged messages using a per-detector K-within-T rule, with nearby alerts merged. K and T were selected on validation data. On the held-out test blocks, every attack episode was alerted for both detector configurations. No false alerts were observed in approximately 126–150 seconds of attack-free test traffic per attack; this is a limited clean window, not proof of a zero long-term false-alert rate.

<p align="center">
  <img src="reports/figures/latency_payload_agnostic.png" alt="Payload-agnostic detector alert timing across attack episodes" width="78%" />
</p>

## Live dashboard

The frontend is hosted on GitHub Pages and connects to the FastAPI inference service deployed on Railway. It replays the processed recordings through the service; it is **not connected to a physical vehicle or live CAN hardware**.

- Choose an attack recording or normal traffic.
- Switch between full-feature and payload-agnostic detector sets.
- Adjust replay speed and recording duration.
- Monitor message volume, injected traffic, and flagged messages.
- Compare ground truth with detector activity on the attack timeline.
- Inspect per-detector state and consolidated alert events.

| Normal traffic | Attack traffic |
|---|---|
| ![Normal traffic dashboard](reports/figures/normal.png) | ![Attack traffic dashboard](reports/figures/attack.png) |

| Replay controls | Live monitoring statistics |
|---|---|
| ![Replay controls](reports/figures/sidebar.png) | ![Dashboard statistics](reports/figures/stats.png) |

<p align="center">
  <img src="reports/figures/stats2.png" alt="Additional dashboard monitoring statistics" width="100%" />
</p>

## Limitations

- The dataset represents one vehicle and a limited set of attack scenarios.
- The tested attacks are relatively crude; stealthier, low-rate injections with changing payloads were not evaluated.
- Models do not reliably transfer across attack types.
- Payload-agnostic Gear/RPM models produce many message-level false positives during genuine attack windows.
- False-alert testing covers only a short attack-free portion of each test recording.
- The public API has no authentication and is a demonstration service, not a production-secure vehicle security system.

## Dataset reference

Hacking and Countermeasure Research Lab (HCRL), Korea University: [Car-Hacking Dataset](https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset).

H. M. Song, J. Woo, H. K. Kim, “In-vehicle network intrusion detection using deep convolutional neural network,” *Vehicular Communications*, vol. 21, 2020.

## Author

**Mariam Elsherbeny** · [GitHub](https://github.com/mariam-elsherbeny) · [LinkedIn](https://www.linkedin.com/in/mariam-el-sherbeny/)

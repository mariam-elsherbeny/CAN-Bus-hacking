# CAN Bus Attack Detector

Real-time detection of cyberattacks on a vehicle's Controller Area Network (CAN) bus, with streaming inference, recorded-traffic replay, and a live web dashboard.

![Dashboard during an attack](reports/figures/dashboard_attack.png)

> **Status: deployed demo.** The project includes data preparation, engineered features, per-attack LightGBM detectors, an alert rule, a streaming FastAPI service, recorded-traffic replay, and a browser-based dashboard. The dashboard is hosted on GitHub Pages and the API is hosted on Railway. The deployed demo replays processed recordings on the API host; it is not connected to a physical vehicle or live CAN hardware.

## Results at a glance

- **Four attacks, one detector each** (DoS, Fuzzy, Gear spoofing, RPM spoofing), trained with LightGBM on 34 engineered features.
- On a time-ordered test block every attack reaches **F1 of about 1.0**, and **100% of attack episodes raise an alert**, usually on the first injected message.
- That score is real but partly a **dataset shortcut**: all injected Gear/RPM messages carry one fixed fake value. Without any payload information the detector still catches **100% of episodes within a few milliseconds** (F1 of about 0.97).
- The alert rule produced **no false alerts** in about two minutes of attack-free test traffic per attack. That is a small sample, see [Limitations](#limitations).
- The streaming feature extractor reproduces the batch features exactly (identical alert decisions on 200,000 messages), and the service scores about **5,000 messages/s on a laptop** against about 2,000 messages/s on the recorded bus.
- The models are **attack-specific**: a model trained on one attack does not reliably detect another.

Details, tables and caveats are in [Results](#results).

## The problem

Modern cars run dozens of small computers (engine, brakes, dashboard...) that talk over a shared network called the **CAN bus**. Each message has an **ID** (what it is about) and up to 8 bytes of **data** (for example, an RPM value). CAN has no built-in authentication, so any device plugged into the bus can send messages and every other computer trusts them.

This project trains models that read the message stream and flag attacks, then replays a recorded log as if it were a live car and shows the status on a dashboard.

## System overview

```mermaid
flowchart LR
    A[Recorded CAN log] -->|replay.py, original timing| B[POST /messages]
    B --> C[Streaming feature extractor<br/>34 features, per-ID state]
    C --> D1[DoS model]
    C --> D2[Fuzzy model]
    C --> D3[Gear model]
    C --> D4[RPM model]
    D1 & D2 & D3 & D4 --> E[Alert rule<br/>K flags within T ms]
    E --> F[/status, /alerts, /history/]
    F --> G[HTML/CSS/JS dashboard]
```

Each message passes through the streaming extractor, one LightGBM detector per attack type, and an alert rule (K flagged messages within T milliseconds, with nearby alerts merged). The dashboard polls the service and shows the current state, a timeline of ground truth against alerts, and the alert log.

## Dataset

[HCRL Car-Hacking dataset](https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset) (Hacking and Countermeasure Research Lab, Korea University): real CAN traffic recorded from a car, with labelled injected messages.

| File | Attack | What the attacker does | Injected ID (observed) |
|------|--------|------------------------|------------------------|
| DoS | Denial of service | Floods the bus with high-priority messages | `0000` |
| Fuzzy | Fuzzing | Sends messages with random IDs and data | random (up to 2,048 different IDs) |
| Gear | Spoofing | Sends fake gear-position messages | `043f` |
| RPM | Spoofing | Sends fake engine-RPM messages | `0316` |

Each message is labelled `R` (regular) or `T` (injected).

### What the data looks like after parsing

Numbers below are computed from the attack recording of each file (see "Data quality findings" for what that means).

| File | Messages | Attack share | Attack episodes | Episode length (median) |
|------|---------:|-------------:|----------------:|------------------------:|
| DoS | 2,774,703 | 21.2% | 300 | 4.6 s |
| Fuzzy | 2,947,792 | 16.7% | 300 | 5.2 s |
| Gear | 3,552,074 | 16.8% | 300 | 3.4 s |
| RPM | 3,730,634 | 17.6% | 300 | 3.5 s |

Each file contains exactly 300 attack episodes, which matches the dataset's documentation. An *episode* is a burst of injected messages; inside it, injected and regular messages are interleaved.

### Data quality findings

Things I found while exploring the data, and how the pipeline handles them:

1. **Misaligned labels in the raw CSVs.** The files have no header, and messages with fewer than 8 data bytes have fewer columns, so the `R`/`T` flag lands in a different column. The parser takes the last non-empty value of each row as the flag.
2. **Each file is two recordings glued together.** An attack recording is followed by a normal-only recording, with a large jump in timestamps between them (22 s in DoS, up to about 7,700 s in RPM). Time-gap features are computed inside each recording, so these jumps never create fake values.
3. **The normal-only recording is identical in all four files** (the same 891,068 messages, confirmed row by row). Stacking the files naively would count it four times and distort the class balance, and copies of the same rows could end up in both train and test, inflating scores. The pipeline keeps a single copy.
4. **Attack messages are interleaved with regular ones** inside an attack window, so the label flips constantly. Counting label changes gives hundreds of thousands of fake "segments"; grouping attack messages by time gives the correct 300 episodes.

### A DoS flood makes the bus quieter, not busier

In heavily attacked seconds the bus carried about 1,140 messages/s, against about 1,810 in calm seconds (the normal-only recording runs at about 1,850). Regular traffic dropped by about 1,200 messages/s while only about 530 attack messages/s were injected, so it is not simple one-for-one displacement. Every regular ID kept about a third of its messages (33-36%) whatever its priority or rate, with at most a slight bias against low-priority IDs. The cause is not established. Practical consequence: regular messages inside an attack look different from normal ones, so models are evaluated per attack episode.

## Approach

1. **Parse and clean** the raw logs (hex to numbers, label fix, sorting, duplicate removal) and save them as Parquet.
2. **Engineer features** that only use the current and past messages, so the same code can work on a live stream (34 features in six groups):

   | Group | What it measures |
   |---|---|
   | Global timing | time between messages, message rate over 100 ms and 1 s, rolling gap statistics over 50 messages |
   | Per-ID timing | time since the previous message of the same ID, and how it compares with that ID's recent and normal rhythm |
   | Per-ID frequency | how many messages of the same ID arrived in the last 100 ms and 1 s, its share of the last 50 messages, how many different IDs appeared |
   | Payload change | bits and bytes changed since the previous message of the same ID |
   | Payload shape | byte mean/std, number of zero bytes, distance from the ID's recent average payload |
   | Identity | whether the ID was ever seen in normal traffic, whether its data length matches the normal one |

   The "normal rhythm" and "normal data length" of each ID are learned from the first 60% of the normal-only recording. That part is kept out of the test data.
3. **Split in contiguous time blocks** (70% train, 15% validation, 15% test) inside each recording. A random split would leak neighbouring messages between train and test, and a plain "last 20%" split would leave almost no attacks in the test set.
4. **Train one LightGBM model per attack.** Only the engineered features are inputs (no raw ID, no raw bytes). Early stopping uses validation PR-AUC, and the decision threshold is chosen on the validation block to maximize F1. The test block is never used for tuning.
5. **Evaluate at three levels:** per message (precision, recall, F1), per attack episode (was it caught, and how many milliseconds after its first injected message?) and per alert (see below). Test results are reported on the attack recording only, where attacks and regular messages are interleaved.
6. **Check the result before trusting it** (ablation, transfer, payload-agnostic variant, false-positive analysis).
7. **Turn message flags into alerts.** A single flagged message is not an alert. An alert is raised when at least K flagged messages fall within T milliseconds, and alerts less than 1 s apart are merged. K and T are chosen per detector on the validation block.
8. **Serve it.** A streaming feature extractor (`features.py`) computes the same 34 features one message at a time, so the FastAPI service can score a live stream. The FastAPI service accepts streamed message batches and can also run recorded-traffic replay. The HTML/CSS/JavaScript dashboard polls the API for status, history, and alerts.

## Results

All offline numbers are from the last 15% of each attack recording (the test block). The test block holds 35 (DoS), 49 (Fuzzy), 44 (Gear) and 44 (RPM) attack episodes. *Latency* is the time from the first injected message of an episode to the first alert inside it, in recording time.

### Stage 3: LightGBM with all features (message level)

| Attack | Message errors (FP / FN) | F1 | Episodes caught | Median latency | Message-level false alarms |
|---|---|---:|---:|---:|---:|
| DoS | 0 / 0 | 1.000 | 35 / 35 | 0 ms | 0 per min |
| Fuzzy | 9 / 2 | 0.9999 | 49 / 49 | 0 ms | 1.3 per min |
| Gear | 0 / 0 | 1.000 | 44 / 44 | 0 ms | 0 per min |
| RPM | 3 / 1 | 1.000 | 44 / 44 | 0 ms | 0.6 per min |

Scores this high deserve suspicion, so I looked for the reason instead of reporting them as they are.

![Top features per attack](reports/figures/importance_gear.png)

### Why the scores are so high

**Feature-group ablation.** I retrained using only one feature group at a time (F1 on the test block):

| Only this group | DoS | Fuzzy | Gear | RPM |
|---|---:|---:|---:|---:|
| Identity (known ID, data length) | 1.000 | 0.993 | 0.000 | 0.000 |
| Per-ID timing | 1.000 | 0.983 | 0.959 | 0.961 |
| Per-ID frequency | 1.000 | 0.981 | 0.944 | 0.943 |
| Payload shape | 0.938 | 1.000 | 1.000 | 1.000 |
| Payload change | 0.000 | 0.993 | 0.046 | 0.078 |
| Global timing | 0.763 | 0.757 | 0.659 | 0.795 |

Removing any single group leaves F1 at 0.99 or above, so the signals are redundant. DoS and Fuzzy are simple: the injected IDs never occur in normal traffic. For Gear and RPM, all injected messages carry one **fixed payload**, so payload shape alone gives F1 of 1.000. This is also why the first injected message of every episode is caught (latency 0 ms): the model recognizes the fake value, not the burst.

**Transfer between attacks.** Training on one attack and testing on another gives F1 of about 0 almost everywhere (Gear to RPM and RPM to Gear are both 0.000). The models learned each attack's own signature, not a general notion of injection. One cell is unexplained: a Gear-trained model scores 0.974 on DoS.

### Stage 3.1: payload-agnostic detector

A real spoofer could vary the value it sends, which would remove the shortcut above. To see how the detector does without it, I removed all 17 payload features (timing, frequency and identity remain) and kept everything else the same.

| Attack | F1 (full → payload-agnostic) | Episodes caught | Latency p95 / max | Message-level false alarms |
|---|---|---:|---:|---:|
| DoS | 1.000 → 1.000 | 35 / 35 | 0 / 0 ms | 0 per min |
| Fuzzy | 1.000 → 0.996 | 49 / 49 | 0 / 3.0 ms | 20 per min |
| Gear | 1.000 → 0.973 | 44 / 44 | 1.2 / 3.8 ms | 691 per min |
| RPM | 1.000 → 0.976 | 44 / 44 | 2.5 / 5.4 ms | 639 per min |

Timing and frequency alone are enough: every episode is still caught, a few milliseconds later at worst (a few messages, at about 1,800 messages/s).

![Share of episodes alerted over time](reports/figures/latency_payload_agnostic.png)

### Stage 3.2: where the payload-agnostic false alarms come from

The false alarms on Gear and RPM look bad, so I sorted every false positive (a regular message flagged as an attack) into four buckets:

| Attack | In an episode, on the spoofed ID | In an episode, other ID | Within 1 s after an episode | Elsewhere |
|---|---:|---:|---:|---:|
| Gear | 98.7% | 0% | 1.3% | 0% |
| RPM | 98.4% | 0% | 1.5% | 0.1% |

In Gear and RPM episodes the spoofed ID has two senders, the real ECU and the attacker. A model that sees only timing cannot tell them apart, so it flags about a third of the real messages on that ID during an episode (33% for Gear, 27% for RPM). The full model flags none of them because it can see the value. Outside attacks the payload-agnostic model almost never raises a false alarm (43 and 49 flagged messages in a test block of about 440,000 regular messages).

So the message-level "false alarms per minute" overstates the problem: an alert raised during a real attack is a correct alert. What matters is the false alerts *outside* attacks, measured next.

### Stage 4: streaming features and alert rule

**Streaming extractor.** `features.py` computes the 34 features incrementally with per-ID state. On the first 200,000 Gear messages, the model's output probabilities were identical to the ones computed from the batch features (maximum difference 0), and 100% of alert decisions matched. The streaming code is also much faster than needed (about 14 µs per message in a synthetic benchmark).

**Alert rule.** An alert needs K flagged messages within T ms. K and T are chosen per detector on the validation block (most alerts caught, then fewest false alerts, then lowest latency) and reported on the test block:

| Attack | Detector | Rule | Episodes caught | Alert latency median / p95 / max | False alerts |
|---|---|---|---:|---:|---:|
| DoS | full | K=1, T=100 ms | 100% | 0 / 0 / 0 ms | 0 |
| DoS | payload-agnostic | K=1, T=100 ms | 100% | 0 / 0 / 0 ms | 0 |
| Fuzzy | full | K=1, T=100 ms | 100% | 0 / 0 / 0 ms | 0 |
| Fuzzy | payload-agnostic | K=1, T=100 ms | 100% | 0 / 0 / 3.0 ms | 0 |
| Gear | full | K=1, T=100 ms | 100% | 0 / 0 / 0 ms | 0 |
| Gear | payload-agnostic | K=1, T=100 ms | 100% | 0 / 1.2 / 3.8 ms | 0 |
| RPM | full | K=1, T=100 ms | 100% | 0 / 0 / 0 ms | 0 |
| RPM | payload-agnostic | K=2, T=5 ms | 100% | 1.4 / 5.5 / 7.2 ms | 0 |

There were **no false alerts even without the rule** (every flagged message counted as an alert), so the rule had nothing to filter on this data and mostly picked K=1. The evidence is thin: each attack has only about 126 to 150 seconds of attack-free test traffic, so "0 false alerts" means none in those two minutes, not zero per hour.

### Stage 5: live replay through the service

Replaying one minute of the Gear test block through the running service (all four detectors active, original timing):

| Detector | Episodes caught | Alert latency median / p95 / max | False alerts |
|---|---:|---:|---:|
| Gear | 10 / 10 | 0 / 0 / 0 ms | 0 |
| RPM | 10 / 10 | 352 / 779 / 946 ms | 0 |
| DoS | 0 / 10 | - | 0 |
| Fuzzy | 0 / 10 | - | 0 |

The Gear detector reproduces the offline result. The DoS and Fuzzy detectors stay silent on Gear traffic. The RPM detector eventually alerts inside every Gear episode, but only after the burst has built up, which is consistent with the transfer finding above. So "which detector fired" is only a hint, and the dashboard's "under attack" means that *any* detector is alerting. The service processed about 5,000 messages/s on a laptop (feature extraction plus four models).

## Live demo

- **Dashboard:** [Open CAN Bus Attack Detector](https://mariam-elsherbeny.github.io/CAN-Bus-hacking/)
- **FastAPI service:** [Open API documentation](https://can-bus-hacking-production.up.railway.app/docs)
- **API health:** [Check service health](https://can-bus-hacking-production.up.railway.app/health)

The dashboard is a static GitHub Pages site configured to connect automatically to the deployed Railway API. Visitors do not need to copy the API URL or open the API documentation first. The dashboard connects to the deployed API automatically.

The dashboard is titled **CAN Bus Attack Detector** and uses a matching vehicle-network security emblem as its brand mark and browser tab icon.\n\nThe dashboard provides:
- **Live status:** connection state and whether any detector is currently alerting.
- **Traffic overview:** message volume, injected-message ground truth, and flagged-message counts over time.
- **Attack timeline:** ground truth compared with detector activity.
- **Detector status:** per-detector flagged counts, alert counts, and alert-rule settings.
- **Alert log:** recent consolidated alert events.
- **Replay controls:** choose an attack recording or normal traffic, detector set, replay speed, and duration; then start, stop, or reset the service.

![Dashboard timeline](reports/figures/dashboard_timeline.png)

![Demo](reports/figures/demo.gif)

## Limitations

- **The attacks are crude.** They are high-rate injections with fixed payloads, unknown IDs or random data. The detectors rely on that. A low-rate spoofer that varies its values is not tested here, and I would expect both detector sets to struggle.
- **Models do not transfer across attacks** (see above). This is a per-attack benchmark, not a general intrusion detector, and the service's per-detector attribution is only a hint.
- **Little evidence on false alerts.** About two minutes of attack-free test traffic per attack, no false alerts. That cannot rule out a rate of dozens per hour.
- **One car, one recording session.** There is no test on another vehicle, and the system has only seen replayed recordings, not a live bus.
- **Latencies are in recording time.** They do not include the replay batching (20 ms by default) or network time.

## Roadmap

- [x] Dataset parsing, cleaning and data-quality checks
- [x] Exploratory analysis and plots
- [x] Feature engineering and time-block evaluation
- [x] Full and payload-agnostic LightGBM detectors
- [x] Alert rules and streaming feature equivalence
- [x] FastAPI prediction and replay service
- [x] HTML/CSS/JavaScript dashboard
- [x] GitHub Pages frontend deployment
- [x] Railway API deployment
- [ ] API-key authentication and safer public access
- [ ] Stealthier-attack test (thinned injection, features recomputed)
- [ ] Docker setup
- [ ] Optional: small LSTM, only if it adds something on the harder (payload-agnostic, low-rate) setting

## Repository structure

```
common.py                       shared imports, paths and constants
features.py                     streaming feature extractor (used by the service)
requirements.txt                dependencies
01_explore_and_clean.py         parsing, cleaning, validation, attack analysis
02_feature_engineering.py       batch feature construction
03_train_baseline.py            time-block split, LightGBM per attack, evaluation
03_1_payload_agnostic.py        detector without payload features, compared with the full one
03_2_false_positive_analysis.py where the payload-agnostic false alarms come from
04_streaming_equivalence.py     streaming features vs batch features
04_1_alert_rule.py              alert rule (K flags within T ms), writes models/detectors.json
lgbm_sanity_check.py            ablation, first-message check, cross-attack transfer
check_dos_bus_load.py           DoS traffic check (added vs displaced messages)
api.py                          FastAPI inference and replay service
replay.py                       command-line replay client and alert scoring
dashboard/                       static HTML/CSS/JS dashboard

data/car-hacking-dataset/       original dataset files (not committed)
data/processed/                 cleaned files (not committed)
data/features/                  feature files (not committed)
models/                         trained models and detectors.json (not committed)
reports/                        metrics and result tables (CSV)
reports/figures/                plots and screenshots
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

Download the HCRL Car-Hacking dataset into `data/car-hacking-dataset/Car-Hacking/` (file names can be changed in `common.py`).

**1. Build the data, features and models** (run in order, cell by cell in VS Code or from the terminal):

```bash
python 01_explore_and_clean.py
python 02_feature_engineering.py
python 03_train_baseline.py
python 03_1_payload_agnostic.py
python 04_1_alert_rule.py          # also writes models/detectors.json for the service
# optional checks
python 03_2_false_positive_analysis.py
python lgbm_sanity_check.py
python 04_streaming_equivalence.py
python check_dos_bus_load.py
```

**2. Run locally** (project folder, virtual environment active):

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Then open `dashboard/index.html` in a browser. It defaults to the deployed Railway API; to use a local API, update `API_BASE` in `dashboard/app.js` to `http://127.0.0.1:8000`. For the deployed demo, open the [GitHub Pages dashboard](https://mariam-elsherbeny.github.io/CAN-Bus-hacking/); it connects to Railway automatically.

To replay from the command line instead, run `python replay.py --attack gear --max-seconds 60`. Add `--detector agnostic` for the payload-agnostic models or `--source normal` for attack-free traffic.

### Deployment notes

- The dashboard is deployed from the `dashboard/` directory to GitHub Pages using `.github/workflows/deploy-dashboard.yml`.
- The API is deployed from the repository root to Railway using `requirements-api.txt` and `uvicorn api:app --host 0.0.0.0 --port $PORT`.
- Railway needs the system package `libgomp1` for LightGBM. Set `RAILPACK_DEPLOY_APT_PACKAGES=libgomp1` in the service variables.
- The API currently has no authentication. Its replay and reset endpoints are publicly reachable; add authentication before treating the service as production-secure.
- The deployed replay endpoints require the processed Parquet recordings and feature metadata to be present on the API host.

Python 3.10 or newer is recommended.

Python 3.10 or newer is recommended.

## Credits

Dataset: Hacking and Countermeasure Research Lab (HCRL), Korea University. Please cite the paper listed on the dataset page when using it:

> H. M. Song, J. Woo, H. K. Kim, "In-vehicle network intrusion detection using deep convolutional neural network," *Vehicular Communications*, vol. 21, 2020.

## Author

Mariam Elsherbeny, AI/ML Engineer. [GitHub](#) · [LinkedIn](#)
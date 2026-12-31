"""CAN bus attack detector - prediction service (FastAPI).

    uvicorn api:app --port 8000
    DETECTOR=agnostic uvicorn api:app --port 8000      # payload-agnostic models

Needs (all produced by earlier stages):
  models/detectors.json              written by 04_1_alert_rule.py
  models/lgbm_*.txt                  written by 03_train_baseline.py / 03_1_payload_agnostic.py
  data/features/baseline_id_stats.parquet, feature_cols.json   written by 02
  features.py                        the streaming feature extractor

How it works: every message goes through the streaming feature extractor, then through
one LightGBM detector per attack type, then through the alert rule (K flagged messages
within T ms = alert, alerts closer than 1 s are merged). Messages must arrive in
timestamp order; call POST /reset before a new recording.

Endpoints
  POST /messages?detail=0|1   body {"messages": [{"ts","id","dlc","data","label"?}, ...]}
  GET  /status                under-attack flag, per-detector state, throughput
  GET  /alerts?limit=50       latest alert events
  GET  /history?bins=60       per-second counts (messages, injected, flagged, alert)
  POST /reset?detector=full|agnostic
  GET  /health

Env: DETECTOR=full|agnostic, PREDICT_THREADS=<n> (optional), CAN_FEAT, CAN_MODELS
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import BaseModel, Field

from features import StreamingFeatureExtractor

FEAT = Path(os.environ.get("CAN_FEAT", "data/features"))
MODELS = Path(os.environ.get("CAN_MODELS", "models"))
HOLD = 1.0                       # s; alert runs closer than this are one alert
# optional speed experiment: PREDICT_THREADS=1 makes LightGBM predict single-threaded,
# which is often faster for the small batches used here
PREDICT_KW = {"num_threads": int(os.environ["PREDICT_THREADS"])} if "PREDICT_THREADS" in os.environ else {}
MAX_BINS, MAX_EVENTS = 900, 500


class Msg(BaseModel):
    ts: float
    id: int
    dlc: int
    data: list[int] = Field(default_factory=list)
    label: int | None = None     # ground truth, only used for the dashboard in replay mode


class Batch(BaseModel):
    messages: list[Msg]


class Detector:
    """One LightGBM model + its alert rule state."""

    def __init__(self, attack: str, cfg: dict, feature_cols: list[str]):
        self.attack = attack
        self.booster = lgb.Booster(model_file=str(MODELS / Path(cfg["model"]).name))
        self.idx = np.array([feature_cols.index(c) for c in cfg["features"]])
        self.thr = float(cfg["threshold"])
        self.k = int(cfg["k"])
        self.window = float(cfg["t_ms"]) / 1000.0
        self.reset()

    def reset(self):
        self.flagged: deque = deque()
        self.last_on: float | None = None
        self.open_event: dict | None = None
        self.n_flagged = 0
        self.n_alerts = 0


class Engine:
    def __init__(self, detector: str):
        path = MODELS / "detectors.json"
        if not path.exists():
            raise RuntimeError(f"{path} not found - run 04_1_alert_rule.py first")
        cfg = json.load(open(path))
        key = {"agnostic": "payload-agnostic"}.get(detector, detector)     # name used in detectors.json
        self.detector = "agnostic" if key == "payload-agnostic" else key
        self.extractor = StreamingFeatureExtractor.from_files(FEAT)
        fc = self.extractor.feature_cols
        self.dets = {}
        for attack, d in cfg.items():
            if key not in d:
                raise ValueError(f"detector '{detector}' not in {path} for {attack}")
            self.dets[attack] = Detector(attack, d[key], fc)
        self.reset()

    def reset(self):
        self.extractor.reset()
        for d in self.dets.values():
            d.reset()
        self.msgs = 0
        self.busy = 0.0
        self.last_ts: float | None = None
        self.next_event_id = 1
        self.events: deque = deque(maxlen=MAX_EVENTS)
        self.bins: OrderedDict = OrderedDict()

    def _bin(self, t: float) -> dict:
        key = int(t)
        b = self.bins.get(key)
        if b is None:
            b = self.bins[key] = {"t": key, "msgs": 0, "injected": 0,
                                  "flagged": {a: 0 for a in self.dets},
                                  "alert": {a: False for a in self.dets}}
            while len(self.bins) > MAX_BINS:
                self.bins.popitem(last=False)
        return b

    def process(self, msgs: list[Msg], detail: bool = False) -> dict:
        n = len(msgs)
        if n == 0:
            return {"processed": 0, "flagged": {}, "under_attack": False, "new_alerts": []}
        ts = [m.ts for m in msgs]
        if any(b < a for a, b in zip(ts, ts[1:])) or (self.last_ts is not None and ts[0] < self.last_ts):
            raise ValueError("messages must arrive in timestamp order (POST /reset for a new recording)")
        t0 = time.perf_counter()

        X = np.empty((n, len(self.extractor.feature_cols)), dtype=np.float32)
        for i, m in enumerate(msgs):
            X[i] = self.extractor.update(m.ts, m.id, m.dlc, m.data)

        bins = [self._bin(t) for t in ts]
        for b, m in zip(bins, msgs):
            b["msgs"] += 1
            if m.label:
                b["injected"] += 1

        new_events, flagged_counts, on_ts = [], {}, {}
        for det in self.dets.values():
            flags = det.booster.predict(X[:, det.idx], **PREDICT_KW) >= det.thr
            flagged_counts[det.attack] = int(flags.sum())
            on_list = []
            dq = det.flagged
            for i in range(n):
                t = ts[i]
                if flags[i]:
                    dq.append(t)
                    det.n_flagged += 1
                    bins[i]["flagged"][det.attack] += 1
                while dq and dq[0] <= t - det.window:
                    dq.popleft()
                if len(dq) >= det.k:                       # alert rule: >= K flags within T
                    bins[i]["alert"][det.attack] = True
                    if det.last_on is None or t - det.last_on > HOLD:
                        ev = {"id": self.next_event_id, "detector": det.attack,
                              "start_ts": t, "end_ts": t}
                        self.next_event_id += 1
                        det.n_alerts += 1
                        det.open_event = ev
                        self.events.append(ev)
                        new_events.append(dict(ev))
                    else:
                        det.open_event["end_ts"] = t
                    det.last_on = t
                    if detail:
                        on_list.append(t)
            on_ts[det.attack] = on_list

        self.msgs += n
        self.last_ts = ts[-1]
        self.busy += time.perf_counter() - t0
        out = {"processed": n, "flagged": flagged_counts, "new_alerts": new_events,
               "under_attack": bool(self.active())}
        if detail:
            out["on_ts"] = on_ts
        return out

    def active(self) -> list[str]:
        if self.last_ts is None:
            return []
        return [a for a, d in self.dets.items()
                if d.last_on is not None and self.last_ts - d.last_on <= HOLD]

    def status(self) -> dict:
        act = self.active()
        return {
            "detector": self.detector, "messages": self.msgs, "last_ts": self.last_ts,
            "under_attack": bool(act), "active": act,
            "alerts_total": sum(d.n_alerts for d in self.dets.values()),
            "service_msgs_per_s": self.msgs / self.busy if self.busy else None,
            "per_detector": {a: {"active": a in act, "flagged": d.n_flagged, "alerts": d.n_alerts,
                                 "k": d.k, "t_ms": d.window * 1000, "threshold": d.thr}
                             for a, d in self.dets.items()},
        }


engine: Engine | None = None
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = Engine(os.environ.get("DETECTOR", "full"))
    yield


app = FastAPI(title="CAN bus attack detector", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
REPLAY_STOP = threading.Event()
REPLAY_STATE = {"running": False, "state": "idle", "progress": 0.0, "message": "No replay started"}
REPLAY_THREAD = None

class ReplayRequest(BaseModel):
    attack: str = "gear"
    source: str = "attack"
    detector: str = "full"
    speed: float = 1.0
    seconds: int = 60

def _run_replay(opts):
    global engine
    try:
        proc = Path("data/processed")
        if opts["source"] == "normal":
            df = pd.read_parquet(proc / "normal_tail.parquet")
            cut = json.load(open(FEAT / "baseline_meta.json"))["baseline_cut_timestamp"]
            df = df[df.timestamp >= cut]
        else:
            df = pd.read_parquet(proc / f'{opts["attack"]}_attack.parquet')
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        start = int(len(df) * .85)
        first = max(0, start - 10000)
        eval_ts = float(df.timestamp.iloc[start])
        df = df.iloc[first:]
        df = df[df.timestamp <= eval_ts + opts["seconds"]].reset_index(drop=True)
        first_eval = start - first
        if df.empty or first_eval >= len(df):
            raise RuntimeError("No messages available in the selected replay window.")
        with lock:
            engine = Engine(opts["detector"])
        ts = df.timestamp.to_numpy()
        n, i, wall0, rec0 = len(df), 0, None, None
        while i < n and not REPLAY_STOP.is_set():
            j = i + 1
            while j < n and ts[j] < ts[i] + .020:
                j += 1
            if i >= first_eval:
                if wall0 is None:
                    wall0, rec0 = time.perf_counter(), ts[i]
                wait = wall0 + (ts[j - 1] - rec0) / opts["speed"] - time.perf_counter()
                if wait > 0:
                    REPLAY_STOP.wait(wait)
            chunk = df.iloc[i:j]
            batch = [Msg(ts=float(row.timestamp), id=int(row.can_id), dlc=int(row.dlc),
                         data=[int(row[f"b{k}"]) for k in range(8)], label=int(row.label))
                     for _, row in chunk.iterrows()]
            with lock:
                engine.process(batch)
            i = j
            REPLAY_STATE.update(progress=100.0 * i / n,
                                message=f"Replaying {opts['source']} traffic · {i:,}/{n:,} messages")
        if REPLAY_STOP.is_set():
            REPLAY_STATE.update(running=False, state="stopped", message="Replay stopped")
        else:
            REPLAY_STATE.update(running=False, state="finished", progress=100.0, message="Replay completed")
    except Exception as exc:
        REPLAY_STATE.update(running=False, state="error", message=str(exc))
    finally:
        REPLAY_STOP.clear()

@app.post("/replay/start")
def start_replay(req: ReplayRequest):
    global REPLAY_THREAD
    if req.attack not in {"dos", "fuzzy", "gear", "rpm"} or req.source not in {"attack", "normal"}:
        raise HTTPException(status_code=400, detail="Invalid recording selection")
    if req.detector not in {"full", "agnostic"} or not .25 <= req.speed <= 5 or not 5 <= req.seconds <= 300:
        raise HTTPException(status_code=400, detail="Invalid replay settings")
    if REPLAY_THREAD and REPLAY_THREAD.is_alive():
        raise HTTPException(status_code=409, detail="A replay is already running")
    REPLAY_STOP.clear()
    REPLAY_STATE.update(running=True, state="running", progress=0.0, message="Preparing recording")
    REPLAY_THREAD = threading.Thread(target=_run_replay, args=(req.dict(),), daemon=True)
    REPLAY_THREAD.start()
    return {"ok": True, "state": "running"}

@app.post("/replay/stop")
def stop_replay():
    REPLAY_STOP.set()
    return {"ok": True, "state": "stopping"}

@app.get("/replay/status")
def replay_status():
    return dict(REPLAY_STATE)



@app.get("/", include_in_schema=False)
def root():
    """Send visitors to the interactive API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"ok": True, "detector": engine.detector}


@app.post("/messages")
def post_messages(batch: Batch, detail: int = 0):
    with lock:
        try:
            return engine.process(batch.messages, bool(detail))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))


@app.get("/status")
def get_status():
    with lock:
        return engine.status()


@app.get("/alerts")
def get_alerts(limit: int = 50):
    with lock:
        return list(engine.events)[-limit:]


@app.get("/history")
def get_history(bins: int = 60):
    with lock:
        return list(engine.bins.values())[-bins:]


@app.post("/reset")
def post_reset(detector: str | None = None):
    global engine
    with lock:
        try:
            if detector and detector != engine.detector:
                engine = Engine(detector)
            else:
                engine.reset()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"ok": True, "detector": engine.detector}
"""Replay a recorded CAN log against the prediction service with its original timing,
then score the alerts against the ground-truth labels.

    uvicorn api:app --port 8000                       # terminal 1
    python replay.py --attack gear --max-seconds 60   # terminal 2

Replays the held-out TEST block of the recording (last 15%), preceded by a warm-up
stretch (sent at full speed, not scored) so the rolling windows are filled.
--source normal replays attack-free traffic instead (should raise no alerts).
Messages are sent in small batches (--batch-ms of recording time); a batch is sent when
its last message "happened", so batching adds up to that much delay.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROC, FEAT = Path("data/processed"), Path("data/features")
BYTES = [f"b{i}" for i in range(8)]
EPISODE_GAP, HOLD, GRACE = 1.0, 1.0, 1.0


def load_rows(attack: str, source: str, from_frac: float):
    if source == "normal":
        df = pd.read_parquet(PROC / "normal_tail.parquet")
        cut = json.load(open(FEAT / "baseline_meta.json"))["baseline_cut_timestamp"]
        df = df[df.timestamp >= cut]                 # baseline part stays out
    else:
        df = pd.read_parquet(PROC / f"{attack}_attack.parquet")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return df, int(len(df) * from_frac)


def episode_spans(ts, y):
    att = np.flatnonzero(y == 1)
    if len(att) == 0:
        return np.empty(0), np.empty(0)
    t = ts[att]
    brk = np.concatenate([[True], np.diff(t) > EPISODE_GAP])
    return t[brk], t[np.concatenate([brk[1:], [True]])]


def score(ts, y, on_ts):
    """Same definitions as 04_1_alert_rule.py."""
    on = np.isin(ts, np.asarray(on_ts, dtype=float)) if len(on_ts) else np.zeros(len(ts), bool)
    es, ee = episode_spans(ts, y)
    lat = np.full(len(es), np.nan)
    for j, (s, e) in enumerate(zip(es, ee)):
        lo, hi = np.searchsorted(ts, s, "left"), np.searchsorted(ts, e, "right")
        hit = np.flatnonzero(on[lo:hi])
        if len(hit):
            lat[j] = ts[lo + hit[0]] - s
    t = ts[on]
    n_false = 0
    if len(t):
        brk = np.concatenate([[True], np.diff(t) > HOLD])
        for rs, re_ in zip(t[brk], t[np.concatenate([brk[1:], [True]])]):
            i = np.searchsorted(es, re_, "right") - 1
            if not (i >= 0 and ee[i] + GRACE >= rs):
                n_false += 1
    clean = max((ts[-1] - ts[0]) - float(np.sum(ee - es + GRACE)), 0.0)
    ok = lat[~np.isnan(lat)] * 1000
    return {"episodes": len(es), "caught": int(np.sum(~np.isnan(lat))),
            "lat_median_ms": float(np.median(ok)) if len(ok) else np.nan,
            "lat_p95_ms": float(np.quantile(ok, 0.95)) if len(ok) else np.nan,
            "lat_max_ms": float(ok.max()) if len(ok) else np.nan,
            "false_alerts": n_false, "clean_s": clean}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", default="gear", choices=["dos", "fuzzy", "gear", "rpm"])
    ap.add_argument("--source", default="attack", choices=["attack", "normal"])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--detector", default=None, choices=["full", "agnostic"],
                    help="switch the service to this detector set (default: keep the current one)")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time, 10 = ten times faster")
    ap.add_argument("--batch-ms", type=float, default=20.0)
    ap.add_argument("--from-frac", type=float, default=0.85, help="start of the test block")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="recording seconds to score")
    ap.add_argument("--warmup", type=int, default=10_000, help="messages sent before the scored part")
    args = ap.parse_args()

    df, start = load_rows(args.attack, args.source, args.from_frac)
    first = max(0, start - args.warmup)
    df = df.iloc[first:]
    df = df[df.timestamp <= df.timestamp.iloc[start - first] + args.max_seconds].reset_index(drop=True)
    first_eval = start - first
    ts = df.timestamp.to_numpy()
    ids, dlcs = df.can_id.tolist(), df.dlc.tolist()
    data, labels = df[BYTES].to_numpy().tolist(), df.label.tolist()
    tl = ts.tolist()
    n = len(df)
    print(f"{n:,} messages ({first_eval:,} warm-up + {n - first_eval:,} scored, "
          f"{ts[-1] - ts[first_eval]:.1f} s of recording) at speed x{args.speed:g}")

    s = requests.Session()
    try:
        r = s.post(f"{args.url}/reset", params={"detector": args.detector} if args.detector else None)
        if r.status_code >= 400:
            raise SystemExit(f"service refused /reset: {r.text}")
    except requests.ConnectionError:
        raise SystemExit(f"cannot reach {args.url} - start the service first: uvicorn api:app --port 8000")
    print("service detector set:", r.json()["detector"])

    on = {}
    bw, i, wall0, rec0, last_print = args.batch_ms / 1000.0, 0, None, None, time.perf_counter()
    while i < n:
        j = min(n, max(i + 1, int(np.searchsorted(ts, ts[i] + bw, side="left"))))
        if i >= first_eval:
            if wall0 is None:
                wall0, rec0 = time.perf_counter(), ts[i]
            wait = wall0 + (ts[j - 1] - rec0) / args.speed - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        body = {"messages": [{"ts": tl[k], "id": ids[k], "dlc": dlcs[k], "data": data[k],
                              "label": labels[k]} for k in range(i, j)]}
        resp = s.post(f"{args.url}/messages", params={"detail": 1}, json=body)
        if resp.status_code >= 400:
            raise SystemExit(f"service error on /messages: {resp.text}")
        out = resp.json()
        if i >= first_eval:
            for a, lst in out["on_ts"].items():
                on.setdefault(a, []).extend(lst)
        if time.perf_counter() - last_print > 5:
            print(f"  t={ts[j - 1] - ts[first_eval]:6.1f}s  under_attack={out['under_attack']}")
            last_print = time.perf_counter()
        i = j

    ts_e, y_e = ts[first_eval:], np.asarray(labels[first_eval:])
    rows = []
    for a in sorted(on) if on else []:
        rows.append({"detector": a, **score(ts_e, y_e, on[a])})
    union = sorted({t for lst in on.values() for t in lst})
    rows.append({"detector": "any", **score(ts_e, y_e, union)})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"\n--- alerts vs ground truth ({args.source}, {args.attack}) ---")
    print(res.round(2).to_string(index=False))
    st = s.get(f"{args.url}/status").json()
    print(f"\nservice processing speed: {st['service_msgs_per_s']:,.0f} msgs/s "
          f"(the bus runs at about 2,000 msgs/s)")


if __name__ == "__main__":
    main()

"""Live dashboard for the CAN bus attack detector (Streamlit).

    streamlit run dashboard.py

Needs the prediction service running (python -m uvicorn api:app --port 8000).
Everything shown comes from the service: /status, /history, /alerts.
The sidebar can also start replay.py, so a demo needs only two terminals
(service + dashboard).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="CAN bus attack detector", page_icon="🚗", layout="wide")

LOG = Path("reports/replay_last.log")
ROWS = ["ground truth", "dos", "fuzzy", "gear", "rpm"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Service")
    url = st.text_input("Service URL", "http://127.0.0.1:8000").rstrip("/")
    refresh = st.slider("Refresh every (s)", 0.5, 5.0, 1.0, 0.5)
    window = st.slider("History window (s)", 20, 300, 60, 10)

    st.header("Replay")
    attack = st.selectbox("Recording", ["gear", "rpm", "dos", "fuzzy"])
    source = st.radio("Traffic", ["attack", "normal"], horizontal=True,
                      help="'normal' replays attack-free traffic: no alerts expected")
    detector = st.radio("Detector set", ["full", "agnostic"], horizontal=True,
                        help="full = all features; agnostic = timing/frequency/identity only")
    speed = st.slider("Speed (1 = real time)", 0.5, 3.0, 1.0, 0.5)
    seconds = st.slider("Seconds of recording", 10, 300, 60, 10)
    c1, c2 = st.columns(2)
    start = c1.button("▶ Start", width="stretch")
    stop = c2.button("■ Stop", width="stretch")
    reset = st.button("Reset service", width="stretch")


def api(path: str, method: str = "get", **kw):
    r = requests.request(method, url + path, timeout=3, **kw)
    r.raise_for_status()
    return r.json()


def replay_running() -> bool:
    p = st.session_state.get("proc")
    return p is not None and p.poll() is None


if start and not replay_running():
    LOG.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-u", "replay.py", "--attack", attack, "--source", source,
           "--speed", str(speed), "--max-seconds", str(seconds), "--detector", detector, "--url", url]
    st.session_state.proc = subprocess.Popen(cmd, stdout=open(LOG, "w"), stderr=subprocess.STDOUT)
if stop and replay_running():
    st.session_state.proc.terminate()
if reset:
    try:
        api("/reset", "post", params={"detector": detector})
    except Exception as e:
        st.sidebar.error(f"reset failed: {e}")

# ---------------------------------------------------------------- main
st.title("🚗 CAN bus attack detector")


def banner(text: str, sub: str, color: str):
    st.markdown(
        f"<div style='background:{color};color:white;padding:18px 24px;border-radius:10px;'>"
        f"<div style='font-size:2rem;font-weight:700'>{text}</div>"
        f"<div style='opacity:.9'>{sub}</div></div>", unsafe_allow_html=True)


def live():
    try:
        status = api("/status")
        hist = api("/history", params={"bins": window})
        alerts = api("/alerts", params={"limit": 200})
    except Exception:
        st.error(f"Cannot reach the service at {url}. Start it in another terminal:  "
                 "`python -m uvicorn api:app --port 8000`")
        return

    if status["messages"] == 0:
        banner("Waiting for traffic", "Start a replay from the sidebar.", "#6c757d")
    elif status["under_attack"]:
        banner("⚠ UNDER ATTACK", "Detectors alerting: " + ", ".join(a.upper() for a in status["active"]),
               "#d9534f")
    else:
        banner("Normal traffic", "No detector is alerting.", "#2e8b57")
    st.write("")

    m = st.columns(5)
    m[0].metric("Messages processed", f"{status['messages']:,}")
    m[1].metric("Alerts raised", status["alerts_total"])
    m[2].metric("Recording time", f"{status['last_ts']:.1f} s" if status["last_ts"] is not None else "-")
    speed_now = status["service_msgs_per_s"]
    m[3].metric("Service speed", f"{speed_now:,.0f} msgs/s" if speed_now else "-")
    m[4].metric("Detector set", status["detector"])
    state = "running" if replay_running() else ("finished" if st.session_state.get("proc") else "idle")
    st.caption(f"Replay: {state}")

    if hist:
        df = pd.DataFrame([{"t": b["t"], "all messages": b["msgs"],
                            "injected (ground truth)": b["injected"],
                            "flagged by a detector": sum(b["flagged"].values())} for b in hist])
        long = df.melt("t", var_name="series", value_name="messages per second")
        chart = (alt.Chart(long).mark_line(point=False, strokeWidth=2).encode(
            x=alt.X("t:Q", title="recording time (s)", scale=alt.Scale(zero=False)),
            y=alt.Y("messages per second:Q"),
            color=alt.Color("series:N", scale=alt.Scale(
                domain=["all messages", "injected (ground truth)", "flagged by a detector"],
                range=["#4c78a8", "#343a40", "#d9534f"]), legend=alt.Legend(orient="top", title=None)))
            .properties(height=230))
        st.altair_chart(chart, width="stretch")

        rows = []
        for b in hist:
            rows.append({"t": b["t"], "row": "ground truth",
                         "state": "injected" if b["injected"] > 0 else "inactive"})
            for a, on in b["alert"].items():
                rows.append({"t": b["t"], "row": a, "state": "alert" if on else "inactive"})
        tl = pd.DataFrame(rows)
        order = [r for r in ROWS if r in set(tl.row)]
        timeline = (alt.Chart(tl).mark_rect().encode(
            x=alt.X("t:O", title="recording time (s)", axis=alt.Axis(labelOverlap=True)),
            y=alt.Y("row:N", sort=order, title=None),
            color=alt.Color("state:N", scale=alt.Scale(
                domain=["inactive", "injected", "alert"], range=["#eef1f4", "#343a40", "#d9534f"]),
                legend=alt.Legend(orient="top", title=None)))
            .properties(height=160))
        st.caption("Timeline: dark = injected messages present (ground truth), red = detector alerting")
        st.altair_chart(timeline, width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Alert log")
        if alerts:
            log = pd.DataFrame(alerts)[::-1].head(20)
            log["duration (ms)"] = ((log.end_ts - log.start_ts) * 1000).round(0)
            log = log.rename(columns={"id": "#", "detector": "detector", "start_ts": "start (s)"})
            st.dataframe(log[["#", "detector", "start (s)", "duration (ms)"]].round(3),
                         hide_index=True, width="stretch")
        else:
            st.caption("No alerts yet.")
    with right:
        st.subheader("Detectors")
        det = pd.DataFrame(status["per_detector"]).T
        det["active"] = det["active"].map({True: "ALERT", False: "-"})
        st.dataframe(det[["active", "flagged", "alerts", "k", "t_ms"]]
                     .rename(columns={"flagged": "flagged msgs", "k": "K", "t_ms": "T (ms)"}),
                     width="stretch")
        st.caption("An alert = K flagged messages within T ms. Detectors are attack-specific; "
                   "'under attack' means any of them is alerting.")


if hasattr(st, "fragment"):
    st.fragment(run_every=refresh)(live)()
else:                                   # streamlit < 1.37: refresh the whole page instead
    live()
    time.sleep(refresh)
    st.rerun()

with st.expander("Replay output"):
    if LOG.exists():
        st.code("\n".join(LOG.read_text(errors="ignore").splitlines()[-30:]) or "(empty)")
    else:
        st.caption("Nothing yet.")

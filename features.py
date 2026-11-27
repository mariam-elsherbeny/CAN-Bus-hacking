"""Streaming (one message at a time) version of the Stage 2 features.

Same 34 features as 02_feature_engineering.py, but computed incrementally with
per-ID state, so a live service can score each CAN message as it arrives.

    ext = StreamingFeatureExtractor.from_files("data/features")
    x = ext.update(ts, can_id, dlc, [b0, ..., b7])      # float32 vector, len = 34

Rules:
  - messages must be fed in timestamp order, from the START of a recording
    (call reset() between recordings); the rolling windows build up from there.
  - features equal the batch ones up to float32 rounding (tested in
    04_streaming_equivalence.py).
"""
from __future__ import annotations

import json
import math
from collections import Counter, deque
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

N_WIN, K_HIST = 50, 10            # same constants as 02_feature_engineering.py
W_SHORT, W_LONG = 0.1, 1.0
NAN, INF = float("nan"), float("inf")
POP = [bin(i).count("1") for i in range(256)]

FEATURE_NAMES = (
    ["dt_global", f"dt_global_mean_{N_WIN}", f"dt_global_std_{N_WIN}", "rate_100ms", "rate_1s",
     "dt_id", "dt_id_hist_mean", "dt_id_hist_std", "dt_id_vs_hist",
     "id_cnt_100ms", "id_cnt_1s", f"id_share_last_{N_WIN}", f"unique_ids_last_{N_WIN}",
     "id_first_seen",
     "bit_flips", "bytes_changed", "abs_diff_sum", "abs_diff_max"]
    + [f"b{i}_absdiff" for i in range(8)]
    + ["byte_mean", "byte_std", "zero_bytes", "hist_dev_sum", "hist_dev_max",
       "is_known_id", "dlc_mismatch", "dt_id_vs_base"]
)


def _div(a: float, b: float) -> float:
    """a / b with numpy semantics (x/0 -> inf, 0/0 -> nan, nan stays nan)."""
    if a != a or b != b:
        return NAN
    if b == 0.0:
        return NAN if a == 0.0 else (INF if a > 0 else -INF)
    return a / b


class _IdState:
    __slots__ = ("n", "last_ts", "ts_s", "ts_l", "dts", "prev", "hist", "hist_sum")

    def __init__(self):
        self.n = 0
        self.last_ts = 0.0
        self.ts_s: deque = deque()               # timestamps in the last 100 ms
        self.ts_l: deque = deque()               # timestamps in the last 1 s
        self.dts: deque = deque(maxlen=K_HIST)   # previous gaps of this ID
        self.prev = None                         # previous payload
        self.hist: deque = deque()               # last K_HIST payloads
        self.hist_sum = [0] * 8


class StreamingFeatureExtractor:
    def __init__(self, baseline: pd.DataFrame, feature_cols: list[str] | None = None):
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(FEATURE_NAMES)
        unknown = set(self.feature_cols) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"unknown feature names: {sorted(unknown)}")
        self._order = [FEATURE_NAMES.index(c) for c in self.feature_cols]
        self._identity = self._order == list(range(len(FEATURE_NAMES)))
        self.base_period = {int(k): float(v) for k, v in baseline["base_period"].items()}
        self.base_dlc = {int(k): int(v) for k, v in baseline["base_dlc"].items()}
        self.reset()

    @classmethod
    def from_files(cls, feat_dir="data/features") -> "StreamingFeatureExtractor":
        feat_dir = Path(feat_dir)
        base = pd.read_parquet(feat_dir / "baseline_id_stats.parquet")
        cols = json.load(open(feat_dir / "feature_cols.json"))
        return cls(base, cols)

    def reset(self) -> None:
        """Forget all history (call at the start of every recording)."""
        self.n = 0
        self.last_ts = 0.0
        self.g_dt: deque = deque(maxlen=N_WIN)
        self.g_s: deque = deque()
        self.g_l: deque = deque()
        self.win: deque = deque()
        self.win_cnt: Counter = Counter()
        self.ids: dict[int, _IdState] = {}

    # ------------------------------------------------------------------
    def update(self, ts: float, can_id: int, dlc: int, data) -> np.ndarray:
        b = list(data[:8])
        if len(b) < 8:
            b += [0] * (8 - len(b))
        pos = self.n

        # ---- global timing ------------------------------------------------
        dt_g = ts - self.last_ts if pos else NAN
        self.last_ts = ts
        self.n = pos + 1
        dq = self.g_dt
        dq.append(dt_g)
        if pos >= N_WIN:                          # window needs 50 valid gaps
            s = sum(dq)
            s2 = sum(map(mul, dq, dq))
            g_mean = s / N_WIN
            var = (s2 - s * s / N_WIN) / (N_WIN - 1)
            g_std = math.sqrt(var) if var > 0 else 0.0
        else:
            g_mean = g_std = NAN
        for q, w in ((self.g_s, W_SHORT), (self.g_l, W_LONG)):
            q.append(ts)
            lim = ts - w
            while q[0] < lim:
                q.popleft()
        rate_s, rate_l = len(self.g_s), len(self.g_l)

        # ---- last 50 messages: ID share and unique IDs --------------------
        w, c = self.win, self.win_cnt
        if len(w) == N_WIN:
            ev = w.popleft()
            c[ev] -= 1
            if not c[ev]:
                del c[ev]
        w.append(can_id)
        c[can_id] += 1
        share = c[can_id] / min(pos + 1, N_WIN)
        uniq = len(c)

        # ---- per-ID state ---------------------------------------------------
        st = self.ids.get(can_id)
        if st is None:
            st = self.ids[can_id] = _IdState()
        first = st.n == 0
        dt_id = NAN if first else ts - st.last_ts

        for q, wn in ((st.ts_s, W_SHORT), (st.ts_l, W_LONG)):
            q.append(ts)
            lim = ts - wn
            while q[0] < lim:
                q.popleft()
        cnt_s, cnt_l = len(st.ts_s), len(st.ts_l)

        if st.dts:                                 # previous gaps, current excluded
            n = len(st.dts)
            s = sum(st.dts)
            h_mean = s / n
            var = sum(map(mul, st.dts, st.dts)) / n - h_mean * h_mean
            h_std = math.sqrt(var) if var > 0 else 0.0
        else:
            h_mean = h_std = NAN
        vs_hist = _div(dt_id, h_mean)
        if not first:
            st.dts.append(dt_id)

        # ---- payload differences vs previous same-ID message ----------------
        if first:
            bits = changed = dsum = dmax = NAN
            adiff = [NAN] * 8
        else:
            bits = changed = dsum = dmax = 0
            adiff = []
            for a, p in zip(b, st.prev):
                x = a ^ p
                if x:
                    changed += 1
                    bits += POP[x]
                d = a - p if a >= p else p - a
                adiff.append(d)
                dsum += d
                if d > dmax:
                    dmax = d

        # ---- signal level -----------------------------------------------------
        mean_b = sum(b) / 8.0
        std_b = math.sqrt(sum((x - mean_b) ** 2 for x in b) / 8.0)
        zeros = b.count(0)
        nh = len(st.hist)
        if nh:
            devs = [abs(x - s_ / nh) for x, s_ in zip(b, st.hist_sum)]
            dev_sum, dev_max = sum(devs), max(devs)
        else:
            dev_sum = dev_max = NAN
        st.hist.append(b)
        st.hist_sum = [u + v for u, v in zip(st.hist_sum, b)]
        if len(st.hist) > K_HIST:
            old = st.hist.popleft()
            st.hist_sum = [u - v for u, v in zip(st.hist_sum, old)]
        st.prev = b
        st.last_ts = ts
        st.n += 1

        # ---- baseline-aware -----------------------------------------------------
        known = can_id in self.base_dlc
        is_known = 1.0 if known else 0.0
        dlc_mis = float(dlc != self.base_dlc[can_id]) if known else 1.0
        vs_base = _div(dt_id, self.base_period.get(can_id, NAN))

        out = [dt_g, g_mean, g_std, rate_s, rate_l,
               dt_id, h_mean, h_std, vs_hist,
               cnt_s, cnt_l, share, uniq, 1.0 if first else 0.0,
               bits, changed, dsum, dmax, *adiff,
               mean_b, std_b, zeros, dev_sum, dev_max,
               is_known, dlc_mis, vs_base]
        arr = np.array(out, dtype=np.float32)
        return arr if self._identity else arr[self._order]

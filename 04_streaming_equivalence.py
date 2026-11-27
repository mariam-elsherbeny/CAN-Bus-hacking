# %% [markdown]
# # Stage 4a - Does the streaming extractor reproduce the batch features?
#
# Feeds the first N_MSGS messages of one attack recording, one at a time, through
# features.StreamingFeatureExtractor and compares the result with the batch features
# from 02_feature_engineering.py (same rows). Also reports throughput and, if a
# trained model exists, whether the model's decisions change.
#
# Tolerance: NaN pattern must match exactly; other values must agree within
# rtol 1e-3 (float32 rounding and different summation order).

# %%
import time

from common import *
from features import StreamingFeatureExtractor

ATTACK = "gear"          # dos / fuzzy / gear / rpm
N_MSGS = 200_000
RTOL, ATOL = 1e-3, 1e-7

raw = pd.read_parquet(PROC / f"{ATTACK}_attack.parquet").iloc[:N_MSGS]
batch = pd.read_parquet(FEAT / f"{ATTACK}_features.parquet").iloc[:N_MSGS]
assert len(raw) == len(batch), "raw and feature files have different lengths"
assert np.allclose(raw.timestamp.to_numpy(), batch.timestamp.to_numpy()), "row order differs"

ext = StreamingFeatureExtractor.from_files(FEAT)
cols = ext.feature_cols

ts, ids, dlcs = raw.timestamp.tolist(), raw.can_id.tolist(), raw.dlc.tolist()
payload = raw[BYTE_COLS].to_numpy().tolist()

# %% [markdown]
# ## Run the stream

# %%
stream = np.empty((len(raw), len(cols)), dtype=np.float32)
t0 = time.perf_counter()
for i in range(len(raw)):
    stream[i] = ext.update(ts[i], ids[i], dlcs[i], payload[i])
elapsed = time.perf_counter() - t0
print(f"{len(raw):,} messages in {elapsed:.1f} s -> {len(raw) / elapsed:,.0f} msgs/s "
      f"({elapsed / len(raw) * 1e6:.1f} us per message)")
print("the recorded bus runs at about 2,000 msgs/s, so real time needs >2,000 msgs/s")

# %% [markdown]
# ## Compare with batch features

# %%
rows = []
for j, c in enumerate(cols):
    a, b = stream[:, j], batch[c].to_numpy(np.float32)
    nan_diff = int((np.isnan(a) != np.isnan(b)).sum())
    ok = np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    both = ~np.isnan(a) & ~np.isnan(b) & np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a[both] - b[both])
    big = np.abs(b[both]) > 1e-6              # relative error is meaningless for ~0 values
    rel = diff[big] / np.abs(b[both][big])
    rows.append({"feature": c, "nan_mismatch": nan_diff, "value_mismatch": int((~ok).sum()),
                 "max_abs_err": float(diff.max()) if both.any() else 0.0,
                 "max_rel_err": float(rel.max()) if big.any() else 0.0})
rep = pd.DataFrame(rows)
bad = rep[(rep.nan_mismatch > 0) | (rep.value_mismatch > 0)]
if bad.empty:
    print(f"\nALL {len(cols)} features match the batch features on {len(raw):,} messages "
          f"(largest relative error {rep.max_rel_err.max():.1e} on values above 1e-6, "
          f"largest absolute error {rep.max_abs_err.max():.1e})")
    print("note: for tiny spreads the batch code (global cumulative sums) carries rounding noise "
          "of about 1e-9 that the streaming code does not")
else:
    print("\nMISMATCHES:")
    print(bad.to_string(index=False))
    first_bad = bad.iloc[0].feature
    j = cols.index(first_bad)
    a, b = stream[:, j], batch[first_bad].to_numpy(np.float32)
    k = np.flatnonzero(~np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True))[:5]
    print(f"\nfirst differing rows for {first_bad}:")
    print(pd.DataFrame({"row": k, "stream": a[k], "batch": b[k]}).to_string(index=False))

# %% [markdown]
# ## Does the model care? 

# %%
import lightgbm as lgb

model_path = Path("models") / f"lgbm_{ATTACK}.txt"
if model_path.exists():
    booster = lgb.Booster(model_file=str(model_path))
    p_batch = booster.predict(batch[cols])
    p_stream = booster.predict(pd.DataFrame(stream, columns=cols))
    m = pd.read_csv(Path("reports") / "metrics.csv")
    thr = m[(m.attack.str.lower() == ATTACK) & (m.test_set == "attack recording")].threshold.iloc[0]
    same = ((p_batch >= thr) == (p_stream >= thr)).mean()
    print(f"\nmax |probability difference| batch vs stream: {np.abs(p_batch - p_stream).max():.2e}")
    print(f"identical alert decisions at threshold {thr:.3f}: {same:.4%}")
else:
    print(f"\n{model_path} not found, skipping model comparison")

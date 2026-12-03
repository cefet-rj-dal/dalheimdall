# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Generate labelled training sequences (half with a change point, half stationary).
def make_sequences(n):
    change = rng.integers(5, 25, n)
    change[: n // 2] = 25
    steps = np.arange(1, 25)
    x = np.vstack([rng.normal(np.where(steps < c, 0, 3), 1) for c in change])
    return {"x": x, "labels": np.vstack([(steps >= c).astype(float) for c in change])}


train = make_sequences(96)

# Fit and calibrate a 3-member BCE ensemble.
ensemble = ph.cpd_ensemble_fit(
    train["x"], train["labels"],
    model="bce", n_models=3, epochs=10, learning_rate=0.01, seed=1,
)
ensemble = ph.cpd_calibrate(ensemble, train["x"], train["labels"])

# Monitor a stream whose mean shifts from 0 to 3 at observation 16.
stream = pd.DataFrame({"value": np.concatenate([rng.standard_normal(15), rng.normal(3, 1, 15)])})
detector = ph.DfrWwAggr(ensemble, window_size=2).fit(stream)
out = detector.drifter_output
drifts = np.flatnonzero(out["drift"] == 1)
print(drifts)

# Plot the aggregated WWAggr score across the stream.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["score"], marker="o")
plt.xlabel("Observation")
plt.ylabel("WWAggr score")
plt.title("DfrWwAggr detections")
plt.axhline(0.5, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

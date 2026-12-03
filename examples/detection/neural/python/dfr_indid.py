# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Build labelled training sequences (half with a change point, half stationary).
def make_sequences(n):
    change = rng.integers(2, 33, n)
    change[: n // 2] = 33
    steps = np.arange(1, 33)
    x = np.vstack([rng.normal(np.where(steps < c, 1, 6), 1) for c in change])
    labels = np.vstack([(steps >= c).astype(float) for c in change])
    return {"x": x, "labels": labels}


train = make_sequences(160)

# Train the InDiD model and monitor a new stream with a shift at observation 21.
indid_model = ph.indid(train["x"], train["labels"], T=8, learning_rate=0.02, epochs=25, seed=1)
stream = pd.DataFrame({"value": np.concatenate([rng.normal(1, 1, 20), rng.normal(6, 1, 12)])})
detector = ph.DfrIndid(indid_model, threshold=0.5).fit(stream)

# Inspect probabilities and first drift alarm.
out = detector.drifter_output
drifts = np.flatnonzero(out["probability"] > 0.5)
print(drifts)

# Plot the InDiD change probability curve.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["probability"], marker="o")
plt.ylim(0, 1)
plt.xlabel("Observation")
plt.ylabel("Change probability")
plt.title("DfrIndid output")
plt.axhline(0.5, color="blue", linestyle="--")
if len(drifts) > 0:
    plt.axvline(drifts[0], color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

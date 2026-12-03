# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Build a 20-dimensional baseline and a stream where half the coordinates flip sign after row 20.
baseline = rng.normal(2, 1, (100, 20))
normal_part = rng.normal(2, 1, (20, 20))
flipped_part = rng.normal(2, 1, (20, 20)) @ np.diag(np.repeat([1, -1], 10))
stream = pd.DataFrame(np.vstack([normal_part, flipped_part]), columns=[f"V{i}" for i in range(1, 21)])

# Instantiate the cosine similarity drift detector and run it on the stream.
detector = ph.DfrCosine(reference=baseline, window_size=10, threshold=0.5)
model = detector.fit(stream)

# Inspect the evaluated windows and locate the drift alarms.
out = model.drifter_output
print(out[out["window_score"].notna()])
drifts = np.flatnonzero(out["window_score"].notna() & (out["window_score"] < 0.5))
print(drifts)

# Plot the per-observation cosine similarity and mark the detected drifts.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["score"])
plt.xlabel("Observation")
plt.ylabel("Cosine similarity")
plt.title("DfrCosine similarity score")
plt.axhline(0.5, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

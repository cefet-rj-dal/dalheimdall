# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Generate six features in two correlated groups; the first group shifts twice.
n = 400


def make_block(n, shift):
    a = rng.normal(shift, 1, n)
    b = rng.standard_normal(n)
    return pd.DataFrame({
        "a1": a + rng.normal(0, 0.3, n),
        "a2": a + rng.normal(0, 0.3, n),
        "a3": a + rng.normal(0, 0.3, n),
        "b1": b + rng.normal(0, 0.3, n),
        "b2": b + rng.normal(0, 0.3, n),
        "b3": b + rng.normal(0, 0.3, n),
    })


stream = pd.concat([make_block(n, 0), make_block(n, 3), make_block(n, 3), make_block(n, 6)], ignore_index=True)

# Monitor only a1 and b1; DDE predicts drift on the unmonitored features.
detector = ph.DfrDde(
    monitored=["a1", "b1"],
    test="ks",
    threshold=1e-3,
    window_size=200,
    monitoring_step=50,
)
model = detector.fit(stream)

# Inspect the DDE curve, per-feature drift scores, and detected events.
print(model.curve)
print(model.feature_drift)
print(model.detections)

# Plot monitored feature a1 with the confirmed drift detections.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(stream)), stream["a1"])
plt.xlabel("Observation")
plt.ylabel("a1")
plt.title("DfrDde detections on group A")
for d in model.detections:
    plt.axvline(d["observation"], color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

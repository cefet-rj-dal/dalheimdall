# Load dalheimdall and the example data stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed to keep the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the univariate stream monitored in this walkthrough.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]

# Plot the monitored numeric signal before detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the KL-divergence-based detector.
model = ph.DfrKldist(window_size=100, threshold=0.10)

# Update the detector sequentially and store drift alarms.
sim = ph.StreamDetection(model).fit(serie[["serie"]])
detection = sim.events

# Print the points where KLDIST detected drift.
print(detection[detection["type"] == "drift"])

# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

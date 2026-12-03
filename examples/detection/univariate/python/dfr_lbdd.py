# Load dalheimdall and the synthetic univariate stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)

# Load the numeric stream monitored by the detector.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]

# Plot the series before starting drift detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the Levene-based detector.
model = ph.DfrLbdd(target_feat="serie", window_size=100)

# Update the detector over the stream and record each drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events

# Print the positions where LBDD detected drift.
print(detection[detection["type"] == "drift"])

# Overlay those drift points on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

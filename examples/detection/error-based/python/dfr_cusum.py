# Load dalheimdall and the synthetic benchmark stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)

# Load the stream and derive a simple binary error-like signal.
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_virtual_drift"].copy()
data["prediction"] = st_drift_examples["uv_virtual_drift"]["serie"] > 4

# Plot the binary monitored stream used by CUSUM.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["prediction"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the CUSUM detector.
model = ph.DfrCusum()

# Update the detector sequentially over the binary stream.
sim = ph.StreamDetection(model).fit(data["prediction"])
detection = sim.events

# Print the drift alarms produced by the detector.
print(detection[detection["type"] == "drift"])

# Map the drift alarms back onto the original numeric series.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

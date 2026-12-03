# Load dalheimdall and the built-in synthetic stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed so the results are reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the stream and derive the binary monitored signal.
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_virtual_drift"].copy()
data["prediction"] = st_drift_examples["uv_virtual_drift"]["serie"] > 4

# Visualize the binary stream that EDDM will monitor.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["prediction"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the EDDM detector.
model = ph.DfrEddm()

# Process the stream sequentially and store each detected alarm.
sim = ph.StreamDetection(model).fit(data["prediction"])
detection = sim.events

# Print the drift alarms returned by EDDM.
print(detection[detection["type"] == "drift"])

# Show those alarms on top of the original numeric series.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

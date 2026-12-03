# Load dalheimdall and the synthetic stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed to keep the walkthrough reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the univariate series monitored in this example.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]

# Plot the monitored signal before running the detector.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the mean-comparison detector.
model = ph.DfrMcdd(target_feat="serie", window_size=100)

# Update the detector sequentially and collect the alarm positions.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events

# Print the detected drift points.
print(detection[detection["type"] == "drift"])

# Overlay the detected drifts on the original series.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

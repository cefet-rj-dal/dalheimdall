# Load dalheimdall so the detector and built-in datasets are available.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed to keep the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the synthetic univariate stream used in the walkthrough.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]

# Plot the monitored variable before starting the sequential updates.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the Page-Hinkley detector, watching for both increases and decreases of the mean.
model = ph.dfr_page_hinkley(target_feat="serie", min_instances=10, delta=2.0, threshold=15, direction="both")

# Run the sequential detection loop and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events

# Print the drift positions detected by Page-Hinkley.
print(detection[detection["type"] == "drift"])

# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

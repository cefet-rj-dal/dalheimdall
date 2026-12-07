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

# Instantiate onlineBcp with the posterior threshold used to signal a change point
# and a normal-inverse-gamma prior (alpha, beta) suited to the scale of the stream.
model = ph.dfr_onlinebcp(target_feat="serie", theta=0.99, threshold=0.3, alpha=10.0, beta=10.0)

# Run the sequential detection loop and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events

# Print the drift positions detected by onlineBcp.
print(detection[detection["type"] == "drift"])

# Overlay the detected drifts on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

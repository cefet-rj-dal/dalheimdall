# Load dalheimdall and the synthetic stream example.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)

# Load the univariate numeric stream monitored in this example.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]

# Plot the monitored signal before detection.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Combine a detector of mean shifts with a detector of spread changes.
model = ph.DfrMultiCriteria(
    drifter_list={
        "ph": ph.DfrPageHinkley(target_feat="serie"),
        "lbdd": ph.DfrLbdd(target_feat="serie", window_size=100, alpha=0.001),
    },
    combination="or",
)

# Update the combined detector sequentially and record every drift alarm.
sim = ph.StreamDetection(model).fit(serie[["serie"]])
detection = sim.events

# Print the detected drift points.
print(detection[detection["type"] == "drift"])

# Fit the combined detector on the whole stream to inspect the decision of each detector.
model = model.fit(serie[["serie"]])
print(model.drifter_output.head())
print(model.drifter_output.sum())

# Overlay the combined alarms on the original numeric stream.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

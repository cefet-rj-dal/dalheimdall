# Load dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]

# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()

# Plot the features monitored by MMQT.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the MMQT detector.
# Train on the first 9 batches of 25 rows and test each following batch.
model = ph.dfr_mmqt(nu=25, n_train_batches=9, bins=4, n_repeats=2, n_sim=500, seed=1)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events

# Print the positions where MMQT detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

# Load the stream with a variance shift.
data = st_drift_examples["mv_vdp_real_drift"].copy()

# Plot the features monitored by MMQT.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the MMQT detector.
# Train on the first 9 batches of 25 rows and test each following batch.
model = ph.dfr_mmqt(nu=25, n_train_batches=9, bins=4, n_repeats=2, n_sim=500, seed=1)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events

# Print the positions where MMQT detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

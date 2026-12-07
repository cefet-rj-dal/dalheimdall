# Load dalheimdall and the built-in synthetic data streams.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Load the synthetic streams and choose the monitored features.
st_drift_examples = ph.datasets.st_drift_examples()
features = ["serie1", "serie2"]

# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()

# Plot the features monitored by QTS.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# QTS maps observations onto the unit square [0, 1]^2, so rescale the features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored = data[features].copy()
monitored[features] = dal.MinMax().fit(monitored).transform(monitored)

# Instantiate the QTS detector.
# Use the first 200 rows as reference and windows of 50 rows.
model = ph.dfr_qts(window_size=50, reference_size=200, height=3, recent=0.2)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(monitored)
detection = sim.events

# Print the positions where QTS detected drift.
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

# Plot the features monitored by QTS.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# QTS maps observations onto the unit square [0, 1]^2, so rescale the features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored = data[features].copy()
monitored[features] = dal.MinMax().fit(monitored).transform(monitored)

# Instantiate the QTS detector.
# Use the first 200 rows as reference and windows of 50 rows.
model = ph.dfr_qts(window_size=50, reference_size=200, height=3, recent=0.2)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(monitored)
detection = sim.events

# Print the positions where QTS detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

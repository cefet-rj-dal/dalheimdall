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

# Simulate standardized training sequences of 32 observations with two features.
# A share p_change of them contains a change at a random position: a mean shift of
# 3 to 6 standard deviations or a 2- to 3-fold larger spread. Labels mark the
# observations after the change.
def make_sequences(n, seq_len=32, p_change=0.2):
    x = rng.standard_normal((n, seq_len, 2))
    labels = np.zeros((n, seq_len))
    for i in np.flatnonzero(rng.uniform(size=n) < p_change):
        change = rng.integers(1, seq_len)
        if rng.uniform() < 0.5:
            x[i, change:] += rng.choice([-1, 1]) * rng.uniform(3, 6)
        else:
            x[i, change:] *= rng.uniform(2, 3)
        labels[i, change:] = 1
    return x, labels


train_x, train_labels = make_sequences(400)

# Train an ensemble of 3 change-point models and calibrate their scores.
ensemble = ph.cpd_ensemble_fit(train_x, train_labels, model="bce", n_models=3, epochs=10, learning_rate=0.01, seed=seed)
ensemble = ph.cpd_calibrate(ensemble, train_x, train_labels)

# Load the stream with a mean shift.
data = st_drift_examples["mv_vct_real_drift"].copy()

# Plot the features monitored by WWAggr.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the WWAggr detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# the scores are compared over windows of 2 rows, and the members restart every 32 rows.
model = ph.dfr_wwaggr(ensemble, window_size=2, threshold=0.5, horizon=32, reference_size=30)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events

# Print the positions where WWAggr detected drift.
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

# Plot the features monitored by WWAggr.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the WWAggr detector.
# The first 30 rows after each reset form the reference used to standardize the stream,
# the scores are compared over windows of 2 rows, and the members restart every 32 rows.
model = ph.dfr_wwaggr(ensemble, window_size=2, threshold=0.5, horizon=32, reference_size=30)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events

# Print the positions where WWAggr detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

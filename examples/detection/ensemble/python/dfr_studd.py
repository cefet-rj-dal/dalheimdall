# Load pydaltoolbox, dalheimdall and the built-in synthetic data streams.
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

# Load the stream with a mean shift and turn the boolean target into class labels.
data = st_drift_examples["mv_vct_real_drift"].copy()
data["target"] = np.where(data["target"], "yes", "no")

# Plot the features monitored by STUDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the STUDD detector.
# Train an SVM teacher and a k-NN student on the first 150 rows, and monitor their
# disagreements with Page-Hinkley.
model = ph.dfr_studd(
    dal.ClaSvm("target", ["no", "yes"]),
    student=dal.ClaKnn("target", ["no", "yes"], k=5),
    detector=ph.dfr_page_hinkley(min_instances=10, delta=0.001, threshold=4),
    window_size=150,
    seed=seed,
)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features + ["target"]])
detection = sim.events

# Print the positions where STUDD detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

# Load the stream with a variance shift and turn the boolean target into class labels.
data = st_drift_examples["mv_vdp_real_drift"].copy()
data["target"] = np.where(data["target"], "yes", "no")

# Plot the features monitored by STUDD.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the STUDD detector.
# Train an SVM teacher and a k-NN student on the first 150 rows, and monitor their
# disagreements with Page-Hinkley.
model = ph.dfr_studd(
    dal.ClaSvm("target", ["no", "yes"]),
    student=dal.ClaKnn("target", ["no", "yes"], k=5),
    detector=ph.dfr_page_hinkley(min_instances=10, delta=0.001, threshold=4),
    window_size=150,
    seed=seed,
)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features + ["target"]])
detection = sim.events

# Print the positions where STUDD detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

print(f"Successfull run at {datetime.now()}")

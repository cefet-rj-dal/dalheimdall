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

from matplotlib import patheffects


# Average direction of a set of observations: the mean of their unit vectors.
# Its length is close to 1 when the observations point the same way and close to 0 when they do not.
def mean_direction(x):
    x = np.asarray(x, dtype=float)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).mean(axis=0)


# Plot a stream on the feature plane: observations before (black) and after (red) the drift,
# with arrows from the origin for the reference direction (first 200 rows, black) and the
# direction after the drift (red). Arrow length = 20 x length of the average direction.
def plot_directions(x):
    plt.figure(figsize=(8, 4))
    plt.scatter(x["serie1"][:250], x["serie2"][:250], s=10, facecolors="none", edgecolors="black")
    plt.scatter(x["serie1"][250:], x["serie2"][250:], s=10, facecolors="none", edgecolors="red")
    for rows, color in ((slice(0, 200), "black"), (slice(250, None), "red")):
        direction = 20 * mean_direction(x[rows])
        arrow = plt.annotate("", xy=direction, xytext=(0, 0), arrowprops=dict(color=color, width=1.5, headwidth=8))
        arrow.arrow_patch.set_path_effects([patheffects.withStroke(linewidth=4, foreground="white")])
    plt.scatter([0], [0], marker="+", color="black")
    plt.gca().set_aspect("equal", adjustable="datalim")
    plt.xlabel("serie1")
    plt.ylabel("serie2")
    plt.show()

# Plot the original mean-shift stream with its directions.
# The reference arrow is very short: the observations point in every direction.
original = st_drift_examples["mv_vct_real_drift"][features]
print("Reference average direction:", mean_direction(original[:200]).round(2))
plot_directions(original)

# Cosine scores of the original stream: they stay near zero, before and after the drift.
scores = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9).fit(original).drifter_output["score"]
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(scores)), scores, s=10, facecolors="none", edgecolors="black")
plt.axhline(0.9, color="black", linestyle=":")
plt.ylim(-1.05, 1.05)
plt.ylabel("Cosine score")
plt.show()

# Plot the shifted mean-shift stream with its directions.
# The reference arrow now points along serie1, and the arrow after the drift points elsewhere.
shifted = original.copy()
shifted["serie1"] = shifted["serie1"] + 5
print("Reference average direction:", mean_direction(shifted[:200]).round(2))
plot_directions(shifted)

# Cosine scores of the shifted stream: close to 1 before the drift and lower after it.
scores = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9).fit(shifted).drifter_output["score"]
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(scores)), scores, s=10, facecolors="none", edgecolors="black")
plt.axhline(0.9, color="black", linestyle=":")
plt.ylim(-1.05, 1.05)
plt.ylabel("Cosine score")
plt.show()

# Load the stream with a mean shift and add 5 to serie1 (see the section above).
data = st_drift_examples["mv_vct_real_drift"].copy()
data["serie1"] = data["serie1"] + 5

# Plot the features monitored by Cosine.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the Cosine detector.
# Use the first 200 rows as reference and average the scores over windows of 50 rows.
model = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events

# Print the positions where Cosine detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

# Load the stream with a variance shift and add 5 to serie1 (see the section above).
data = st_drift_examples["mv_vdp_real_drift"].copy()
data["serie1"] = data["serie1"] + 5

# Plot the features monitored by Cosine.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    plt.show()

# Instantiate the Cosine detector.
# Use the first 200 rows as reference and average the scores over windows of 50 rows.
model = ph.dfr_cosine(n_reference=200, window_size=50, threshold=0.9)

# Process the stream sequentially and store the drift alarms.
sim = ph.StreamDetection(model).fit(data[features])
detection = sim.events

# Print the positions where Cosine detected drift.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over each monitored feature.
for feature in features:
    plt.figure(figsize=(8, 4))
    plt.scatter(np.arange(len(data)), data[feature], s=10, facecolors="none", edgecolors="black")
    plt.ylabel(feature)
    for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
        plt.axvline(drift_index, color="red", linestyle="--")
    plt.show()

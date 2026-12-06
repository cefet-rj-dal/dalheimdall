# Load dalheimdall and the synthetic benchmark stream.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)

# Load the error stream: 1 = wrong prediction, 0 = correct prediction.
# The error rate rises from about 10% to 50% at row 250 (real drift).
st_drift_examples = ph.datasets.st_drift_examples()
data = st_drift_examples["uv_error_real_drift"].copy()

# Plot the binary monitored stream used by CUSUM.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["error"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the CUSUM detector. A lower threshold (lambda_=10) reacts sooner
# to the persistent increase in errors.
model = ph.dfr_cusum(lambda_=10)

# Update the detector sequentially over the binary stream.
sim = ph.StreamDetection(model).fit(data["error"])
detection = sim.events

# Print the drift alarms produced by the detector.
print(detection[detection["type"] == "drift"])

# Show the detected drifts over the rolling error rate (window of 30 rows).
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(data)), data["error"].rolling(30).mean(), color="black")
plt.ylabel("Rolling error rate")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

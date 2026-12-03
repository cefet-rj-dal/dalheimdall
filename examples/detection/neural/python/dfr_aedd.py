# Load the autoencoder backend and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
from pydaltoolboxdp import AutoencEd

# Fix the seed so the example can be reproduced consistently.
seed = 1
rng = np.random.default_rng(seed)

# The autoencoder trains with torch, so seed it too.
import torch
torch.manual_seed(seed)

# Load the multivariate synthetic stream.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["mv_vct_real_drift"].copy()

# Plot the monitored variables before running the detector.
plt.figure(figsize=(8, 4))
plt.scatter(serie["i"], serie["serie1"], s=10, facecolors="none", edgecolors="black")
plt.show()

plt.figure(figsize=(8, 4))
plt.scatter(serie["i"], serie["serie2"], s=10, facecolors="none", edgecolors="black")
plt.show()

# The autoencoder expects values in [0, 1], so rescale the monitored features.
# For simplicity the scale is learned on the whole stream; in production, learn
# it on a reference period and apply it to the incoming data.
monitored_features = ["serie1", "serie2"]
normalizer = dal.MinMax().fit(serie[monitored_features])
serie[monitored_features] = normalizer.transform(serie[monitored_features])

# Instantiate AEDD with a compact latent representation.
model = ph.DfrAedd(
    encoding_size=1,
    ae_class=AutoencEd,
    monitoring_step=10,
    window_size=256,
)

# Update AEDD row by row using only the selected monitored features.
sim = ph.StreamDetection(model).fit(serie[monitored_features])
detection = sim.events

# Print the detected drift points.
print(detection[detection["type"] == "drift"])

# Display the alarms on top of one monitored variable.
plt.figure(figsize=(8, 4))
plt.scatter(serie["i"], serie["serie2"], s=10, facecolors="none", edgecolors="black")
for drift_index in detection.loc[detection["type"] == "drift", "idx"]:
    plt.axvline(drift_index, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Univariate stream whose mean shifts from 1.0 to 1.5 at observation 1001.
x = np.concatenate([rng.normal(1, 1, 1000), rng.normal(1.5, 1, 1500)])

# Fit GreedyKS estimating a normal reference distribution from the first 300 points.
detector = ph.DfrGreedyks(cdf="norm", reference_size=300, alpha=0.01).fit(x)
drifts = np.flatnonzero(detector.drifter_output["drift"])
print(drifts)

# Plot the stream and mark the detected drifts.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(x)), x, s=1, facecolors="none", edgecolors="black")
plt.xlabel("Observation")
plt.ylabel("Value")
plt.title("DfrGreedyks detections")
plt.axvline(1000, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

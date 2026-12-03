# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Feature 'a' shifts mean by +1 after row 600; feature 'b' stays stationary.
data = pd.DataFrame({
    "a": np.concatenate([rng.standard_normal(600), rng.normal(1, 1, 600)]),
    "b": rng.standard_normal(1200),
})

# Run IKS on the two-feature stream.
detector = ph.DfrIks(window_size=100, seed=1).fit(data)
drifts = np.flatnonzero(detector.drifter_output["drift"])
print(drifts)

# Plot feature 'a' and overlay the detected drifts.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["a"], s=1, facecolors="none", edgecolors="black")
plt.xlabel("Observation")
plt.ylabel("a")
plt.title("DfrIks detections")
plt.axvline(600, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

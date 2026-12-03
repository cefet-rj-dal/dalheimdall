# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Concentrated cluster in [0, 1]^2 that spreads uniformly after row 1500.
n = 1500
before = pd.DataFrame({"x": rng.normal(0.3, 0.05, n), "y": rng.normal(0.3, 0.05, n)})
after = pd.DataFrame({"x": rng.uniform(size=n), "y": rng.uniform(size=n)})
stream = pd.concat([before, after], ignore_index=True)

# Fit QTS over the 2D stream.
model = ph.DfrQts(window_size=200, reference_size=600).fit(stream)
print(model.detections)

# Plot quadtree occupancy and overlay the detected drifts.
plt.figure(figsize=(8, 4))
plt.plot(model.drifter_output["occupancy"].to_numpy())
plt.xlabel("Observation")
plt.ylabel("Occupancy")
plt.title("DfrQts occupancy curve")
plt.axvline(n, color="blue", linestyle="--")
if len(model.detections) > 0:
    for obs in model.detections["observation"]:
        plt.axvline(obs, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

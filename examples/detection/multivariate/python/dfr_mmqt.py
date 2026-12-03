# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Batches of 64 points alternating between two modes; mode 1 shifts after batch 50.
def make_batch(center):
    return pd.DataFrame({"x": rng.normal(center, 1, 64), "y": rng.normal(center, 1, 64)})


centers = [0, 4] * 25 + [1.5, 4] * 10
stream = pd.concat([make_batch(c) for c in centers], ignore_index=True)

# Fit MMQT on the multimodal batch stream.
detector = ph.DfrMmqt(nu=64, n_train_batches=40, bins=8, n_repeats=2, n_sim=1000, seed=1)
model = detector.fit(stream)
print(model.model["n_modalities"])

# Identify batches whose statistic exceeded the threshold.
out = model.drifter_output
evaluated = np.flatnonzero(out["statistic"].notna())
drifts = np.flatnonzero(out["statistic"] > out["threshold"])
print((drifts + 1) // 64)

# Plot batch test statistics and threshold.
batch = (evaluated + 1) / 64
plt.figure(figsize=(8, 4))
plt.plot(batch, out["statistic"].iloc[evaluated], marker="o")
plt.plot(batch, out["threshold"].iloc[evaluated], color="blue", linestyle="--")
plt.xlabel("Batch index")
plt.ylabel("MMQT statistic")
plt.title("DfrMmqt batch statistics")
for idx in drifts:
    plt.axvline((idx + 1) / 64, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

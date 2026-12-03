# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Two clusters; after 700 rows the right cluster moves.
def cluster(n, x):
    return pd.DataFrame({"x1": rng.normal(x, 1, n), "x2": rng.standard_normal(n)})


stream = pd.concat([cluster(350, 0), cluster(350, 5)], ignore_index=True).iloc[rng.permutation(700)]
drifted = pd.concat([cluster(150, 0), cluster(150, 6)], ignore_index=True).iloc[rng.permutation(300)]
full_stream = pd.concat([stream, drifted], ignore_index=True)

# Instantiate and run EI-kMeans over the stream.
detector = ph.DfrEikmeans(n_train=500, window_size=100, k=10, min_points=20)
model = detector.fit(full_stream)

# Inspect evaluated windows and detected drifts (p_value < 0.05).
out = model.drifter_output
evaluated = np.flatnonzero(out["p_value"].notna())
print(out.iloc[evaluated].rename_axis("idx").reset_index())
drifts = np.flatnonzero(out["p_value"] < 0.05)
print(drifts)

# Plot chi-square statistic across evaluated windows and mark detected drifts.
plt.figure(figsize=(8, 4))
plt.plot(evaluated, out["statistic"].iloc[evaluated], marker="o")
plt.xlabel("Observation")
plt.ylabel("Chi-square statistic")
plt.title("DfrEikmeans window test statistics")
plt.axvline(700, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

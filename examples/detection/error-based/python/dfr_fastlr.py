# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Binary error stream with error rate 0.25 -> 0.75 -> 0.25.
x = np.concatenate([rng.binomial(1, 0.25, 1000), rng.binomial(1, 0.75, 1000), rng.binomial(1, 0.25, 1000)])

# Run FastLR on the binary stream.
detector = ph.DfrFastlr(tau=6, eps=0.1).fit(x)
out = detector.drifter_output
alarm_idx = np.flatnonzero(out["change_point"].notna())
cp_idx = out["change_point"].to_numpy()[alarm_idx]
print(pd.DataFrame({"alarm": alarm_idx, "estimated_change_point": cp_idx}))

# Plot a rolling error rate with alarm times (red) and estimated change points (blue).
rolling_err = pd.Series(x).rolling(50).mean()
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(x)), rolling_err)
plt.xlabel("Observation")
plt.ylabel("Rolling error rate")
plt.title("DfrFastlr detections")
for idx in alarm_idx:
    plt.axvline(idx, color="red", linestyle="--")
for idx in cp_idx:
    plt.axvline(idx, color="blue", linestyle=":")
plt.show()

print(f"Successfull run at {datetime.now()}")

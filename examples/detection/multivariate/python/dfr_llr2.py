# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Correlated features (a, b); b shifts by +2 starting at observation 2001.
n = 2600
a = rng.standard_normal(n)
b = a + rng.normal(0, 0.5, n)
b[2000:] = b[2000:] + 2
stream = pd.DataFrame({"a": a, "b": b})

# Fit LLR2 over the stream.
detector = ph.DfrLlr2(n_baseline=1000, window_size=200, step=50)
model = detector.fit(stream)
print(model.drifts)

# Plot feature 'b' and overlay the detected drifts.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(stream)), stream["b"], s=1, facecolors="none", edgecolors="black")
plt.xlabel("Observation")
plt.ylabel("b")
plt.title("DfrLlr2 detections")
plt.axvline(2000, color="blue", linestyle="--")
for d in model.drifts:
    plt.axvline(d["observation"], color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

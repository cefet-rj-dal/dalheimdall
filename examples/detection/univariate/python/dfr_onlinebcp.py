# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Univariate stream with a mean shift at observation 101.
data = pd.DataFrame({"serie": np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100)])})

# Run onlineBcp on the stream.
model = ph.DfrOnlinebcp(target_feat="serie", theta=0.95, threshold=0.7).fit(data)
print(model.changepoints)

# Plot the stream and mark detected change points.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(data)), data["serie"])
plt.xlabel("Observation")
plt.ylabel("serie")
plt.title("DfrOnlinebcp detections")
plt.axvline(100, color="blue", linestyle="--")
for idx in model.changepoints["location"]:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

# Load dalheimdall and the synthetic stream example.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)

# Load the univariate numeric stream used in this example.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]

# Plot the stream; it has four known change points.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()

# Instantiate the passive baseline.
model = ph.dfr_passive()

# Run the usual streaming loop.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events

# The baseline reports a drift on every observation.
print(detection["event"].sum())
print(len(serie))

print(f"Successfull run at {datetime.now()}")

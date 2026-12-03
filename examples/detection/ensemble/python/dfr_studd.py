# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Two classes separated by x1 + x2 = 0; after row 1200 points cluster near the boundary.
n = 2400
x = rng.standard_normal((n, 2))
x[1200:, 1] = -x[1200:, 0] + rng.normal(0, 0.2, 1200)
y = np.where(x[:, 0] + x[:, 1] > 0, "a", "b")
stream = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "class": y})

# Configure teacher classifier and run STUDD.
teacher = dal.ClaRf("class", ["a", "b"], ntree=20)
detector = ph.DfrStudd(
    teacher,
    detector=ph.DfrPageHinkley(delta=0.001, threshold=20),
    window_size=400,
    seed=1,
)
model = detector.fit(stream)
drifts = np.flatnonzero(model.drifter_output["drift"] == 1)
print(drifts)
print(f"Labels used: {model.labels_used} out of {len(stream)}")

# Plot the rolling student-teacher mimicking error and detected drifts.
err = model.drifter_output["error"]
rolling_err = err.fillna(0).rolling(50).mean()
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(rolling_err)), rolling_err)
plt.xlabel("Observation")
plt.ylabel("Rolling mimicking error")
plt.title("DfrStudd mimicking error and alarms")
plt.axvline(1200, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

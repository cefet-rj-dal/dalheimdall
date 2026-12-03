# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed for reproducibility.
rng = np.random.default_rng(1)

# Scores around 610; after row 3000 half of those above 643 drop by 200.
score = rng.normal(610, 50, 5000)
late = np.arange(3000, 5000)
drop = late[(score[late] > 643) & (rng.uniform(size=2000) < 0.5)]
score[drop] = score[drop] - 200
stream = pd.DataFrame({"cbm": score})

# Fit PSI detector over the stream.
detector = ph.DfrPsi(n_reference=2000, window_size=500, threshold=0.1)
model = detector.fit(stream)
out = model.drifter_output
evaluated = np.flatnonzero(out["psi_cbm"].notna())
print(pd.DataFrame({"idx": evaluated, "psi_cbm": out["psi_cbm"].to_numpy()[evaluated]}))
print(model.drifted)

# Plot PSI across evaluated windows.
plt.figure(figsize=(8, 4))
plt.plot(evaluated, out["psi_cbm"].iloc[evaluated], marker="o")
plt.xlabel("Observation")
plt.ylabel("PSI (cbm)")
plt.title("DfrPsi window scores")
plt.axhline(0.1, color="blue", linestyle="--")
drifts = evaluated[out["psi_cbm"].to_numpy()[evaluated] >= 0.1]
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

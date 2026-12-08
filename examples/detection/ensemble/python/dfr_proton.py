# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

# Fix the seed to make the example reproducible.
seed = 1
rng = np.random.default_rng(seed)

# Two in-distribution classes followed by 20 covariate-shifted inputs with high confidence.
def make_rows(n, center, p1):
    e = rng.normal(0, 0.05, (n, 3)) + np.asarray(center)
    return pd.DataFrame({"e1": e[:, 0], "e2": e[:, 1], "e3": e[:, 2], "p1": p1, "p2": 1 - p1})


stream = pd.concat([
    make_rows(50, [1, 0, 0], 0.9),
    make_rows(50, [0, 1, 0], 0.1),
    make_rows(20, [0, 0, 1], 0.9),
], ignore_index=True)

# Instantiate and fit PROTON over the embedding + probability stream.
detector = ph.dfr_proton(
    embedding_cols=["e1", "e2", "e3"],
    prob_cols=["p1", "p2"],
)
model = detector.fit(stream)
out = model.drifter_output
print(out[["score", "base_score", "proto_score", "alpha"]].tail(10))

# Plot the fused PROTON OOD score; notice the jump after observation 100.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["score"])
plt.xlabel("Observation")
plt.ylabel("PROTON OOD score")
plt.title("dfr_proton fused OOD score")
plt.axvline(100, color="red", linestyle="--")
plt.show()

print(f"Successfull run at {datetime.now()}")

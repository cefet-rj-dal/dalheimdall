# Maximum Concept Discrepancy (MCD-DD) Example

`DfrMcd` trains a contrastive set encoder over sample sets drawn from sub-windows and signals **virtual concept drift** when the Maximum Concept Discrepancy (MCD) between consecutive sub-window concepts exceeds a learned quantile threshold.

**Reference:** Wan, K., Liang, Y., and Yoon, S. (2024). *Online drift detection with maximum concept discrepancy*. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2924-2935. <doi:10.1145/3637528.3672016>

## Learning goal

This example shows how to run `DfrMcd` on a multivariate mixture stream:

1. build a 3D Gaussian mixture stream whose component weights shift mid-stream;
2. configure `DfrMcd` with compact window and network sizes for fast execution;
3. inspect `mcd` and `threshold` in `drifter_output`;
4. plot the MCD score against the learned threshold.

```python
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```

```python
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```

```python
# Mixture of two 3D Gaussians whose weight changes after row 1200.
def mixture(n, p):
    wide = rng.uniform(size=n) > p
    return rng.normal(20, np.where(wide, 50, 10)[:, None], size=(n, 3))


stream = pd.DataFrame(np.vstack([mixture(1200, 0.2), mixture(800, 0.8)]), columns=["V1", "V2", "V3"])
```

```python
# Fit MCD-DD with compact sub-window and encoder parameters.
detector = ph.DfrMcd(
    window_size=400,
    n_sub=5,
    m=15,
    k=6,
    hidden_size=16,
    output_size=16,
    epochs=1,
    seed=1,
)
model = detector.fit(stream)
```

```python
# Inspect evaluated windows and detected drifts.
out = model.drifter_output
evaluated = np.flatnonzero(out["mcd"].notna())
print(out.iloc[evaluated].rename_axis("idx").reset_index())
drifts = np.flatnonzero(out["mcd"] > out["threshold"])
print(drifts)
```

```python
# Plot MCD score vs. threshold on evaluated windows.
plt.figure(figsize=(8, 4))
plt.plot(evaluated, out["mcd"].iloc[evaluated], marker="o")
plt.plot(evaluated, out["threshold"].iloc[evaluated], color="blue", linestyle="--")
plt.xlabel("Observation")
plt.ylabel("MCD")
plt.title("DfrMcd discrepancy vs. threshold")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```

```python
print(f"Successfull run at {datetime.now()}")
```

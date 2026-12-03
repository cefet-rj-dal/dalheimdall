# Population Stability Index (PSI) Example

`DfrPsi` computes the Population Stability Index per feature over quantile bins of a baseline reference window and flags **virtual concept drift** when any feature's PSI exceeds `threshold` (commonly `0.1` for moderate drift and `0.25` for major drift).

**Reference:** Kurian, F., and Allali, J. (2024). *Population Stability Index for monitoring model inputs*. Journal of Data, Information and Management.

## Learning goal

This example shows how to monitor a score distribution with `DfrPsi`:

1. build a credit/score stream whose upper tail drops after observation 3000;
2. fit `DfrPsi` with `n_reference = 2000`, `window_size = 500` and `threshold = 0.1`;
3. inspect the PSI values per window in `drifter_output`;
4. plot the PSI progression against the threshold.


```
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```


```
# Scores around 610; after row 3000 half of those above 643 drop by 200.
score = rng.normal(610, 50, 5000)
late = np.arange(3000, 5000)
drop = late[(score[late] > 643) & (rng.uniform(size=2000) < 0.5)]
score[drop] = score[drop] - 200
stream = pd.DataFrame({"cbm": score})
```


```
# Fit PSI detector over the stream.
detector = ph.DfrPsi(n_reference=2000, window_size=500, threshold=0.1)
model = detector.fit(stream)
out = model.drifter_output
evaluated = np.flatnonzero(out["psi_cbm"].notna())
print(pd.DataFrame({"idx": evaluated, "psi_cbm": out["psi_cbm"].to_numpy()[evaluated]}))
print(model.drifted)
```

        idx   psi_cbm
    0  2499  0.010199
    1  2999  0.031679
    2  3499  0.204574
    3  3999  0.252788
    4  4499  0.148417
    5  4999  0.237462
    True



```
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
```


    
![png](fig/dfr_psi/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:34.329359


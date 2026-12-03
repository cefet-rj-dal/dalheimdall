# GreedyKS Example

`DfrGreedyks` performs an online one-sample Kolmogorov-Smirnov test on arbitrarily large streams using a constant-memory bucket sketch (GreedyKS). It can compare incoming observations against a known reference CDF or one estimated from an initial reference window, targeting **virtual concept drift** (or **real concept drift** when given an error signal).

**Reference:** Cardoso, D. O., and Galeno, R. (2023). *GreedyKS: Online Kolmogorov-Smirnov test with constant memory*. Journal of Computational Science, 71, 102057. <doi:10.1016/j.jocs.2023.102057>

## Learning goal

This example shows how to monitor a univariate stream with `DfrGreedyks`:

1. build a numeric stream with a shift in location;
2. instantiate `DfrGreedyks` fitting the reference distribution to the initial observations;
3. run `fit()` and inspect the drift alarms and KS statistics;
4. overlay the detected drift points on the stream.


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
# Univariate stream whose mean shifts from 1.0 to 1.5 at observation 1001.
x = np.concatenate([rng.normal(1, 1, 1000), rng.normal(1.5, 1, 1500)])
```


```
# Fit GreedyKS estimating a normal reference distribution from the first 300 points.
detector = ph.DfrGreedyks(cdf="norm", reference_size=300, alpha=0.01).fit(x)
drifts = np.flatnonzero(detector.drifter_output["drift"])
print(drifts)
```

    [1059]



```
# Plot the stream and mark the detected drifts.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(x)), x, s=1, facecolors="none", edgecolors="black")
plt.xlabel("Observation")
plt.ylabel("Value")
plt.title("DfrGreedyks detections")
plt.axvline(1000, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_greedyks/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:52.297892


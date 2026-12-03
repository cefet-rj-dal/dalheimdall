# LLR2 (Bayesian Network Log-Likelihood Ratio) Example

`DfrLlr2` fits a semiparametric Bayesian network (`spbn()`) on an initial baseline and applies a chi-square test to the per-node log-likelihood ratio between a sliding window and a reference window. It detects **virtual concept drift** in multivariate streams, including changes in feature dependencies.

**Reference:** Sojo, L., Bielza, C., and Larrañaga, P. (2027). *LLR2: Unsupervised concept drift detection with semiparametric Bayesian networks*. Expert Systems with Applications.

## Learning goal

This example shows how to monitor correlated multivariate data with `DfrLlr2`:

1. build a two-variable stream `(a, b)` where `b` shifts after row 2000;
2. fit `DfrLlr2` with a 1000-row baseline and sliding windows of 200 rows;
3. inspect the reported drift positions;
4. visualize the shifted variable and the detected alarms.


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
# Correlated features (a, b); b shifts by +2 starting at observation 2001.
n = 2600
a = rng.standard_normal(n)
b = a + rng.normal(0, 0.5, n)
b[2000:] = b[2000:] + 2
stream = pd.DataFrame({"a": a, "b": b})
```


```
# Fit LLR2 over the stream.
detector = ph.DfrLlr2(n_baseline=1000, window_size=200, step=50)
model = detector.fit(stream)
print(model.drifts)
```

    [{'observation': 2050, 'nodes': ['b'], 'lambda': [-2.0714208928860507], 'p_value': [0.04181092225745684]}]



```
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
```


    
![png](fig/dfr_llr2/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:31.740433


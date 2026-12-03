# Domino Drift Effect (DDE) Example

`DfrDde` monitors a subset of features in a multivariate stream and uses a correlation-based domino curve to estimate the drift probability of the unmonitored features. Because it monitors input distributions, it targets **virtual concept drift**.

**Reference:** Szűcs, G., and Németh, M. (2025). *Domino drift effect approach for probability estimation of feature drift in high-dimensional data*. Knowledge and Information Systems, 67, 4597-4621. <doi:10.1007/s10115-025-02362-0>

## Learning goal

This example demonstrates how to monitor a subset of correlated features with `DfrDde`:

1. create a 6-feature stream divided into two correlated groups (`a1..a3` and `b1..b3`);
2. monitor only `a1` and `b1` with `DfrDde`;
3. inspect the estimated DDE curve and the predicted drift scores for unmonitored features;
4. visualize the monitored feature alongside detected drifts.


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
# Generate six features in two correlated groups; the first group shifts twice.
n = 400


def make_block(n, shift):
    a = rng.normal(shift, 1, n)
    b = rng.standard_normal(n)
    return pd.DataFrame({
        "a1": a + rng.normal(0, 0.3, n),
        "a2": a + rng.normal(0, 0.3, n),
        "a3": a + rng.normal(0, 0.3, n),
        "b1": b + rng.normal(0, 0.3, n),
        "b2": b + rng.normal(0, 0.3, n),
        "b3": b + rng.normal(0, 0.3, n),
    })


stream = pd.concat([make_block(n, 0), make_block(n, 3), make_block(n, 3), make_block(n, 6)], ignore_index=True)
```


```
# Monitor only a1 and b1; DDE predicts drift on the unmonitored features.
detector = ph.DfrDde(
    monitored=["a1", "b1"],
    test="ks",
    threshold=1e-3,
    window_size=200,
    monitoring_step=50,
)
model = detector.fit(stream)
```


```
# Inspect the DDE curve, per-feature drift scores, and detected events.
print(model.curve)
print(model.feature_drift)
print(model.detections)
```

       threshold  pairs  drifting_pairs  probability      lift
    0        0.0   15.0             3.0     0.400000  1.000000
    1        0.1   14.0             3.0     0.428571  1.071429
    2        0.2    6.0             3.0     1.000000  2.500000
    3        0.3    6.0             3.0     1.000000  2.500000
    4        0.4    6.0             3.0     1.000000  2.500000
    5        0.5    6.0             3.0     1.000000  2.500000
    6        0.6    6.0             3.0     1.000000  2.500000
    7        0.7    6.0             3.0     1.000000  2.500000
    8        0.8    6.0             3.0     1.000000  2.500000
    9        0.9    5.0             2.0     0.800000  2.000000
    {'a1': 1.0, 'a2': 1.0, 'a3': 0.8, 'b1': 0.0, 'b2': 0.4, 'b3': 0.4}
    [{'observation': 550, 'drifting': ['a1', 'a2', 'a3'], 'scores': None, 'initialization': True}, {'observation': 1350, 'drifting': ['a1'], 'scores': {'a2': 1.0, 'a3': 0.8, 'b2': 0.4, 'b3': 0.4}, 'initialization': False}]



```
# Plot monitored feature a1 with the confirmed drift detections.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(stream)), stream["a1"])
plt.xlabel("Observation")
plt.ylabel("a1")
plt.title("DfrDde detections on group A")
for d in model.detections:
    plt.axvline(d["observation"], color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_dde/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:26.738108


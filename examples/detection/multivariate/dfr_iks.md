# Incremental Kolmogorov-Smirnov (IKS) Example

`DfrIks` maintains an incremental two-sample Kolmogorov-Smirnov test per feature on a treap with lazy propagation, comparing a reference sample against a sliding window in `O(log n)` per update. It targets **virtual concept drift**.

**Reference:** dos Reis, D. M., Flach, P., Matwin, S., and Batista, G. (2016). *Fast Unsupervised Online Drift Detection Using Incremental Kolmogorov-Smirnov Test*. Proceedings of the 22nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 1545-1554. <doi:10.1145/2939672.2939836>

## Learning goal

This example shows how to monitor a multivariate stream with `DfrIks`:

1. build a two-feature stream where feature `a` shifts at observation 601;
2. fit `DfrIks` over the stream;
3. inspect the drift detections in `drifter_output`;
4. plot feature `a` with the detected drift positions.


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
# Feature 'a' shifts mean by +1 after row 600; feature 'b' stays stationary.
data = pd.DataFrame({
    "a": np.concatenate([rng.standard_normal(600), rng.normal(1, 1, 600)]),
    "b": rng.standard_normal(1200),
})
```


```
# Run IKS on the two-feature stream.
detector = ph.DfrIks(window_size=100, seed=1).fit(data)
drifts = np.flatnonzero(detector.drifter_output["drift"])
print(drifts)
```

    [634 886]



```
# Plot feature 'a' and overlay the detected drifts.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(data)), data["a"], s=1, facecolors="none", edgecolors="black")
plt.xlabel("Observation")
plt.ylabel("a")
plt.title("DfrIks detections")
plt.axvline(600, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_iks/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:28.143740


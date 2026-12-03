# Cosine Similarity Embedding Drift Example

`DfrCosine` monitors high-dimensional embedding vectors by computing the average cosine similarity of each incoming embedding against a baseline reference set, averaged over a window. When the window score drops below `threshold`, a **virtual concept drift** is reported.

**Reference:** Nigenda, D., Karnin, Z., Zafar, M. B., Ramesha, R., Tan, A., Donini, M., and Kenthapadi, K. (2022). *Amazon SageMaker Model Monitor: A System for Real-Time Insights into Deployed Machine Learning Models*. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 3671-3681. <doi:10.1145/3534678.3539145>

## Learning goal

This example shows how to monitor a stream of embedding vectors with `DfrCosine`:

1. build a baseline embedding matrix and a stream with a directional shift;
2. instantiate `DfrCosine` with the baseline reference;
3. run `fit()` over the stream and inspect `drifter_output["window_score"]`;
4. visualize the window similarity score and the detected drift points.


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
# Build a 20-dimensional baseline and a stream where half the coordinates flip sign after row 20.
baseline = rng.normal(2, 1, (100, 20))
normal_part = rng.normal(2, 1, (20, 20))
flipped_part = rng.normal(2, 1, (20, 20)) @ np.diag(np.repeat([1, -1], 10))
stream = pd.DataFrame(np.vstack([normal_part, flipped_part]), columns=[f"V{i}" for i in range(1, 21)])
```


```
# Instantiate the cosine similarity drift detector and run it on the stream.
detector = ph.DfrCosine(reference=baseline, window_size=10, threshold=0.5)
model = detector.fit(stream)
```


```
# Inspect the evaluated windows and locate the drift alarms.
out = model.drifter_output
print(out[out["window_score"].notna()])
drifts = np.flatnonzero(out["window_score"].notna() & (out["window_score"] < 0.5))
print(drifts)
```

           score  window_score
    9   0.814102      0.810002
    19  0.787374      0.799821
    29  0.064804      0.008874
    39  0.141556      0.057266
    [29 39]



```
# Plot the per-observation cosine similarity and mark the detected drifts.
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(out)), out["score"])
plt.xlabel("Observation")
plt.ylabel("Cosine similarity")
plt.title("DfrCosine similarity score")
plt.axhline(0.5, color="blue", linestyle="--")
for idx in drifts:
    plt.axvline(idx, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_cosine/output_6_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:25.107499


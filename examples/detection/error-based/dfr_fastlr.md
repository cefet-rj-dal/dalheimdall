# FastLR Example

`DfrFastlr` monitors a binary stream (such as model prediction errors `0`/`1`) by finding the best two-segment Bernoulli likelihood-ratio split over border indices with a `(1 - eps)` approximation guarantee. Because it monitors prediction errors, it detects **real concept drift**.

**Reference:** Tatti, N. (2019). *Fast Algorithm for Finding the Best Change Point in Binary Streams*. Joint European Conference on Machine Learning and Knowledge Discovery in Databases (ECML PKDD). <doi:10.1007/978-3-030-10925-7_38>

## Learning goal

This example shows how to detect error-rate changes with `DfrFastlr`:

1. build a binary error stream with two regime changes;
2. run `DfrFastlr` over the stream;
3. inspect both the alarm times and the estimated change points;
4. visualize the moving error rate and the detected change points.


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
# Binary error stream with error rate 0.25 -> 0.75 -> 0.25.
x = np.concatenate([rng.binomial(1, 0.25, 1000), rng.binomial(1, 0.75, 1000), rng.binomial(1, 0.25, 1000)])
```


```
# Run FastLR on the binary stream.
detector = ph.DfrFastlr(tau=6, eps=0.1).fit(x)
out = detector.drifter_output
alarm_idx = np.flatnonzero(out["change_point"].notna())
cp_idx = out["change_point"].to_numpy()[alarm_idx]
print(pd.DataFrame({"alarm": alarm_idx, "estimated_change_point": cp_idx}))
```

       alarm  estimated_change_point
    0   1014                   999.0
    1   2023                  1999.0



```
# Plot a rolling error rate with alarm times (red) and estimated change points (blue).
rolling_err = pd.Series(x).rolling(50).mean()
plt.figure(figsize=(8, 4))
plt.plot(np.arange(len(x)), rolling_err)
plt.xlabel("Observation")
plt.ylabel("Rolling error rate")
plt.title("DfrFastlr detections")
for idx in alarm_idx:
    plt.axvline(idx, color="red", linestyle="--")
for idx in cp_idx:
    plt.axvline(idx, color="blue", linestyle=":")
plt.show()
```


    
![png](fig/dfr_fastlr/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:24.514556


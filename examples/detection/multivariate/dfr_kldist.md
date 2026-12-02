# KL-Dist (`DfrKldist`) — Drift Detection Example

DfrKldist compares a reference window and a sliding current window using a binned Kullback-Leibler divergence to detect **virtual concept drift** in multivariate streams.

**Reference:** Dasu, T., Krishnan, S., Venkatasubramanian, S., and Yi, K. (2006). *An information-theoretic approach to detecting changes in multi-dimensional data streams*. Symposium on the Interface of Statistics, Computing Science, and Applications.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrKldist`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(17)
part1 = pd.DataFrame(rng.normal(0.0, 1.0, size=(100, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(3.0, 1.0, size=(100, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrKldist(window_size=40, threshold=0.5)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.plot(stream["x2"], label="x2", alpha=0.8)
ax.axvline(100, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrKldist — Kullback-Leibler Divergence Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_kldist/output_1_1.png)
    


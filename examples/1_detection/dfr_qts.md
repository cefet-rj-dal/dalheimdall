# QTS (`DfrQts`) — Drift Detection Example

DfrQts monitors changes in spatial occupancy across a recursive quadtree partition of multivariate feature space to detect **virtual concept drift**.

**Reference:** Ramos, B. A., Castro, C. L., Coelho, T. A., and Angelov, P. P. (2024). *Unsupervised drift detection using quadtree spatial mapping*. ESANN 2024, 467-472; Coelho, R., Torres, L., and Castro, C. (2023). *Concept drift detection with quadtree-based spatial mapping of streaming data*. Information Sciences, 625, 578-592. doi:10.1016/j.ins.2023.01.023

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrQts`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(23)
part1 = pd.DataFrame(rng.normal(0.0, 0.5, size=(80, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(3.0, 0.5, size=(80, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrQts(window_size=30)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.plot(stream["x2"], label="x2", alpha=0.8)
ax.axvline(80, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrQts — Quadtree Occupancy Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_qts/output_1_1.png)
    


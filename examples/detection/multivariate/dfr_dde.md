# DDE (`DfrDde`) — Drift Detection Example

DDE (Domino Drift Effect) tracks how drift propagates across correlated feature subsets by evaluating subset-wise divergence curves and scoring multivariate **virtual concept drift**.

**Reference:** Szucs, G., and Nemeth, M. (2025). *Domino drift effect approach for probability estimation of feature drift in high-dimensional data*. Knowledge and Information Systems, 67, 4597-4621. doi:10.1007/s10115-025-02362-0

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrDde`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(14)
part1 = pd.DataFrame(rng.normal(0.0, 0.5, size=(80, 3)), columns=["x1", "x2", "x3"])
part2 = pd.DataFrame(rng.normal(3.5, 0.5, size=(80, 3)), columns=["x1", "x2", "x3"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrDde(window_size=40, threshold=0.2)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(80, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrDde — Domino Drift Effect")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_dde/output_1_1.png)
    


# MCD-DD (`DfrMcd`) — Drift Detection Example

MCD-DD trains a contrastive set encoder on sliding sub-windows and measures the Maximum Concept Discrepancy between concept embeddings to detect multivariate **virtual concept drift**.

**Reference:** Wan, K., Liang, Y., and Yoon, S. (2024). *Online drift detection with maximum concept discrepancy*. ACM SIGKDD, 2924-2935. doi:10.1145/3637528.3672016

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrMcd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(19)
part1 = pd.DataFrame(rng.normal(0.0, 0.4, size=(40, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(5.0, 0.4, size=(40, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrMcd(window_size=40, n_sub=4, m=5, k=4, hidden_size=16, output_size=8, epochs=2, percentile=0.80, seed=19)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(40, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrMcd — Maximum Concept Discrepancy Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_mcd/output_1_1.png)
    


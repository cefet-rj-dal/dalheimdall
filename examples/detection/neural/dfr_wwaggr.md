# WWAggr (`DfrWwAggr`) — Drift Detection Example

WWAggr aggregates change-point scores from an ensemble of representation or deep CPD models (`tscp2`, `ts2vec`, `indid`) using sliding-window Wasserstein (or MMD) distances between anchor and current score distributions.

**Reference:** Stepikin, A., Romanenkova, E., and Zaytsev, A. (2025). *WWAggr: A window Wasserstein-based aggregation for ensemble change point detection*. IEEE ICDM 2025, 1535-1544. doi:10.1109/ICDM65498.2025.00163

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrWwAggr`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(27)
x = np.zeros((6, 32, 2))
for i in range(6):
    x[i, :16] = rng.normal(0.0, 0.3, size=(16, 2))
    x[i, 16:] = rng.normal(3.0, 0.3, size=(16, 2))

ens = ph.cpd_ensemble([ph.tscp2(x, window=4, hidden=8, seed=1), ph.ts2vec(x, window=4, hidden=8, seed=2)])
detector = ph.DfrWwAggr(ens, threshold=0.05, method="wasserstein", window_size=3)
detector.fit(pd.DataFrame(x[0], columns=["x1", "x2"]))
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(detector.drifter_output["score"], label="WWAggr score")
ax.axvline(16, color="crimson", linestyle="--", label="True change point")
ax.set_title("DfrWwAggr — Window Wasserstein Ensemble CPD")
ax.set_xlabel("Time step")
ax.set_ylabel("Score")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_wwaggr/output_1_1.png)
    


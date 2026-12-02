# PSI (`DfrPsi`) — Drift Detection Example

DfrPsi monitors the Population Stability Index (symmetrised KL divergence over baseline quantile bins) between a reference window and incoming chunks to detect **virtual concept drift**.

**Reference:** Kurian, J. F., and Allali, M. (2024). *Detecting drifts in data streams using Kullback-Leibler (KL) divergence measure for data engineering applications*. Journal of Data, Information and Management, 6, 207-216. doi:10.1007/s42488-024-00119-y

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrPsi`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(22)
df = pd.DataFrame({"x": np.concatenate([rng.normal(0.0, 1.0, 120), rng.normal(2.5, 1.0, 120)])})

detector = ph.DfrPsi(target_feat="x", window_size=40, threshold=0.25)
detector.fit(df)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(df["x"], linewidth=0.9, label="x")
ax.axvline(120, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrPsi — Population Stability Index Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_psi/output_1_1.png)
    


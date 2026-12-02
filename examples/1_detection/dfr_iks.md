# IKS (`DfrIks`) — Drift Detection Example

IKS (Incremental Kolmogorov-Smirnov) maintains a balanced treap with lazy propagation to compute the exact two-sample KS statistic in `O(log N)` time per update, detecting **virtual concept drift**.

**Reference:** dos Reis, D. M., Flach, P., Matwin, S., and Batista, G. (2016). *Fast unsupervised online drift detection using incremental Kolmogorov-Smirnov test*. ACM SIGKDD, 1545-1554. doi:10.1145/2939672.2939836

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrIks`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(16)
df = pd.DataFrame({"x": np.concatenate([rng.normal(0.0, 1.0, 120), rng.normal(2.5, 1.0, 120)])})

detector = ph.DfrIks(target_feat="x", window_size=50, alpha=0.01)
detector.fit(df)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(df["x"], linewidth=0.9, label="x")
ax.axvline(120, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrIks — Incremental Kolmogorov-Smirnov Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_iks/output_1_1.png)
    


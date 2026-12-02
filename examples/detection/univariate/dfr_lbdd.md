# LBDD (`DfrLbdd`) — Drift Detection Example

LBDD (Levene-Based Drift Detector) compares the dispersion (variance/spread) of two consecutive windows using Levene's test to detect **virtual concept drift** driven by scale changes.

**Reference:** Levene, H. (1960). *Robust tests for equality of variances*. In Contributions to Probability and Statistics, Stanford University Press, 278-292.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrLbdd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(9)
serie = np.concatenate([rng.normal(0.0, 0.5, 150), rng.normal(0.0, 3.0, 150)])

detector = ph.DfrLbdd(target_feat="x", window_size=40, alpha=0.01)
drifts = []
for i, val in enumerate(serie):
    if detector.update_state(float(val)):
        drifts.append(i)
        detector.reset_state()

print("Detected drift indices:", drifts)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(serie, linewidth=0.9, label="x")
for d in drifts:
    ax.axvline(d, color="crimson", linestyle="--", label="Drift" if d == drifts[0] else None)
ax.set_title("DfrLbdd — Levene Variance Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [158]
    


    
![png](fig/dfr_lbdd/output_1_1.png)
    


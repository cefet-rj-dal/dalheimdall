# MCDD (`DfrMcdd`) — Drift Detection Example

MCDD (Mann-Whitney / Mean-Change Drift Detector) tests for shifts in location between a reference window and a recent window to detect **virtual concept drift**.

**Reference:** Mann, H. B., and Whitney, D. R. (1947). *On a test of whether one of two random variables is stochastically larger than the other*. Annals of Mathematical Statistics, 18(1), 50-60. doi:10.1214/aoms/1177730491

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrMcdd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(10)
serie = np.concatenate([rng.normal(0.0, 1.0, 150), rng.normal(3.0, 1.0, 150)])

detector = ph.DfrMcdd(target_feat="x", window_size=40, alpha=0.01)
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
ax.set_title("DfrMcdd — Location Shift Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [66, 146, 209]
    


    
![png](fig/dfr_mcdd/output_1_1.png)
    


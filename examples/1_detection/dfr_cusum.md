# CUSUM (`DfrCusum`) — Drift Detection Example

CUSUM (Cumulative Sum) is a sequential change-point detector that accumulates deviations of a monitored error stream above its target mean and triggers an alarm when the cumulative sum exceeds a threshold `lambda_`. Applied to a binary prediction-error stream, it detects **real concept drift**.

**Reference:** Page, E. S. (1954). *Continuous inspection schemes*. Biometrika, 41(1/2), 100-115. doi:10.1093/biomet/41.1-2.100

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrCusum`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(1)
errors = np.concatenate([(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.45).astype(int)])

detector = ph.DfrCusum(lambda_=8.0, delta=0.05)
drifts = []
for i, err in enumerate(errors):
    if detector.update_state(int(err)):
        drifts.append(i)
        detector.reset_state()

print("Detected drift indices:", drifts)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(np.convolve(errors, np.ones(15) / 15, mode="same"), label="Rolling error rate")
for d in drifts:
    ax.axvline(d, color="crimson", linestyle="--", label="Drift" if d == drifts[0] else None)
ax.set_title("DfrCusum — Real Concept Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Error rate")
ax.legend()
```

    Detected drift indices: [171]
    


    
![png](fig/dfr_cusum/output_1_1.png)
    


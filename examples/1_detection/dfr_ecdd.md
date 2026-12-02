# ECDD (`DfrEcdd`) — Drift Detection Example

ECDD (EWMA for Concept Drift Detection) monitors an exponentially weighted moving average of binary classification errors with dynamic control limits, detecting **real concept drift** in streaming classifiers.

**Reference:** Ross, G. J., Adams, N. M., Tasoulis, D. K., and Hand, D. J. (2012). *Exponentially weighted moving average charts for detecting concept drift*. Pattern Recognition Letters, 33(2), 191-198. doi:10.1016/j.patrec.2011.08.019

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrEcdd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(2)
errors = np.concatenate([(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.40).astype(int)])

detector = ph.DfrEcdd(min_run_instances=30, lambda_=0.2)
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
ax.set_title("DfrEcdd — EWMA Real Concept Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Error rate")
ax.legend()
```

    Detected drift indices: [49, 163]
    


    
![png](fig/dfr_ecdd/output_1_1.png)
    


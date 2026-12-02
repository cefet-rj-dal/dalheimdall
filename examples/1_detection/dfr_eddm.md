# EDDM (`DfrEddm`) — Drift Detection Example

EDDM (Early Drift Detection Method) tracks the average distance between consecutive classification errors and its standard deviation, offering improved sensitivity to gradual **real concept drift**.

**Reference:** Baena-García, M., del Campo-Ávila, J., Fidalgo, R., Bifet, A., Gavaldà, R., and Morales-Bueno, R. (2006). *Early drift detection method*. Fourth International Workshop on Knowledge Discovery from Data Streams (IWKDDS), 77-86.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrEddm`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(3)
errors = np.concatenate([(rng.random(150) < 0.08).astype(int), (rng.random(150) < 0.45).astype(int)])

detector = ph.DfrEddm(min_instances=20)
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
ax.set_title("DfrEddm — Early Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Error rate")
ax.legend()
```

    Detected drift indices: [218]
    


    
![png](fig/dfr_eddm/output_1_1.png)
    


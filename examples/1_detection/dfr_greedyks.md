# GreedyKS (`DfrGreedyks`) — Drift Detection Example

GreedyKS maintains a fixed-size quantile sketch of a univariate stream and tests for **virtual concept drift** against a reference distribution using a one-sample Kolmogorov-Smirnov statistic in constant memory.

**Reference:** Lall, A. (2015). *Data streaming algorithms for the Kolmogorov-Smirnov test*. IEEE International Conference on Big Data, 95-104. doi:10.1109/BigData.2015.7363746

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrGreedyks`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(7)
serie = np.concatenate([rng.normal(0.0, 1.0, 150), rng.normal(2.5, 1.0, 150)])

detector = ph.DfrGreedyks(target_feat="x", reference_size=60, alpha=0.01)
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
ax.set_title("DfrGreedyks — Online KS Sketch Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [170]
    


    
![png](fig/dfr_greedyks/output_1_1.png)
    


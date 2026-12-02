# OnlineBCP (`DfrOnlinebcp`) — Drift Detection Example

OnlineBCP implements Bayesian Online Changepoint Detection (BOCPD) in log-space using a conjugate Normal-Inverse-Gamma predictive model, tracking the posterior run-length distribution to detect **virtual concept drift**.

**Reference:** Adams, R. P., and MacKay, D. J. C. (2007). *Bayesian online changepoint detection*. arXiv:0710.3742.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrOnlinebcp`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(11)
serie = np.concatenate([rng.normal(0.0, 0.5, 100), rng.normal(4.0, 0.5, 100)])

detector = ph.DfrOnlinebcp(target_feat="x", theta=0.95, threshold=0.5)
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
ax.set_title("DfrOnlinebcp — Bayesian Online Changepoint Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [100]
    


    
![png](fig/dfr_onlinebcp/output_1_1.png)
    


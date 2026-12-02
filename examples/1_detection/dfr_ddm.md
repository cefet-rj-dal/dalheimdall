# DDM (`DfrDdm`) — Drift Detection Example

DDM (Drift Detection Method) models the online error rate of a classifier as a Bernoulli random variable and signals **real concept drift** when `p + s` rises significantly above its historical minimum `p_min + out_control_level * s_min`.

**Reference:** Gama, J., Medas, P., Castillo, G., and Rodrigues, P. (2004). *Learning with drift detection*. Advances in Artificial Intelligence – SBIA 2004, LNCS 3171, 286-295. doi:10.1007/978-3-540-28645-5_29

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrDdm`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(1)
errors = np.concatenate([(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.40).astype(int)])

detector = ph.DfrDdm(min_instances=30, warning_level=2.0, out_control_level=3.0)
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
ax.set_title("DfrDdm — Real Concept Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Error rate")
ax.legend()
```

    Detected drift indices: [158]
    


    
![png](fig/dfr_ddm/output_1_1.png)
    


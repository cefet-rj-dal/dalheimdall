# HDDM (`DfrHddm`) — Drift Detection Example

HDDM (Hoeffding Drift Detection Method, HDDM_A) applies Hoeffding's inequality to bound moving averages of binary classification errors, providing theoretical false-positive guarantees for **real concept drift**.

**Reference:** Frías-Blanco, I., del Campo-Ávila, J., Ramos-Jiménez, G., Morales-Bueno, R., Ortiz-Díaz, A., and Caballero-Mota, Y. (2015). *Online and non-parametric drift detection methods based on Hoeffding's bounds*. IEEE TKDE, 27(3), 810-823. doi:10.1109/TKDE.2014.2345382

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrHddm`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import dalheimdall as ph

rng = np.random.default_rng(5)
errors = np.concatenate([(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.40).astype(int)])

detector = ph.DfrHddm(drift_confidence=0.001, warning_confidence=0.005)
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
ax.set_title("DfrHddm — Hoeffding Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Error rate")
ax.legend()
```

    Detected drift indices: [197]
    


    
![png](fig/dfr_hddm/output_1_1.png)
    


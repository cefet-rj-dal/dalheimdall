# ADWIN (`DfrAdwin`) — Drift Detection Example

ADWIN (Adaptive Windowing) maintains a compressed exponential-histogram window of recent observations and drops older subwindows whenever two subwindow means differ beyond a Hoeffding-style bound. Monitored on a feature stream, it detects **virtual concept drift**.

**Reference:** Bifet, A., and Gavaldà, R. (2007). *Learning from time-changing data with adaptive windowing*. SIAM International Conference on Data Mining (SDM), 443-448. doi:10.1137/1.9781611972771.42

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrAdwin`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import dalheimdall as ph

data = ph.datasets.st_drift_examples(seed=1)["uv_virtual_drift"]
serie = data["serie"].to_numpy()

detector = ph.DfrAdwin(target_feat="serie", delta=0.002)
drifts = []
for i, val in enumerate(serie):
    if detector.update_state(float(val)):
        drifts.append(i)
        detector.reset_state()

print("Detected drift indices:", drifts)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(serie, linewidth=0.9, label="serie")
for d in drifts:
    ax.axvline(d, color="crimson", linestyle="--", label="Drift" if d == drifts[0] else None)
ax.set_title("DfrAdwin — Univariate Virtual Concept Drift")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [223, 351, 415]
    


    
![png](fig/dfr_adwin/output_1_1.png)
    


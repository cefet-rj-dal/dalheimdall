# KSWIN (`DfrKswin`) — Drift Detection Example

KSWIN (Kolmogorov-Smirnov Windowing) compares the most recent `stat_size` points against a uniform random subsample of older points in a sliding window of length `window_size` using the two-sample KS test to detect **virtual concept drift**.

**Reference:** Raab, C., Heusinger, M., and Schleif, F.-M. (2020). *Reactive soft prototype computing for concept drift streams*. Neurocomputing, 416, 340-351. doi:10.1016/j.neucom.2019.11.111

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrKswin`.
3. Replay the stream with `StreamDetection` and collect the alarms.
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import dalheimdall as ph

data = ph.datasets.st_drift_examples(seed=1)["uv_virtual_drift"]
serie = data["serie"].to_numpy()

detector = ph.DfrKswin(target_feat="serie", window_size=100, stat_size=30, alpha=0.005)
sim = ph.StreamDetection(detector).fit(serie)
drifts = sim.drifts

print("Detected drift indices:", drifts)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(serie, linewidth=0.9, label="serie")
for d in drifts:
    ax.axvline(d, color="crimson", linestyle="--", label="Drift" if d == drifts[0] else None)
ax.set_title("DfrKswin — Sliding-Window KS Drift Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [212, 316, 386, 457]
    


    
![png](fig/dfr_kswin/output_1_1.png)
    


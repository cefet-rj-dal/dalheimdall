# Page-Hinkley (`DfrPageHinkley`) — Drift Detection Example

The Page-Hinkley test monitors the cumulative difference between incoming values and their running mean (minus a tolerance `delta`), flagging **virtual concept drift** when the statistic exceeds `lambda_`.

**Reference:** Page, E. S. (1954). *Continuous inspection schemes*. Biometrika, 41(1/2), 100-115. doi:10.1093/biomet/41.1-2.100

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrPageHinkley`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import dalheimdall as ph

data = ph.datasets.st_drift_examples(seed=1)["uv_virtual_drift"]
serie = data["serie"].to_numpy()

detector = ph.DfrPageHinkley(target_feat="serie", delta=0.005, threshold=20.0)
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
ax.set_title("DfrPageHinkley — Sequential Change-Point Detection")
ax.set_xlabel("Observation")
ax.set_ylabel("Value")
ax.legend()
```

    Detected drift indices: [201]
    


    
![png](fig/dfr_page_hinkley/output_1_1.png)
    


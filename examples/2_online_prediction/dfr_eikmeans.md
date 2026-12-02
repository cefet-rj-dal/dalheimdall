# EI-kMeans (`DfrEikmeans`) — Online Prediction with `AdpRetrain`

This example plugs `DfrEikmeans` into `AdpRetrain` alongside a `pydaltoolbox.ClaDtree` classifier to detect concept drift and retrain adaptively.

**Reference:** Liu, A., Lu, J., Liu, F., and Zhang, G. (2018). *Accumulating regional density dissimilarity for concept drift detection in data streams*. Pattern Recognition, 76, 256-272. doi:10.1016/j.patcog.2017.11.009


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph

rng = np.random.default_rng(42)
x1 = rng.normal(0.0, 1.0, size=(120, 2))
y1 = (x1[:, 0] > 0.0).astype(int)
x2 = rng.normal(3.0, 1.0, size=(120, 2))
y2 = (x2[:, 0] <= 3.0).astype(int)
x = np.vstack([x1, x2])
y = np.concatenate([y1, y2]).astype(str)
df = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})

wf = ph.AdpRetrain(
    model=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
    drift_method=ph.DfrEikmeans(window_size=40, k=3, alpha=0.01),
    warmup_size=40,
)

batch_drifts = []
for b_idx, start in enumerate(range(0, len(df), 40)):
    batch = df.iloc[start : start + 40]
    wf.fit(batch[["x1", "x2"]], batch[["y"]])
    batch_drifts.append(int(wf.drifted))

print("Batches processed:", len(batch_drifts))
print("Drifts triggered :", sum(batch_drifts))

fig, ax = plt.subplots(figsize=(7, 2.6))
ax.bar(range(1, len(batch_drifts) + 1), batch_drifts, color='steelblue')
ax.set_title("AdpRetrain + DfrEikmeans — Drift Alarms per Batch")
ax.set_xlabel("Batch")
ax.set_ylabel("Drift (0/1)")
ax.set_ylim(-0.05, 1.2)
```

    Batches processed: 6
    Drifts triggered : 0
    


    
![png](fig/dfr_eikmeans/output_1_1.png)
    


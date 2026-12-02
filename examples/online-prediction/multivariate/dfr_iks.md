# IKS (`DfrIks`) — Online Prediction with `AdpRetrain`

This example plugs `DfrIks` into `AdpRetrain` alongside a `pydaltoolbox.ClaDtree` classifier to detect concept drift and retrain adaptively.

**Reference:** dos Reis, D. M., Flach, P., Matwin, S., and Batista, G. (2016). *Fast unsupervised online drift detection using incremental Kolmogorov-Smirnov test*. ACM SIGKDD, 1545-1554. doi:10.1145/2939672.2939836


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
    drift_method=ph.DfrIks(target_feat='x1', window_size=40, alpha=0.01),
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
ax.set_title("AdpRetrain + DfrIks — Drift Alarms per Batch")
ax.set_xlabel("Batch")
ax.set_ylabel("Drift (0/1)")
ax.set_ylim(-0.05, 1.2)
```

    Batches processed: 6
    Drifts triggered : 1
    


    
![png](fig/dfr_iks/output_1_1.png)
    


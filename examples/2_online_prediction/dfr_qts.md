# QTS (`DfrQts`) — Online Prediction with `AdpRetrain`

This example plugs `DfrQts` into `AdpRetrain` alongside a `pydaltoolbox.ClaDtree` classifier to detect concept drift and retrain adaptively.

**Reference:** Ramos, B. A., Castro, C. L., Coelho, T. A., and Angelov, P. P. (2024). *Unsupervised drift detection using quadtree spatial mapping*. ESANN 2024, 467-472; Coelho, R., Torres, L., and Castro, C. (2023). *Concept drift detection with quadtree-based spatial mapping of streaming data*. Information Sciences, 625, 578-592. doi:10.1016/j.ins.2023.01.023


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
    drift_method=ph.DfrQts(window_size=30),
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
ax.set_title("AdpRetrain + DfrQts — Drift Alarms per Batch")
ax.set_xlabel("Batch")
ax.set_ylabel("Drift (0/1)")
ax.set_ylim(-0.05, 1.2)
```

    Batches processed: 6
    Drifts triggered : 0
    


    
![png](fig/dfr_qts/output_1_1.png)
    


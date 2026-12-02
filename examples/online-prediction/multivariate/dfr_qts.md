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

sim = ph.StreamPrediction(wf, features=["x1", "x2"], target="y", batch_size=40).fit(df)
print(sim.results.drop(columns=["elapsed"]).round(3).to_string(index=False))
s = sim.summary
print()
print(
    f"Accuracy {s['accuracy']:.3f} | Precision {s['precision']:.3f} | "
    f"Recall {s['recall']:.3f} | F1 {s['f1']:.3f} | Drifts {s['drifts']}"
)

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(sim.results["batch"], sim.results["accuracy"], marker="o", color="steelblue", label="Accuracy")
for b in sim.drifts:
    ax.axvline(b, color="crimson", linestyle="--", label="Drift" if b == sim.drifts[0] else None)
ax.set_title("AdpRetrain + DfrQts — Prequential Accuracy per Batch")
ax.set_xlabel("Batch")
ax.set_ylabel("Accuracy")
ax.set_ylim(-0.05, 1.05)
ax.legend()
```

     batch  tp  fp  tn  fn  drifted  accuracy  precision  recall    f1
         1   0   0   0   0    False       NaN        NaN     NaN   NaN
         2  18   0  22   0    False     1.000      1.000     1.0 1.000
         3  18   0  22   0    False     1.000      1.000     1.0 1.000
         4  17  23   0   0    False     0.425      0.425     1.0 0.596
         5  17  23   0   0    False     0.425      0.425     1.0 0.596
         6  21  19   0   0    False     0.525      0.525     1.0 0.689
    
    Accuracy 0.675 | Precision 0.583 | Recall 1.000 | F1 0.737 | Drifts 0
    


    
![png](fig/dfr_qts/output_1_1.png)
    


# LLR2 (SPBN) (`DfrLlr2`) — Drift Detection Example

DfrLlr2 fits a Semiparametric Bayesian Network (SPBN) on a reference window and monitors the log-likelihood ratio of incoming batches to detect structural and distributional **virtual concept drift**.

**Reference:** Atienza, D., Bielza, C., and Larrañaga, P. (2022). *Semiparametric Bayesian networks*. Information Sciences, 584, 564-582. doi:10.1016/j.ins.2021.10.070

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrLlr2`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(18)
part1 = pd.DataFrame(rng.normal(0.0, 0.6, size=(80, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(3.5, 0.6, size=(80, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrLlr2(window_size=40, alpha=0.05)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(80, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrLlr2 — SPBN Log-Likelihood Ratio Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_llr2/output_1_1.png)
    


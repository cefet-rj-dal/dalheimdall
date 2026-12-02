# PADD (`DfrPadd`) — Drift Detection Example

PADD (Parallel Activations Drift Detector) projects incoming chunks through an untrained random neural network and runs repeated two-sample t-tests on its output activations to detect multivariate **virtual concept drift**.

**Reference:** Komorniczak, J., and Ksieniewicz, P. (2024). *Unsupervised concept drift detection based on parallel activations of neural network*. arXiv:2404.07776.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrPadd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(21)
part1 = pd.DataFrame(rng.normal(0.0, 0.5, size=(60, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(4.0, 0.5, size=(60, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrPadd(chunk_size=20, outputs=10, replications=15, sample_size=15, hidden=8, seed=21)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(60, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrPadd — Parallel Activations Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_padd/output_1_1.png)
    


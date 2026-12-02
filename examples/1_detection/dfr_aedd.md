# AEDD (`DfrAedd`) — Drift Detection Example

AEDD (Autoencoder Drift Detector) fits an unsupervised autoencoder on a baseline window and monitors its reconstruction error over incoming multivariate observations to detect **virtual concept drift**.

**Reference:** Jaworski, M., Rutkowski, L., and Angelov, P. (2020). *Concept drift detection using autoencoders in data streams processing*. ICAISC 2020, LNCS 12415, 124-133. doi:10.1007/978-3-030-61401-0_12

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrAedd`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(12)
part1 = pd.DataFrame(rng.normal(0.0, 0.5, size=(80, 3)), columns=["x1", "x2", "x3"])
part2 = pd.DataFrame(rng.normal(4.0, 0.5, size=(80, 3)), columns=["x1", "x2", "x3"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrAedd(encoding_size=2, window_size=40, criteria="mann_whitney")
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.plot(stream["x2"], label="x2", alpha=0.8)
ax.axvline(80, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrAedd — Autoencoder Multivariate Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_aedd/output_1_1.png)
    


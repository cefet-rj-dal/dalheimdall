# MMQT (`DfrMmqt`) — Drift Detection Example

MMQT (Multimodal QuantTree) builds a quantile histogram partition over multivariate reference data and runs a distribution-free batch hypothesis test to detect **virtual concept drift**.

**Reference:** Boracchi, G., Carrera, D., Cervellera, C., and Macciò, D. (2018). *QuantTree: Histograms for change detection in multivariate data streams*. ICML 2018, PMLR 80, 639-648.

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrMmqt`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(20)
part1 = pd.DataFrame(rng.normal(0.0, 0.8, size=(100, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(3.0, 0.8, size=(100, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrMmqt(window_size=50, batch_size=25, alpha=0.01)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(100, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrMmqt — Multimodal QuantTree Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_mmqt/output_1_1.png)
    


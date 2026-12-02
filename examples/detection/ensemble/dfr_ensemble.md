# Ensemble (CEDD / FEDD) (`DfrEnsemble`) — Drift Detection Example

DfrEnsemble combines multiple distribution-based drift detectors via crisp (`tolerance=0`, CEDD) or fuzzy temporal-tolerance voting (`tolerance > 0`, FEDD) for robust multivariate drift detection.

**Reference:** Giusti Tavares, L., et al. (2025). *Fuzzy-based ensemble method for robust concept drift detection in multivariate time series*. IJCNN 2025. doi:10.1109/IJCNN64981.2025.11228919

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrEnsemble`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(28)
part1 = pd.DataFrame(rng.normal(0.0, 1.0, size=(100, 3)), columns=["x1", "x2", "x3"])
part2 = pd.DataFrame(rng.normal(2.5, 1.0, size=(100, 3)), columns=["x1", "x2", "x3"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrEnsemble(
    drifter_list=[
        ph.DfrAdwin(target_feat="x1"),
        ph.DfrPageHinkley(target_feat="x2"),
        ph.DfrPsi(target_feat="x3", window_size=40, threshold=0.25),
    ],
    voting="majority",
    tolerance=25.0,
)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.axvline(100, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrEnsemble — Fuzzy Ensemble Drift Detection (FEDD)")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_ensemble/output_1_1.png)
    


# EI-kMeans (`DfrEikmeans`) — Drift Detection Example

EI-kMeans partitions a multivariate reference window into equal-intensity Voronoi cells via greedy k-means and compares incoming windows with Pearson's chi-square test to detect **virtual concept drift**.

**Reference:** Liu, A., Lu, J., Liu, F., and Zhang, G. (2018). *Accumulating regional density dissimilarity for concept drift detection in data streams*. Pattern Recognition, 76, 256-272. doi:10.1016/j.patcog.2017.11.009

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrEikmeans`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(15)
part1 = pd.DataFrame(rng.normal(0.0, 0.6, size=(100, 2)), columns=["x1", "x2"])
part2 = pd.DataFrame(rng.normal(3.0, 0.6, size=(100, 2)), columns=["x1", "x2"])
stream = pd.concat([part1, part2], ignore_index=True)

detector = ph.DfrEikmeans(window_size=50, k=4, alpha=0.01)
detector.fit(stream)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(stream["x1"], label="x1", alpha=0.8)
ax.plot(stream["x2"], label="x2", alpha=0.8)
ax.axvline(100, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrEikmeans — Equal-Intensity k-Means Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: False
    


    
![png](fig/dfr_eikmeans/output_1_1.png)
    


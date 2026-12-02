# Multi-Criteria (`DfrMultiCriteria`) — Drift Detection Example

DfrMultiCriteria combines heterogeneous drift detectors under `or`, `and`, or `fuzzy` aggregation rules into a single `Drifter` object compatible with `AdpRetrain`.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. doi:10.1145/2523813

## Learning Goal

1. Prepare a stream with a known drift point.
2. Instantiate `DfrMultiCriteria`.
3. Run sequential monitoring (`update_state()` / `fit()`).
4. Inspect the detected drift points and diagnostic plot.


```
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph

rng = np.random.default_rng(29)
df = pd.DataFrame({"x1": np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(3.0, 1.0, 100)])})

detector = ph.DfrMultiCriteria(
    drifter_list=[ph.DfrAdwin(target_feat="x1"), ph.DfrPageHinkley(target_feat="x1")],
    combination="or",
)
detector.fit(df)
print("Drift detected:", detector.drifted)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(df["x1"], label="x1")
ax.axvline(100, color="crimson", linestyle="--", label="True shift")
ax.set_title("DfrMultiCriteria — Combined Drift Detection")
ax.set_xlabel("Observation")
ax.legend()
```

    Drift detected: True
    


    
![png](fig/dfr_multi_criteria/output_1_1.png)
    


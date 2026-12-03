# Quadtree Spatial Mapping (QTS) Example

`DfrQts` maps recent observations onto a quadtree over `[lower, upper]` and signals **virtual concept drift** when the tree occupancy (number of occupied leaves) shifts or its derivative changes significantly relative to a reference period.

**Reference:** Ramos, G., et al. (2024). *Quadtree Spatial Mapping for Unsupervised Concept Drift Detection*. European Symposium on Artificial Neural Networks (ESANN).

## Learning goal

This example shows how `DfrQts` detects a spatial spread change in 2D data:

1. build a 2D stream that starts tightly clustered and spreads over the unit square after row 1500;
2. fit `DfrQts` over the stream;
3. inspect `model.detections` and `drifter_output["occupancy"]`;
4. plot the quadtree occupancy curve with detected drift points.


```
# Load pydaltoolbox and dalheimdall.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydaltoolbox as dal
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
rng = np.random.default_rng(1)
```


```
# Concentrated cluster in [0, 1]^2 that spreads uniformly after row 1500.
n = 1500
before = pd.DataFrame({"x": rng.normal(0.3, 0.05, n), "y": rng.normal(0.3, 0.05, n)})
after = pd.DataFrame({"x": rng.uniform(size=n), "y": rng.uniform(size=n)})
stream = pd.concat([before, after], ignore_index=True)
```


```
# Fit QTS over the 2D stream.
model = ph.DfrQts(window_size=200, reference_size=600).fit(stream)
print(model.detections)
```

       observation    strategy
    0         1505  derivative



```
# Plot quadtree occupancy and overlay the detected drifts.
plt.figure(figsize=(8, 4))
plt.plot(model.drifter_output["occupancy"].to_numpy())
plt.xlabel("Observation")
plt.ylabel("Occupancy")
plt.title("DfrQts occupancy curve")
plt.axvline(n, color="blue", linestyle="--")
if len(model.detections) > 0:
    for obs in model.detections["observation"]:
        plt.axvline(obs, color="red", linestyle="--")
plt.show()
```


    
![png](fig/dfr_qts/output_5_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:36.903105


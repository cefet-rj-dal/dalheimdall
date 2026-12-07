# Inactive Baseline Example

`dfr_inactive` is a dummy detector that never reports a drift. It does not monitor anything; it exists as a lower baseline, so that the benefit of a real detector can be measured against a model that is never retrained.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example shows that the inactive baseline follows the same streaming loop as every other detector, so it can replace any detector in an experiment without changing the surrounding code.


```
# Load dalheimdall and the synthetic stream example.
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dalheimdall as ph
```


```
# Fix the seed for reproducibility.
seed = 1
rng = np.random.default_rng(seed)
```


```
# Load the univariate numeric stream used in this example.
st_drift_examples = ph.datasets.st_drift_examples()
serie = st_drift_examples["uv_virtual_drift"]
```


```
# Plot the stream; it has four known change points.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
plt.show()
```


    
![png](fig/dfr_inactive/output_4_0.png)
    



```
# Instantiate the inactive baseline.
model = ph.dfr_inactive()
```


```
# Run the usual streaming loop.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# The baseline never reports a drift, whatever the stream.
print(detection[detection["type"] == "drift"])
print(detection["event"].sum())
```

    Empty DataFrame
    Columns: [idx, event, type]
    Index: []
    0



```
# The known change points are still there; the baseline simply ignores them.
plt.figure(figsize=(8, 4))
plt.scatter(np.arange(len(serie)), serie["serie"], s=10, facecolors="none", edgecolors="black")
for drift_index in np.flatnonzero(serie["event"]):
    plt.axvline(drift_index, color="blue", linestyle="--")
plt.show()
```


    
![png](fig/dfr_inactive/output_8_0.png)
    



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:06.540871


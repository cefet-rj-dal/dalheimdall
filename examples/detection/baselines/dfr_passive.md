# Passive Baseline Example

`dfr_passive` is a dummy detector that reports a drift on every observation. It does not monitor anything; it exists as an upper baseline for adaptation: a model wrapped with it is retrained on every batch, which is what a passive (blind) adaptation strategy does.

**Reference:** Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 1-37. <doi:10.1145/2523813>

## Learning goal

This example shows that the passive baseline follows the same streaming loop as every other detector, and that it signals a drift at every step.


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


    
![png](fig/dfr_passive/output_4_0.png)
    



```
# Instantiate the passive baseline.
model = ph.dfr_passive()
```


```
# Run the usual streaming loop.
sim = ph.StreamDetection(model).fit(serie["serie"])
detection = sim.events
```


```
# The baseline reports a drift on every observation.
print(detection["event"].sum())
print(len(serie))
```

    500
    500



```
print(f"Successfull run at {datetime.now()}")
```

    Successfull run at 2026-12-03 18:15:06.752744

